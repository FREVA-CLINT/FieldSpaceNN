import torch
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from .mg_gaussian_diffusion import extract_into_tensor, MGGaussianDiffusion


class Sampler:
    def __init__(self, gaussian_diffusion: MGGaussianDiffusion) -> None:
        """
        Initialize the Sampler class with a Gaussian diffusion process.

        :param gaussian_diffusion: Gaussian diffusion object with necessary properties and methods.
        :return: None.
        """
        self.gaussian_diffusion: MGGaussianDiffusion = gaussian_diffusion

    @staticmethod
    def _apply_known_values(sample, fields, masks):
        return {
            zoom: torch.where(masks[zoom].bool(), value, fields[zoom])
            if masks and zoom in masks and zoom in fields else value
            for zoom, value in sample.items()
        }

    def sample_loop(self, model, fields, mask_zooms=None, **kwargs):
        if not fields:
            return {}
        state = self.gaussian_diffusion.generate_noise(fields)
        for event in self.sample_loop_progressive(model, fields, state, mask_zooms=mask_zooms, **kwargs):
            state = event["sample"]
        return state

    def sample_loop_progressive(
        self, model, fields, state, mask_zooms=None, denoised_fn=None, cond_fn=None,
        device=None, eta=0.0, progress=False, **model_kwargs,
    ):
        if not state:
            return
        state = self._apply_known_values(state, fields, mask_zooms)
        reference = next(iter(state.values()))
        indices = reversed(range(self.gaussian_diffusion.diffusion_steps))
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices, total=self.gaussian_diffusion.diffusion_steps)
        for index in indices:
            steps = torch.full((reference.shape[0],), index, device=device or reference.device)
            with torch.no_grad():
                event = self.sample(
                    model, state, steps, mask_zooms=mask_zooms, denoised_fn=denoised_fn,
                    cond_fn=cond_fn, eta=eta, **model_kwargs,
                )
                state = self._apply_known_values(event["sample"], fields, mask_zooms)
                event["sample"] = state
            yield event

    def sample(self, model, state, steps, **kwargs):
        raise NotImplementedError


class DDPMSampler(Sampler):
    def __init__(self, gaussian_diffusion: MGGaussianDiffusion) -> None:
        """
        Initialize the DDPM Sampler with a Gaussian diffusion process.

        :param gaussian_diffusion: Gaussian diffusion object with necessary properties and methods.
        :return: None.
        """
        super().__init__(gaussian_diffusion)

    def sample(
        self,
        model: torch.nn.Module,
        x_t_zooms: Dict[int, torch.Tensor],
        diffusion_steps: torch.Tensor,
        mask_zooms: Optional[Dict[int, torch.Tensor]] = None,
        denoised_fn: Optional[Callable] = None,
        cond_fn: Optional[Callable] = None,
        eta: float = 0.0,
        **model_kwargs: Any
    ) -> Dict[str, Any]:
        """
        Sample x_{t-1} from the model at the given timestep.

        :param model: The model to sample from.
        :param x_t_zooms: Current field tensors with shape
            ``(b, v, t, n, d, f)``.
        :param diffusion_steps: Current diffusion step indices of shape ``(b,)``.
        :param mask_zooms: Optional masks by zoom.
        :param denoised_fn: Optional function applied to predicted x_start.
        :param cond_fn: Optional gradient function acting similarly to the model.
        :param eta: Hyperparameter controlling noise level.
        :param model_kwargs: Extra arguments for the model.
        :return: A dictionary containing sample and predicted x_start tensors.
        """
        output_groups = self.gaussian_diffusion.p_mean_variance(
            model,
            x_t_zooms,
            diffusion_steps,
            mask_zooms=mask_zooms,
            denoised_fn=denoised_fn,
            **model_kwargs
        )
        
        noise_zooms = self.gaussian_diffusion.generate_noise(x_t_zooms)
        # Only inject noise when diffusion_steps > 0.
        nonzero_mask_zooms = {int(zoom): (diffusion_steps != 0).float().view(-1, *([1] * (len(x_t_zooms[zoom].shape) - 1))) for zoom in x_t_zooms.keys()}
        sample_zooms = {int(zoom): output_groups["mean"][zoom] + nonzero_mask_zooms[zoom] * torch.exp(0.5 * output_groups["log_variance"][zoom]) * noise_zooms[zoom] for zoom in x_t_zooms.keys()}
        return {"sample": sample_zooms, "pred_xstart": output_groups["pred_xstart"]}


class DDIMSampler(Sampler):
    def __init__(self, gaussian_diffusion: MGGaussianDiffusion) -> None:
        """
        Initialize the DDIM Sampler with a Gaussian diffusion process.

        :param gaussian_diffusion: Gaussian diffusion object with necessary properties and methods.
        :return: None.
        """
        super().__init__(gaussian_diffusion)

    def sample(
        self,
        model: torch.nn.Module,
        x_t_zooms: Dict[int, torch.Tensor],
        diffusion_steps: torch.Tensor,
        mask_zooms: Optional[Dict[int, torch.Tensor]] = None,
        denoised_fn: Optional[Callable] = None,
        cond_fn: Optional[Callable] = None,
        eta: float = 0.0,
        **model_kwargs: Any
    ) -> Dict[str, Any]:
        """
        Sample x_{t-1} from the model using DDIM.

        :param model: The model to sample from.
        :param x_t_zooms: Current field tensors with shape
            ``(b, v, t, n, d, f)``.
        :param diffusion_steps: Current diffusion step indices of shape ``(b,)``.
        :param mask_zooms: Optional masks by zoom.
        :param denoised_fn: Optional function applied to predicted x_start.
        :param cond_fn: Optional gradient function acting similarly to the model.
        :param eta: Hyperparameter controlling noise level.
        :param model_kwargs: Extra arguments for the model.
        :return: A dictionary containing sample and predicted x_start tensors.
        """
        output_groups = self.gaussian_diffusion.p_mean_variance(
            model,
            x_t_zooms,
            diffusion_steps,
            mask_zooms=mask_zooms,
            denoised_fn=denoised_fn,
            **model_kwargs
        )


        pred_xstart_zooms = output_groups["pred_xstart"]
        eps_zooms = self.gaussian_diffusion.predict_eps_from_xstart(x_t_zooms, diffusion_steps, pred_xstart_zooms)

        alpha_bar_zooms = {int(zoom): extract_into_tensor(self.gaussian_diffusion.alphas_cumprod_zooms[zoom], diffusion_steps, x_t_zooms[zoom].shape) for zoom in x_t_zooms.keys()}
        alpha_bar_prev_zooms = {int(zoom): extract_into_tensor(self.gaussian_diffusion.alphas_cumprod_prev_zooms[zoom], diffusion_steps, x_t_zooms[zoom].shape) for zoom in x_t_zooms.keys()}
        sigma_zooms = {int(zoom): eta * torch.sqrt((1 - alpha_bar_prev_zooms[zoom]) / (1 - alpha_bar_zooms[zoom])) * torch.sqrt(1 - alpha_bar_zooms[zoom] / alpha_bar_prev_zooms[zoom]) for zoom in x_t_zooms.keys()}

        noise_zooms = self.gaussian_diffusion.generate_noise(x_t_zooms)
        mean_pred_zooms = {int(zoom): pred_xstart_zooms[zoom] * torch.sqrt(alpha_bar_prev_zooms[zoom]) + torch.sqrt(1 - alpha_bar_prev_zooms[zoom] - sigma_zooms[zoom] ** 2) * eps_zooms[zoom] for zoom in x_t_zooms.keys()}
        nonzero_mask_zooms = {int(zoom): (diffusion_steps != 0).float().view(-1, *([1] * (len(x_t_zooms[zoom].shape) - 1))) for zoom in x_t_zooms.keys()}
        sample_zooms = {int(zoom): mean_pred_zooms[zoom] + nonzero_mask_zooms[zoom] * sigma_zooms[zoom] * noise_zooms[zoom] for zoom in x_t_zooms.keys()}
        return {"sample": sample_zooms, "pred_xstart": output_groups["pred_xstart"]}
