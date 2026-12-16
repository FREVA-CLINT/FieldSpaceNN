import enum
import math
import numpy as np
import torch
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

from .resample import create_named_schedule_sampler


def mean_flat(tensor: torch.Tensor) -> torch.Tensor:
    """
    Calculate the mean over all non-batch dimensions.

    :param tensor: A tensor of shape ``(b, ...)``.
    :return: Mean of the tensor across all dimensions except the first, shape ``(b,)``.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def get_named_beta_schedule(schedule_name: str, num_diffusion_timesteps: int) -> np.ndarray:
    """
    Get a beta schedule by name. Supports linear and cosine schedules.

    :param schedule_name: Name of the schedule ("linear" or "cosine").
    :param num_diffusion_timesteps: Total number of timesteps in the diffusion process.
    :return: A numpy array of beta values for each timestep.
    """
    if schedule_name == "linear":
        # Linear schedule scales beta values linearly over the timesteps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        # Cosine schedule smoothly varies beta using a cosine function.
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    elif schedule_name == "sigmoid":
        # Sigmoid schedule provides a smooth, S-shaped transition.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        # Generate values for the sigmoid function, centered around 0.
        sig_range = np.linspace(-6, 6, num_diffusion_timesteps)
        # Apply the sigmoid function.
        sig = 1 / (1 + np.exp(-sig_range))
        # Scale the sigmoid output to the desired beta range.
        return beta_start + (beta_end - beta_start) * sig
    elif schedule_name == "exponential":
        # Exponential schedule increases beta values geometrically.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        # Creates a geometric progression from beta_start to beta_end.
        return np.geomspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "karras":
        # Karras (EDM) schedule, defined in terms of noise levels (sigma).
        # See https://arxiv.org/abs/2206.00364 for details.
        sigma_min = 0.002
        sigma_max = 80.0
        rho = 7.0

        # Generate the noise level schedule (sigmas)
        steps = np.arange(num_diffusion_timesteps, dtype=np.float64)
        ramp = steps / (num_diffusion_timesteps - 1)
        sigmas = (sigma_max ** (1 / rho) + ramp * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho

        # Convert sigmas to alpha_bars
        alpha_bars = 1.0 / (sigmas ** 2 + 1)

        # Convert alpha_bars to betas
        alpha_bars_prev = np.append(1.0, alpha_bars[:-1])
        betas = 1 - alpha_bars / alpha_bars_prev

        return np.clip(betas, 0.0, 0.999)  # Clip for numerical stability
    else:
        raise NotImplementedError(f"Unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps: int, alpha_bar: Callable[[float], float], max_beta: float = 0.999) -> np.ndarray:
    """
    Create a beta schedule that discretizes an alpha_t_bar function, representing
    cumulative product of (1 - beta) over time for t in [0, 1].

    :param num_diffusion_timesteps: Number of betas to produce.
    :param alpha_bar: Lambda function taking argument t from 0 to 1 and producing the cumulative product.
    :param max_beta: Maximum beta value to avoid singularities.
    :return: Array of beta values.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """
    PREVIOUS_X = enum.auto()  # Model predicts x_{t-1}
    START_X = enum.auto()     # Model predicts x_0
    EPSILON = enum.auto()     # Model predicts epsilon
    V_PREDICTION = enum.auto() # Model predicts v = sqrt(alpha_bar) * eps - sqrt(1-alpha_bar) * x_0


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.

    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making it learn the variance.
    """
    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    """
    Which type of loss criterion to use.
    """
    MSE = enum.auto()  # Use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # Use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # Use the variational lower-bound
    RESCALED_KL = enum.auto()  # Like KL, but rescale to estimate the full VLB

    def is_vb(self):
        """
        Whether to use variational bound loss.
        """
        return self in [LossType.KL, LossType.RESCALED_KL]


class MGGaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.

    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

    :param betas_zooms: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    :param loss_type: a LossType determining the loss function to use.
    :param rescale_timesteps: if True, pass floating point timesteps into the
                              model so that they are always scaled like in the
                              original paper (0 to 1000).
    :param diffusion_steps: number of steps T
    :param diffusion_step_scheduler: method for betas calculation
    :param diffusion_step_sampler: sampler for diffusion steps; default - uniform
    """

    def __init__(
        self,
        *,
        betas_zooms: Optional[Mapping[int, np.ndarray]] = None,
        model_mean_type: Union[ModelMeanType, str] = "epsilon",
        model_var_type: ModelVarType = ModelVarType.FIXED_LARGE,
        loss_type: LossType = LossType.MSE,
        rescale_timesteps: bool = False,
        clip_denoised: bool = False,
        use_dynamic_clipping: bool = False,
        diffusion_steps: int = 1000,
        diffusion_step_scheduler: Mapping[int, str] | str = "linear",
        diffusion_step_sampler: Optional[Callable] = None,
        uncertainty_diffusion: bool = False,
        density_diffusion: bool = False,
        separate_noise_on_zoom: bool = True
    ) -> None:
        """
        Initialize diffusion schedules and precompute per-zoom coefficients.

        :param betas_zooms: Optional mapping from zoom to beta schedules.
        :param model_mean_type: Model output type ("epsilon", "v_prediction", etc.).
        :param model_var_type: Variance prediction type.
        :param loss_type: Loss criterion used during training.
        :param rescale_timesteps: Whether to rescale timesteps to [0, 1000].
        :param clip_denoised: Whether to clip x_0 predictions.
        :param use_dynamic_clipping: Whether to use dynamic clipping.
        :param diffusion_steps: Number of diffusion steps.
        :param diffusion_step_scheduler: Scheduler name(s) per zoom or a single string.
        :param diffusion_step_sampler: Optional sampler for diffusion steps.
        :param uncertainty_diffusion: Whether to use uncertainty-aware diffusion.
        :param density_diffusion: Whether to use density-aware diffusion.
        :param separate_noise_on_zoom: Whether to sample noise per zoom level.
        :return: None.
        """
        self.model_mean_type: ModelMeanType
        if model_mean_type == "epsilon":
            self.model_mean_type = ModelMeanType.EPSILON
        elif model_mean_type == "v_prediction":
            self.model_mean_type = ModelMeanType.V_PREDICTION
        elif model_mean_type == "previous_x":
            self.model_mean_type = ModelMeanType.PREVIOUS_X
        elif model_mean_type == "start_x":
            self.model_mean_type = ModelMeanType.START_X
        elif isinstance(model_mean_type, ModelMeanType):
            self.model_mean_type = model_mean_type
        else:
            raise NotImplementedError
        self.model_var_type: ModelVarType = model_var_type
        self.loss_type: LossType = loss_type
        self.rescale_steps: bool = rescale_timesteps
        self.clip_denoised: bool = clip_denoised
        self.use_dynamic_clipping: bool = use_dynamic_clipping
        self.separate_noise_on_zoom: bool = separate_noise_on_zoom

        # Use float64 for accuracy.
        if betas_zooms is None:
            betas_zooms = {}
            for zoom in diffusion_step_scheduler.keys():
                betas_zooms[zoom] = get_named_beta_schedule(diffusion_step_scheduler[zoom], diffusion_steps)
                betas_zooms[zoom] = np.array(betas_zooms[zoom], dtype=np.float64)
        self.betas_zooms: Dict[int, np.ndarray] = betas_zooms

        if diffusion_step_sampler is None:
            diffusion_step_sampler = create_named_schedule_sampler("uniform", diffusion_steps)
        self.diffusion_step_sampler: Any = diffusion_step_sampler
        self.diffusion_steps: int = int(betas_zooms[list(betas_zooms.keys())[0]].shape[0])

        alphas_zooms = {int(zoom): 1.0 - betas_zooms[zoom] for zoom in betas_zooms.keys()}
        self.alphas_cumprod_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.cumprod(alphas_zooms[zoom], axis=0) for zoom in betas_zooms.keys()
        }
        self.alphas_cumprod_prev_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.append(1.0, self.alphas_cumprod_zooms[zoom][:-1]) for zoom in betas_zooms.keys()
        }
        self.alphas_cumprod_next_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.append(self.alphas_cumprod_zooms[zoom][1:], 0.0) for zoom in betas_zooms.keys()
        }

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.sqrt(self.alphas_cumprod_zooms[zoom]) for zoom in betas_zooms.keys()
        }
        self.sqrt_one_minus_alphas_cumprod_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.sqrt(1.0 - self.alphas_cumprod_zooms[zoom]) for zoom in betas_zooms.keys()
        }
        self.log_one_minus_alphas_cumprod_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.log(1.0 - self.alphas_cumprod_zooms[zoom]) for zoom in betas_zooms.keys()
        }
        self.sqrt_recip_alphas_cumprod_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.sqrt(1.0 / self.alphas_cumprod_zooms[zoom]) for zoom in betas_zooms.keys()
        }
        self.sqrt_recipm1_alphas_cumprod_zooms: Dict[int, np.ndarray] = {
            int(zoom): np.sqrt(1.0 / self.alphas_cumprod_zooms[zoom] - 1) for zoom in betas_zooms.keys()
        }

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance_zooms: Dict[int, np.ndarray] = {int(zoom): (
                betas_zooms[zoom] * (1.0 - self.alphas_cumprod_prev_zooms[zoom]) / (1.0 - self.alphas_cumprod_zooms[zoom])
        ) for zoom in betas_zooms.keys()}
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped_zooms: Dict[int, np.ndarray] = {int(zoom): np.log(
            np.append(self.posterior_variance_zooms[zoom][1], self.posterior_variance_zooms[zoom][1:])
        ) for zoom in betas_zooms.keys()}
        self.posterior_mean_coef1_zooms: Dict[int, np.ndarray] = {int(zoom): (
                betas_zooms[zoom] * np.sqrt(self.alphas_cumprod_prev_zooms[zoom]) / (1.0 - self.alphas_cumprod_zooms[zoom])
        ) for zoom in betas_zooms.keys()}
        self.posterior_mean_coef2_zooms: Dict[int, np.ndarray] = {int(zoom): (
            (1.0 - self.alphas_cumprod_prev_zooms[zoom])
            * np.sqrt(alphas_zooms[zoom])
            / (1.0 - self.alphas_cumprod_zooms[zoom])
        ) for zoom in betas_zooms.keys()}
        self.uncertainty_diffusion: bool = uncertainty_diffusion
        self.density_diffusion: bool = density_diffusion

    def q_mean_variance(
        self, x_start: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get the distribution q(x_t | x_0).

        :param x_start: Noiseless input tensor of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :return: A tuple (mean, variance, log_variance), each of shape
            ``(b, v, t, n, f)``.
        """
        mean = extract_into_tensor(self.sqrt_alphas_cumprod_zooms, t, x_start.shape) * x_start
        variance = extract_into_tensor(1.0 - self.alphas_cumprod_zooms, t, x_start.shape)
        log_variance = extract_into_tensor(self.log_one_minus_alphas_cumprod_zooms, t, x_start.shape)
        return mean, variance, log_variance

    def q_sample(
        self,
        x_start_zooms: Mapping[int, torch.Tensor],
        diff_steps: torch.Tensor,
        noise_zooms: Optional[Mapping[int, torch.Tensor]] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Diffuse the data for a given number of diffusion steps.

        In other words, sample from q(x_t | x_0).

        :param x_start_zooms: Initial data batch per zoom with tensors of shape
            ``(b, v, t, n, f)``.
        :param diff_steps: Diffusion step indices of shape ``(b,)``.
        :param noise_zooms: Optional noise per zoom with tensors of shape
            ``(b, v, t, n, f)``.
        :return: A noisy version of x_start per zoom, shape ``(b, v, t, n, f)``.
        """
        if noise_zooms is None:
            noise_zooms = self.generate_noise(x_start_zooms)
        return {int(zoom): (
                extract_into_tensor(self.sqrt_alphas_cumprod_zooms[zoom], diff_steps, x_start_zooms[zoom].shape) * x_start_zooms[zoom]
                + extract_into_tensor(self.sqrt_one_minus_alphas_cumprod_zooms[zoom], diff_steps, x_start_zooms[zoom].shape) * noise_zooms[zoom]
        ) for zoom in x_start_zooms.keys()}

    def q_posterior_mean_variance(
        self,
        x_start_zooms: Mapping[int, torch.Tensor],
        x_t_zooms: Mapping[int, torch.Tensor],
        diff_steps: torch.Tensor,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """
        Compute the mean and variance of the diffusion posterior:

            q(x_{t-1} | x_t, x_0)

        :param x_start_zooms: Predicted x_start per zoom with tensors of shape
            ``(b, v, t, n, f)``.
        :param x_t_zooms: Noisy inputs per zoom with tensors of shape
            ``(b, v, t, n, f)``.
        :param diff_steps: Diffusion step indices of shape ``(b,)``.
        :return: Tuple of (mean, variance, log_variance) per zoom, each matching
            the input tensor shapes.
        """
        posterior_mean_zooms = {int(zoom): (
                extract_into_tensor(self.posterior_mean_coef1_zooms[zoom], diff_steps, x_t_zooms[zoom].shape) * x_start_zooms[zoom]
                + extract_into_tensor(self.posterior_mean_coef2_zooms[zoom], diff_steps, x_t_zooms[zoom].shape) * x_t_zooms[zoom]
        ) for zoom in x_t_zooms.keys()}
        posterior_variance_zooms = {int(zoom): extract_into_tensor(self.posterior_variance_zooms[zoom], diff_steps, x_t_zooms[zoom].shape) for zoom in x_t_zooms.keys()}
        posterior_log_variance_clipped_zooms = {int(zoom): extract_into_tensor(
            self.posterior_log_variance_clipped_zooms[zoom], diff_steps, x_t_zooms[zoom].shape
        ) for zoom in x_t_zooms.keys()}
        return posterior_mean_zooms, posterior_variance_zooms, posterior_log_variance_clipped_zooms

    def process_xstart(
        self,
        in_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
        denoised_fn: Optional[Callable] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Applies optional denoising function and clipping to the predicted x_start.

        Clipping behavior depends on `self.clip_denoised` and `self.use_dynamic_clipping`:
        - If `self.clip_denoised` is False, no clipping is applied.
        - If `self.clip_denoised` is True and `self.use_dynamic_clipping` is True,
          applies SNR-weighted clipping (original dynamic behavior).
        - If `self.clip_denoised` is True and `self.use_dynamic_clipping` is False,
          applies standard hard clamping to [-1.0, 1.0].

        :param in_zooms: Predicted x_start per zoom with tensors of shape
            ``(b, v, t, n, f)``.
        :param t: The timestep tensor of shape ``(b,)``.
        :param denoised_fn: An optional function to apply to the tensor first.
        :return: The processed x_start per zoom of shape ``(b, v, t, n, f)``.
        """
        if denoised_fn is not None:
            # Apply custom denoising function if provided
            in_zooms = {int(zoom): denoised_fn(in_zooms) for zoom in in_zooms.keys()}

        # Check if any form of clipping should be applied
        if self.clip_denoised:
            for zoom in in_zooms.keys():
                if self.use_dynamic_clipping:
                    sqrt_alpha_cumprod_t = extract_into_tensor(self.sqrt_alphas_cumprod_zooms[zoom], t, in_zooms[zoom].shape)
                    denominator = 1.0 - sqrt_alpha_cumprod_t + 1e-5  # Add epsilon for numerical stability
                    snr = sqrt_alpha_cumprod_t / denominator

                    f_t = snr / (snr + 1.0)

                    in_tensor_clamp = torch.clamp(in_zooms[zoom], -1.0, 1.0)

                    in_zooms[zoom] = f_t * in_zooms[zoom] + (1.0 - f_t) * in_tensor_clamp
                else:
                    in_zooms[zoom] = torch.clamp(in_zooms[zoom], -1.0, 1.0)

        return in_zooms

    def p_mean_variance(
        self, model, x_zooms, diff_steps, mask_zooms=None, emb=None,
        denoised_fn=None, **model_kwargs,
    ):
        model_output_zooms = self._model_output(
            model, x_zooms, diff_steps, mask_zooms, emb, **model_kwargs,
        )
        if self.model_var_type in [ModelVarType.FIXED_LARGE, ModelVarType.FIXED_SMALL]:
            model_variance_schedule, model_log_variance_schedule = {
                ModelVarType.FIXED_LARGE: (
                    {int(zoom): np.append(self.posterior_variance_zooms[zoom][1], self.betas_zooms[zoom][1:]) for zoom in x_zooms.keys()},
                    {int(zoom): np.log(np.append(self.posterior_variance_zooms[zoom][1], self.betas_zooms[zoom][1:])) for zoom in x_zooms.keys()},
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance_zooms,
                    self.posterior_log_variance_clipped_zooms,
                ),
            }[self.model_var_type]
            model_variance = {int(zoom): extract_into_tensor(model_variance_schedule[zoom], diff_steps, x_zooms[zoom].shape) for zoom in x_zooms.keys()}
            model_log_variance = {int(zoom): extract_into_tensor(model_log_variance_schedule[zoom], diff_steps, x_zooms[zoom].shape) for zoom in x_zooms.keys()}
        else:
            raise NotImplementedError(self.model_var_type)

        if self.model_mean_type == ModelMeanType.PREVIOUS_X:
            pred_xstart = self.process_xstart(
                self._predict_xstart_from_xprev(x_t_zooms=x_zooms, t=diff_steps, xprev_zooms=model_output_zooms), diff_steps, denoised_fn
            )
            model_mean = model_output_zooms
        elif self.model_mean_type == ModelMeanType.START_X:
            pred_xstart = self.process_xstart(model_output_zooms, diff_steps, denoised_fn)
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start_zooms=pred_xstart, x_t_zooms=x_zooms, diff_steps=diff_steps
            )
        elif self.model_mean_type == ModelMeanType.EPSILON:
            pred_xstart = self.process_xstart(
                self._predict_xstart_from_eps(x_t_zooms=x_zooms, t=diff_steps, eps_zooms=model_output_zooms), diff_steps, denoised_fn
            )
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start_zooms=pred_xstart, x_t_zooms=x_zooms, diff_steps=diff_steps
            )
        elif self.model_mean_type == ModelMeanType.V_PREDICTION:
            pred_xstart = self.process_xstart(
                self._predict_xstart_from_v(x_t_zooms=x_zooms, t=diff_steps, v_zooms=model_output_zooms), diff_steps, denoised_fn
            )
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start_zooms=pred_xstart, x_t_zooms=x_zooms, diff_steps=diff_steps
            )
        else:
            raise NotImplementedError(self.model_mean_type)

        return {
            "mean": model_mean, "variance": model_variance,
            "log_variance": model_log_variance, "pred_xstart": pred_xstart,
        }

    def _model_output(self, model, fields, diff_steps, mask_zooms, emb, **kwargs):
        embeddings = dict(emb or {})
        embeddings["DiffusionStepEmbedder"] = self._scale_steps(diff_steps)
        condition = kwargs.pop("condition", None)
        if condition is not None:
            fields = {
                zoom: torch.cat((field, condition[zoom] if isinstance(condition, Mapping) else condition), dim=-1)
                for zoom, field in fields.items()
            }
        return model(fields, emb=embeddings, mask_zooms=mask_zooms, **kwargs)

    def _predict_xstart_from_eps(
        self,
        x_t_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
        eps_zooms: Mapping[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """
        Recover x_start from epsilon predictions.

        :param x_t_zooms: Noisy inputs per zoom of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :param eps_zooms: Predicted epsilon per zoom of shape ``(b, v, t, n, f)``.
        :return: Predicted x_start per zoom of shape ``(b, v, t, n, f)``.
        """
        return {int(zoom): (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * x_t_zooms[zoom]
                - extract_into_tensor(self.sqrt_recipm1_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * eps_zooms[zoom]
        ) for zoom in x_t_zooms.keys()}

    def _predict_xstart_from_xprev(
        self,
        x_t_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
        xprev_zooms: Mapping[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """
        Recover x_start from predictions of x_{t-1}.

        :param x_t_zooms: Noisy inputs per zoom of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :param xprev_zooms: Predicted x_{t-1} per zoom of shape ``(b, v, t, n, f)``.
        :return: Predicted x_start per zoom of shape ``(b, v, t, n, f)``.
        """
        return {int(zoom): (
                extract_into_tensor(1.0 / self.posterior_mean_coef1_zooms[zoom], t, x_t_zooms[zoom].shape) * xprev_zooms[zoom]
                - extract_into_tensor(
            self.posterior_mean_coef2_zooms[zoom] / self.posterior_mean_coef1_zooms[zoom], t, x_t_zooms[zoom].shape
            )
                * x_t_zooms[zoom]
        ) for zoom in x_t_zooms.keys()}

    def _predict_xstart_from_v(
        self,
        x_t_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
        v_zooms: Mapping[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """
        Recover x_start from v-prediction outputs.

        :param x_t_zooms: Noisy inputs per zoom of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :param v_zooms: Predicted v per zoom of shape ``(b, v, t, n, f)``.
        :return: Predicted x_start per zoom of shape ``(b, v, t, n, f)``.
        """
        return {int(zoom): (
                extract_into_tensor(self.sqrt_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * x_t_zooms[zoom]
                - extract_into_tensor(self.sqrt_one_minus_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * v_zooms[zoom]
        ) for zoom in x_t_zooms.keys()}

    def _predict_eps_from_v(
        self,
        x_t_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
        v_zooms: Mapping[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """
        Recover epsilon from v-prediction outputs.

        :param x_t_zooms: Noisy inputs per zoom of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :param v_zooms: Predicted v per zoom of shape ``(b, v, t, n, f)``.
        :return: Predicted epsilon per zoom of shape ``(b, v, t, n, f)``.
        """
        return {int(zoom): (
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * x_t_zooms[zoom]
                + extract_into_tensor(self.sqrt_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * v_zooms[zoom]
        ) for zoom in x_t_zooms.keys()}

    def _predict_v_from_eps_and_xstart(
        self,
        eps_zooms: Mapping[int, torch.Tensor],
        x_start_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        """
        Compute v-prediction from epsilon and x_start.

        :param eps_zooms: Predicted epsilon per zoom of shape ``(b, v, t, n, f)``.
        :param x_start_zooms: Predicted x_start per zoom of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :return: Predicted v per zoom of shape ``(b, v, t, n, f)``.
        """
        return {int(zoom): (
                extract_into_tensor(self.sqrt_alphas_cumprod_zooms[zoom], t, eps_zooms[zoom].shape) * eps_zooms[zoom]
                - extract_into_tensor(self.sqrt_one_minus_alphas_cumprod_zooms[zoom], t, eps_zooms[zoom].shape) * x_start_zooms[zoom]
        ) for zoom in eps_zooms.keys()}

    def predict_eps_from_xstart(
        self,
        x_t_zooms: Mapping[int, torch.Tensor],
        t: torch.Tensor,
        pred_xstart_zooms: Mapping[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """
        Recover epsilon from x_start predictions.

        :param x_t_zooms: Noisy inputs per zoom of shape ``(b, v, t, n, f)``.
        :param t: Diffusion step indices of shape ``(b,)``.
        :param pred_xstart_zooms: Predicted x_start per zoom of shape ``(b, v, t, n, f)``.
        :return: Predicted epsilon per zoom of shape ``(b, v, t, n, f)``.
        """
        return {int(zoom): (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) * x_t_zooms[zoom]
                - pred_xstart_zooms[zoom]
        ) / extract_into_tensor(self.sqrt_recipm1_alphas_cumprod_zooms[zoom], t, x_t_zooms[zoom].shape) for zoom in x_t_zooms.keys()}

    def _scale_steps(self, t: torch.Tensor) -> torch.Tensor:
        """
        Scale timesteps to match the original [0, 1000] convention.

        :param t: Diffusion step indices of shape ``(b,)``.
        :return: Rescaled timesteps of shape ``(b,)``.
        """
        if self.rescale_steps:
            return t.float() * (1000.0 / self.diffusion_steps)
        return t

    def training_losses(
        self, model, gt_zooms, diff_steps, mask_zooms=None, emb=None, noise_zooms=None,
        create_pred_xstart=False, **model_kwargs,
    ):
        if self.loss_type not in {LossType.MSE, LossType.RESCALED_MSE}:
            raise NotImplementedError(self.loss_type)
        if noise_zooms is None:
            noise_zooms = self.generate_noise(gt_zooms)
        if mask_zooms:
            noise_zooms = {
                zoom: torch.where(mask_zooms[zoom].bool(), noise, 0) if zoom in mask_zooms else noise
                for zoom, noise in noise_zooms.items()
            }
        x_t = self.q_sample(gt_zooms, diff_steps, noise_zooms=noise_zooms)
        output = self._model_output(model, x_t, diff_steps, mask_zooms, emb, **model_kwargs)
        pred = None

        if self.model_mean_type == ModelMeanType.PREVIOUS_X:
            target = self.q_posterior_mean_variance(gt_zooms, x_t, diff_steps)[0]
            if create_pred_xstart:
                pred = self._predict_xstart_from_xprev(x_t, diff_steps, output)
        elif self.model_mean_type == ModelMeanType.START_X:
            target = gt_zooms
            if create_pred_xstart:
                pred = output
        elif self.model_mean_type == ModelMeanType.EPSILON:
            target = noise_zooms
            if create_pred_xstart:
                pred = self._predict_xstart_from_eps(x_t, diff_steps, output)
        elif self.model_mean_type == ModelMeanType.V_PREDICTION:
            target = self._predict_v_from_eps_and_xstart(noise_zooms, gt_zooms, diff_steps)
            if create_pred_xstart:
                pred = self._predict_xstart_from_v(x_t, diff_steps, output)
        else:
            raise NotImplementedError(self.model_mean_type)

        if mask_zooms:
            output = {
                zoom: torch.where(mask_zooms[zoom].bool(), output[zoom], value)
                if zoom in mask_zooms else output[zoom]
                for zoom, value in target.items()
            }
        return target, output, self.process_xstart(pred, diff_steps, None) if pred is not None else None


    def get_diffusion_steps(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample diffusion steps and associated weights.

        :param batch_size: Number of samples to draw.
        :param device: Target device for the returned tensors.
        :return: Tuple of (diffusion_steps, weights), both of shape ``(batch_size,)``.
        """
        t, weights = self.diffusion_step_sampler.sample(batch_size)
        return t.to(device), weights.to(device)

    def get_uncertainty_timesteps(self, uncertainty_embedding: torch.Tensor) -> torch.Tensor:
        """
        Map uncertainty values in [0, 1] to discrete timesteps.

        :param uncertainty_embedding: Uncertainty tensor of shape ``(b,)``.
        :return: Timestep indices of shape ``(b,)``.
        """
        # Ensure uncertainty is clipped
        # Linear mapping: u=0 -> t=0, u=1 -> t = num_timesteps - 1
        t_map = (uncertainty_embedding * (self.diffusion_steps - 1)).round().long()
        return t_map

    def generate_noise(self, x_zooms: Mapping[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """
        Generate Gaussian noise per zoom level.

        :param x_zooms: Input tensors per zoom of shape ``(b, v, t, n, f)``.
        :return: Noise tensors per zoom of shape ``(b, v, t, n, f)``.
        """
        if self.separate_noise_on_zoom:
            noise_zooms = {int(zoom): torch.randn_like(x_zooms[zoom]) for zoom in x_zooms.keys()}
        else:
            max_zoom = max(x_zooms.keys())
            noise = torch.randn_like(x_zooms[max_zoom])
            noise_zooms = {}
            for zoom in x_zooms.keys():
                # Reshape to share noise across zooms by spatially pooling.
                noise_zooms[zoom] = noise.unflatten(3, (-1, 4 ** (max_zoom - zoom))).mean(dim=4)
        return noise_zooms


def extract_into_tensor(
    arr: Union[np.ndarray, torch.Tensor],
    diffusion_steps: torch.Tensor,
    broadcast_shape: Tuple[int, ...],
) -> torch.Tensor:
    """
    Extract values from a 1-D numpy array or tensor for a batch of indices.

    :param arr: the 1-D numpy array or torch tensor.
    :param diffusion_steps: a tensor of indices into the array to extract,
        of shape ``(b,)``.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor with shape ``broadcast_shape``.
    """
    # Convert numpy array to tensor if necessary
    if isinstance(arr, np.ndarray):
        arr = torch.from_numpy(arr)

    # Ensure array is on the same device as diffusion_steps
    dev = diffusion_steps.device
    arr = arr.to(dev)

    # Extract values using diffusion_steps as indices
    res = arr[diffusion_steps].float()

    # Reshape and expand to match broadcast_shape
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
