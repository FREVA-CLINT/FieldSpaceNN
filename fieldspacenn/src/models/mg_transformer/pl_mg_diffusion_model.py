from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from lightning.pytorch.utilities import rank_zero_only

from .pl_mg_probabilistic import LightningProbabilisticModel
from ...modules.diffusion.mg_gaussian_diffusion import MGGaussianDiffusion
from ...modules.diffusion.mg_sampler import DDPMSampler, DDIMSampler
from ..mg_transformer.pl_mg_model import LightningMGModel, merge_sampling_dicts
from ...modules.grids.grid_utils import decode_zooms
from ...utils.helpers import merge_sampling_dicts


class Lightning_MG_diffusion_transformer(LightningMGModel, LightningProbabilisticModel):
    def __init__(
        self,
        model: Any,
        gaussian_diffusion: MGGaussianDiffusion,
        lr_groups: Mapping[str, Mapping[str, Any]],
        lambda_loss_dict: Mapping[str, float],
        data_variables: Optional[Mapping[str, Any]] = None,
        weight_decay: float = 0.0,
        sampler: str = "ddpm",
        n_samples: int = 1,
        max_batchsize: int = -1,
        decode_zooms: bool = True,
    ) -> None:
        """
        Initialize the Lightning wrapper for the multi-grid diffusion model.

        :param model: Diffusion model instance.
        :param gaussian_diffusion: Diffusion process helper.
        :param lr_groups: Optimizer parameter-group configuration.
        :param lambda_loss_dict: Loss weighting dictionary.
        :param weight_decay: Weight decay applied in the optimizer.
        :param sampler: Sampler name ("ddpm" or "ddim").
        :param n_samples: Number of posterior samples for probabilistic inference.
        :param max_batchsize: Optional cap on batch size during prediction.
        :param decode_zooms: Whether to decode outputs to a single zoom for visualization.
        :return: None.
        """
        super().__init__(
            model,
            lr_groups,
            lambda_loss_dict,
            data_variables,
            weight_decay
        )

        self.gaussian_diffusion: MGGaussianDiffusion = gaussian_diffusion
        if sampler == "ddpm":
            self.sampler: DDPMSampler | DDIMSampler = DDPMSampler(self.gaussian_diffusion)
        else:
            self.sampler = DDIMSampler(self.gaussian_diffusion)
        self.n_samples: int = n_samples
        self.max_batchsize: int = max_batchsize
        self.decode_zooms: bool = decode_zooms


    def _step(self, batch, batch_idx: int, stage: str):
        dataset = getattr(self.trainer.datamodule, f"dataset_{stage}")
        source, target, masks, emb, patches = batch
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        reference = next(iter(target.values()))
        steps, _ = self.gaussian_diffusion.get_diffusion_steps(reference.shape[0], reference.device)
        target_noise, predicted_noise, endpoint = self.gaussian_diffusion.training_losses(
            self.model, target, steps, mask_zooms=masks, emb=emb,
            create_pred_xstart=stage == "val" and batch_idx == 0, sample_configs=configs,
        )
        loss, metrics, _ = self._compute_losses_from_output(
            predicted_noise, target_noise, configs, masks, emb, stage,
        )
        self.log_dict({f"{stage}/total_loss": loss.item()}, prog_bar=True)
        self.log_dict(metrics, logger=True)
        if endpoint and rank_zero_only.rank == 0:
            self.logger.log_tensor_plot(
                plot_types=["healpix_plot_zooms_var"], input=source, output=endpoint, gt=target,
                mask=masks, sample_configs=configs, emb=emb, plot_name=f"epoch_{self.current_epoch}",
            )
        return loss

    def predict_step(self, batch, batch_idx: int):
        return LightningProbabilisticModel.predict_step(self, batch, batch_idx)

    def _predict_step(self, source, target, patches, masks, emb):
        dataset = self.trainer.predict_dataloaders.dataset
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        output = self.sampler.sample_loop(
            self.model, source, mask_zooms=masks, emb=emb, sample_configs=configs,
        )
        return decode_zooms(output, configs, max(target or self.model.in_zooms)) if self.decode_zooms else output
