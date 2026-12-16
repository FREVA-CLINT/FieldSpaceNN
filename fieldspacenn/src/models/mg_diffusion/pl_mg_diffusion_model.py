import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from lightning.pytorch.utilities import rank_zero_only

from .mg_diffusion_model import MGDiffusionModel
from ..mg_transformer.pl_mg_model import LightningMGModel
from ..mg_transformer.pl_mg_probabilistic import LightningProbabilisticModel
from ...modules.diffusion.mg_gaussian_diffusion import MGGaussianDiffusion
from ...modules.diffusion.mg_sampler import DDIMSampler, DDPMSampler
from ...modules.grids.grid_utils import decode_zooms
from ...utils.helpers import merge_sampling_dicts


class LightningMGDiffusionModel(LightningMGModel, LightningProbabilisticModel):
    """
    Lightning wrapper for sequential multi-block diffusion training and inference.
    """

    def __init__(
        self,
        model: MGDiffusionModel,
        gaussian_diffusion: MGGaussianDiffusion,
        lr_groups: Mapping[str, Mapping[str, Any]],
        lambda_loss_dict: Mapping[str, Any],
        weight_decay: float = 0.0,
        sampler: str = "ddpm",
        n_samples: int = 1,
        max_batchsize: int = -1,
        decode_zooms: bool = True,
        block_loss_weights: Optional[Sequence[float]] = None,
    ) -> None:
        """
        Initialize the multi-block diffusion Lightning wrapper.

        :param model: Sequential diffusion model containing MG_Transformer blocks.
        :param gaussian_diffusion: Diffusion process helper.
        :param lr_groups: Optimizer parameter-group configuration.
        :param lambda_loss_dict: Loss weighting dictionary.
        :param weight_decay: Weight decay applied in the optimizer.
        :param sampler: Sampler name ("ddpm" or "ddim").
        :param n_samples: Number of posterior samples for probabilistic inference.
        :param max_batchsize: Optional cap on expanded prediction batch size.
        :param decode_zooms: Whether to decode prediction outputs to a single zoom.
        :param block_loss_weights: Optional per-block weights for all-block loss aggregation.
        :return: None.
        """
        super().__init__(
            model=model,
            lr_groups=lr_groups,
            lambda_loss_dict=lambda_loss_dict,
            weight_decay=weight_decay,
        )

        self.gaussian_diffusion: MGGaussianDiffusion = gaussian_diffusion
        if sampler == "ddpm":
            self.sampler: DDPMSampler | DDIMSampler = DDPMSampler(self.gaussian_diffusion)
        else:
            self.sampler = DDIMSampler(self.gaussian_diffusion)

        self.n_samples: int = int(n_samples)
        self.max_batchsize: int = int(max_batchsize)
        self.decode_zooms: bool = bool(decode_zooms)

        if block_loss_weights is None:
            self.block_loss_weights: List[float] = [1.0 / float(self.model.n_blocks)] * self.model.n_blocks
        else:
            if len(block_loss_weights) != self.model.n_blocks:
                raise ValueError(
                    "`block_loss_weights` length must match model.n_blocks. "
                    f"Got {len(block_loss_weights)} vs {self.model.n_blocks}."
                )
            self.block_loss_weights = [float(weight) for weight in block_loss_weights]

        self.model.validate_against_diffusion_steps(self.gaussian_diffusion.diffusion_steps)

    def _step(self, batch, batch_idx: int, stage: str):
        dataset = getattr(self.trainer.datamodule, f"dataset_{stage}")
        source, target, masks, emb, patches = batch
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        reference = next(iter(target.values()))
        loss, metrics = reference.new_zeros(()), {}
        for index, weight in enumerate(self.block_loss_weights):
            start, end = self.model.get_step_range(index)
            steps = torch.randint(start, end + 1, (reference.shape[0],), device=reference.device)
            target_noise, predicted_noise, _ = self.gaussian_diffusion.training_losses(
                self.model.get_block(index), target, steps, mask_zooms=masks, emb=emb,
                sample_configs=configs,
            )
            block_loss, block_metrics, _ = self._compute_losses_from_output(
                predicted_noise, target_noise, configs, masks, emb, f"{stage}/block_{index}",
            )
            loss = loss + weight * block_loss
            metrics.update(block_metrics)
        self.log_dict({f"{stage}/total_loss": loss.item()}, prog_bar=True)
        self.log_dict(metrics, logger=True)
        if stage == "val" and batch_idx == 0 and rank_zero_only.rank == 0:
            output = self._predict_step(source, target, patches, masks, emb, sample_configs=configs)
            self.logger.log_tensor_plot(
                plot_types=["healpix_plot_zooms_var"], input=source, output=output, gt=target,
                mask=masks, sample_configs=configs, emb=emb, plot_name=f"epoch_{self.current_epoch}",
            )
        return loss

    def predict_step(self, batch, batch_idx: int):
        return LightningProbabilisticModel.predict_step(self, batch, batch_idx)

    @torch.no_grad()
    def _predict_step(self, source, target, patches, masks, emb, *, sample_configs=None):
        if sample_configs is None:
            dataset = self.trainer.predict_dataloaders.dataset
            sample_configs = dataset.sampling_zooms_collate or dataset.sampling_zooms
        configs = merge_sampling_dicts(sample_configs, patches)
        state = self.gaussian_diffusion.generate_noise(source)
        reference = next(iter(state.values()))
        for index in range(self.model.n_blocks):
            start, end = self.model.get_step_range(index, inference=True)
            block = self.model.get_block(index)
            state = self.sampler._apply_known_values(state, source, masks)
            for step in range(end, start - 1, -1):
                times = torch.full((reference.shape[0],), step, device=reference.device)
                event = self.sampler.sample(
                    block, state, times, mask_zooms=masks, emb=emb, sample_configs=configs,
                )
                state = self.sampler._apply_known_values(event["sample"], source, masks)
        return decode_zooms(state, configs, max(target or self.model.in_zooms)) if self.decode_zooms else state
