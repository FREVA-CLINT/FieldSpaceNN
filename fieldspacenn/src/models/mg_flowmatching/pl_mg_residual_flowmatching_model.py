import math
import operator
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .pl_mg_flowmatching_model import LightningMGFlowMatchingModel
from ...utils.helpers import load_from_state_dict, merge_sampling_dicts
from ...utils.two_channel_prediction import split_mean_and_error_scale


class LightningMGResidualFlowMatchingModel(LightningMGFlowMatchingModel):
    """Flow matching on the error of a frozen deterministic model."""

    def __init__(
        self,
        deterministic_model: nn.Module,
        deterministic_checkpoint_path: str,
        deterministic_zooms: Sequence[int],
        spatial_conditioning_embed_key: Optional[str] = None,
        spatial_conditioning_masked_only: bool = False,
        spatial_noise_scale: float = 1.0,
        scale_std_by_one_minus_tau: bool = False,
        uncertainty_loss_exponent: float = 0.0,
        use_source_for_history: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not deterministic_checkpoint_path:
            raise ValueError("`deterministic_checkpoint_path` must be provided.")
        self.deterministic_zooms: set[int] = {
            int(zoom) for zoom in deterministic_zooms
        }
        if not self.deterministic_zooms:
            raise ValueError("`deterministic_zooms` must contain at least one zoom.")
        self.spatial_conditioning_embed_key = (
            None
            if spatial_conditioning_embed_key is None
            else str(spatial_conditioning_embed_key)
        )
        self.spatial_conditioning_masked_only = bool(
            spatial_conditioning_masked_only
        )
        self.spatial_noise_scale = float(spatial_noise_scale)
        self.scale_std_by_one_minus_tau = bool(scale_std_by_one_minus_tau)
        self.uncertainty_loss_exponent = float(uncertainty_loss_exponent)
        self.use_source_for_history = bool(use_source_for_history)
        if self.uncertainty_loss_exponent not in {0.0, 1.0, 2.0}:
            raise ValueError("`uncertainty_loss_exponent` must be 0, 1, or 2.")
        if (
            not math.isfinite(self.spatial_noise_scale)
            or self.spatial_noise_scale < 0
        ):
            raise ValueError("`spatial_noise_scale` must be finite and nonnegative.")
        if self.flow_matching.conditioning_embed_key is None:
            self.flow_matching.conditioning_embed_key = (
                self.spatial_conditioning_embed_key
            )
        self.flow_matching.scale_std_by_one_minus_tau = (
            self.scale_std_by_one_minus_tau
        )
        configured_conditioning_keys = {
            key
            for key in (
                self.flow_matching.noise_scale_embed_key,
                self.flow_matching.conditioning_embed_key,
            )
            if key is not None
        }
        if (
            configured_conditioning_keys or self.scale_std_by_one_minus_tau
        ) and self.spatial_conditioning_embed_key is None:
            raise ValueError(
                "Spatial noise or input conditioning requires "
                "`spatial_conditioning_embed_key`."
            )
        if configured_conditioning_keys - {self.spatial_conditioning_embed_key}:
            raise ValueError(
                "Flow-matching spatial-conditioning keys must match "
                "`spatial_conditioning_embed_key`."
            )

        self.deterministic_model = deterministic_model
        self.deterministic_model, matching_keys = load_from_state_dict(
            self.deterministic_model,
            deterministic_checkpoint_path,
            device="cpu",
            print_keys=False,
        )
        if not matching_keys:
            raise ValueError(
                "The deterministic checkpoint has no parameters matching the configured model."
            )
        self._freeze_deterministic_model()

    def _freeze_deterministic_model(self) -> None:
        self.deterministic_model.requires_grad_(False)
        self.deterministic_model.eval()

    def train(self, mode: bool = True) -> "LightningMGResidualFlowMatchingModel":
        super().train(mode)
        if hasattr(self, "deterministic_model"):
            self.deterministic_model.eval()
        return self

    def _history_mask(
        self, masks: Optional[Dict[int, torch.Tensor]], zoom: int
    ) -> Optional[torch.Tensor]:
        """Select known source values using the generation mask when enabled."""
        if not self.use_source_for_history or not masks:
            return None
        mask = masks.get(zoom, masks.get(str(zoom)))
        return None if mask is None else self.flow_matching._known_mask(mask)

    def _predict_deterministic(self, source, masks, emb, sample_configs):
        with torch.no_grad():
            prediction = self.deterministic_model(
                source, mask_zooms=masks, emb=emb, sample_configs=sample_configs,
            )
        channels = {prediction[zoom].shape[-1] for zoom in self.deterministic_zooms if zoom in prediction}
        if channels not in ({1}, {2}):
            raise ValueError("Deterministic zooms must all predict a mean or a mean and error scale")
        means, sigmas = {}, {} if channels == {2} else None
        for zoom, field in source.items():
            history = self._history_mask(masks, zoom)
            if zoom not in self.deterministic_zooms:
                means[zoom] = field
                if sigmas is not None:
                    sigmas[zoom] = torch.ones_like(field)
            else:
                value = prediction[zoom].detach()
                if sigmas is None:
                    mean = value
                else:
                    mean, sigmas[zoom] = split_mean_and_error_scale(value)
                means[zoom] = torch.where(history, field, mean) if history is not None else mean.clone()
            if history is not None and sigmas is not None:
                sigmas[zoom] = sigmas[zoom].masked_fill(history, 0)
        return means, sigmas

    @staticmethod
    def _masked_time_indices(
        mask: torch.Tensor,
        field: torch.Tensor,
        zoom: int,
    ) -> torch.Tensor:
        if mask.ndim < 3 or field.ndim < 3:
            raise ValueError(
                "Masked-only spatial conditioning requires tensors with a time "
                f"axis at dimension 2 for zoom {zoom}; got mask={tuple(mask.shape)} "
                f"and field={tuple(field.shape)}."
            )
        if mask.shape[2] != field.shape[2]:
            raise ValueError(
                "Spatial-conditioning mask and field time lengths must match at "
                f"zoom {zoom}; got {mask.shape[2]} and {field.shape[2]}."
            )

        masked = mask if mask.dtype == torch.bool else mask > 0
        mask_by_time = masked.movedim(2, 0).reshape(mask.shape[2], -1)
        fully_masked = mask_by_time.all(dim=1)
        fully_known = (~mask_by_time).all(dim=1)
        if not bool(torch.all(fully_masked | fully_known).item()):
            raise ValueError(
                "Masked-only spatial conditioning requires each timestep to be "
                f"consistently masked across the batch and field at zoom {zoom}."
            )

        indices = torch.nonzero(fully_masked, as_tuple=False).flatten()
        if indices.numel() == 0:
            raise ValueError(
                "Masked-only spatial conditioning requires at least one fully "
                f"masked timestep at deterministic zoom {zoom}."
            )
        return indices.to(device=field.device)

    def _build_spatial_conditioning(self, means, sigmas, masks):
        if sigmas is not None and self.spatial_noise_scale != 1.0:
            sigmas = {
                zoom: scale * self.spatial_noise_scale if zoom in self.deterministic_zooms else scale
                for zoom, scale in sigmas.items()
            }
        if self.spatial_conditioning_masked_only:
            selection = {
                zoom: self._masked_time_indices(masks[zoom], value, zoom)
                for zoom, value in means.items() if zoom in self.deterministic_zooms
            }
            means = {
                zoom: value.index_select(2, selection[zoom]) if zoom in selection else value
                for zoom, value in means.items()
            }
            if sigmas is not None:
                sigmas = {
                    zoom: value.index_select(2, selection[zoom]) if zoom in selection else value
                    for zoom, value in sigmas.items()
                }
        conditioning = {"mu": means}
        if sigmas is not None:
            conditioning["s"] = sigmas
        return conditioning

    def _loss_weights_from_sigma(self, sigmas, masks=None):
        if self.uncertainty_loss_exponent == 0:
            return None
        if not sigmas:
            raise ValueError("Uncertainty weighting requires deterministic mean and error scales")
        weights = {}
        for zoom in self.deterministic_zooms:
            sigma = sigmas[zoom].detach()
            history = self._history_mask(masks, zoom)
            if history is not None:
                sigma = sigma.masked_fill(history, 1)
            if sigma.dtype in {torch.float16, torch.bfloat16}:
                sigma = sigma.float()
            weights[zoom] = sigma.clamp_min(1e-6).pow(-self.uncertainty_loss_exponent)
        return weights

    def _prepare_flow_training_inputs(self, source, target, masks, emb, sample_configs):
        means, sigmas = self._predict_deterministic(source, masks, emb, sample_configs)
        conditioning = self._build_spatial_conditioning(means, sigmas, masks)
        residual = {zoom: value - means[zoom] for zoom, value in target.items()}
        residual = self._restore_unmasked_source_values(residual, source, masks)
        return residual, conditioning, self._loss_weights_from_sigma(sigmas, masks)

    def _predict_step(self, source, target, patches, masks, emb, *, sample_configs=None):
        configs = merge_sampling_dicts(sample_configs or self._get_sample_configs("predict"), patches)
        sample = self.prepare_residual_prediction(source, masks, emb, configs)
        return self._decode_prediction(sample(), target, configs)

    def prepare_residual_prediction(self, source, masks, emb, sample_configs):
        """Prepare a sampler that reuses the deterministic baseline across draws."""
        means, sigmas = self._predict_deterministic(source, masks, emb, sample_configs)
        conditioning = self._build_spatial_conditioning(means, sigmas, masks)
        residual = self._restore_unmasked_source_values(
            {zoom: torch.zeros_like(value) for zoom, value in means.items()}, source, masks,
        )
        return partial(self._sample_residual_prediction, means, residual, conditioning,
                       source, masks, emb, sample_configs)

    def _sample_residual_prediction(self, means, residual, conditioning, source, masks, emb, configs):
        residual = self._sample_flow(residual, masks, emb, configs, conditioning=conditioning)
        residual = self.flow_matching.decode_temporal_differences(residual, masks, emb)
        prediction = {zoom: means[zoom] + value for zoom, value in residual.items()}
        return self._restore_unmasked_source_values(prediction, source, masks)
