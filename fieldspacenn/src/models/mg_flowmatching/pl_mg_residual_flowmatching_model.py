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
        self, mask_group: Optional[Dict[int, torch.Tensor]], zoom: int
    ) -> Optional[torch.Tensor]:
        """Select known source values using the generation mask when enabled."""
        if not self.use_source_for_history or not mask_group:
            return None
        mask = mask_group.get(zoom, mask_group.get(str(zoom)))
        return None if mask is None else self.flow_matching._known_mask(mask)

    def _predict_deterministic(
        self,
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
        sample_configs: Mapping[int, Dict[str, Any]],
    ) -> tuple[
        List[Optional[Dict[int, torch.Tensor]]],
        List[Optional[Dict[int, torch.Tensor]]],
    ]:
        with torch.no_grad():
            prediction_groups = self.deterministic_model(
                x_zooms_groups=self._copy_groups(source_groups),
                mask_zooms_groups=mask_groups,
                emb_groups=emb_groups,
                sample_configs=sample_configs,
            )
        mean_groups: List[Optional[Dict[int, torch.Tensor]]] = []
        sigma_groups: List[Optional[Dict[int, torch.Tensor]]] = []
        channels = {
            int(prediction.shape[-1])
            for prediction_group in prediction_groups
            if prediction_group
            for zoom, prediction in prediction_group.items()
            if int(zoom) in self.deterministic_zooms
        }
        if len(channels) != 1 or next(iter(channels)) not in {1, 2}:
            raise ValueError(
                "Configured deterministic zooms present in the batch must "
                "consistently output one mean channel or two mean/error channels."
            )
        has_error_scale = next(iter(channels)) == 2

        for group_index, prediction_group in enumerate(prediction_groups):
            if not prediction_group:
                mean_groups.append(prediction_group)
                sigma_groups.append(prediction_group)
                continue

            source_group = source_groups[group_index]
            if not source_group:
                raise ValueError(
                    "Deterministic output requires a matching source group."
                )
            means: Dict[int, torch.Tensor] = {}
            sigmas: Optional[Dict[int, torch.Tensor]] = (
                {} if has_error_scale else None
            )
            mask_group = (
                mask_groups[group_index]
                if mask_groups and group_index < len(mask_groups)
                else None
            )
            for zoom, source in source_group.items():
                zoom = int(zoom)
                history = self._history_mask(mask_group, zoom)
                if zoom not in self.deterministic_zooms:
                    means[zoom] = source
                    if sigmas is not None:
                        sigmas[zoom] = torch.ones_like(source)
                else:
                    if zoom not in prediction_group:
                        raise ValueError(
                            f"Deterministic model output is missing zoom {zoom}."
                        )
                    prediction = prediction_group[zoom].detach()
                    if sigmas is not None:
                        mean, sigmas[zoom] = split_mean_and_error_scale(prediction)
                    else:
                        mean = prediction
                    if history is not None:
                        mean = torch.where(history.expand_as(mean), source, mean)
                    elif sigmas is not None:
                        # Avoid retaining the storage of the two-channel prediction.
                        mean = mean.clone()
                    means[zoom] = mean

                if history is not None and sigmas is not None:
                    sigmas[zoom] = sigmas[zoom].masked_fill(history, 0.0)
            mean_groups.append(means)
            sigma_groups.append(sigmas)
        return mean_groups, sigma_groups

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

    def _build_spatial_conditioning(
        self,
        mean_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        sigma_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
    ) -> List[Optional[Dict[str, Dict[int, torch.Tensor]]]]:
        if not len(mean_groups) == len(sigma_groups) == len(mask_groups):
            raise ValueError(
                "Mean, scale, and mask groups must have matching lengths."
            )

        conditioning_groups: List[
            Optional[Dict[str, Dict[int, torch.Tensor]]]
        ] = []
        for mean_group, sigma_group, mask_group in zip(
            mean_groups,
            sigma_groups,
            mask_groups,
        ):
            if mean_group is None:
                conditioning_groups.append(None)
                continue

            if sigma_group is not None and self.spatial_noise_scale != 1.0:
                sigma_group = {
                    zoom: scale * self.spatial_noise_scale
                    if zoom in self.deterministic_zooms
                    else scale
                    for zoom, scale in sigma_group.items()
                }

            if not self.spatial_conditioning_masked_only:
                conditioning = {"mu": mean_group}
                if sigma_group is not None:
                    conditioning["s"] = sigma_group
                conditioning_groups.append(conditioning)
                continue

            masked_means: Dict[int, torch.Tensor] = {}
            masked_scales: Optional[Dict[int, torch.Tensor]] = (
                {} if sigma_group is not None else None
            )
            for zoom, mean in mean_group.items():
                zoom = int(zoom)
                if zoom not in self.deterministic_zooms:
                    masked_means[zoom] = mean
                    if masked_scales is not None:
                        assert sigma_group is not None
                        masked_scales[zoom] = sigma_group[zoom]
                    continue
                if mask_group is None:
                    raise ValueError(
                        "Masked-only spatial conditioning requires a mask group."
                    )
                mask = mask_group.get(zoom)
                if mask is None:
                    mask = mask_group.get(str(zoom))
                if not isinstance(mask, torch.Tensor):
                    raise ValueError(
                        "Masked-only spatial conditioning is missing a mask for "
                        f"deterministic zoom {zoom}."
                    )

                indices = self._masked_time_indices(mask, mean, zoom)
                masked_means[zoom] = mean.index_select(2, indices)
                if masked_scales is not None:
                    assert sigma_group is not None
                    scale = sigma_group[zoom]
                    if scale.shape[2] != mean.shape[2]:
                        raise ValueError(
                            "Spatial-conditioning mean and scale time lengths must "
                            f"match at zoom {zoom}; got {mean.shape[2]} and "
                            f"{scale.shape[2]}."
                        )
                    masked_scales[zoom] = scale.index_select(2, indices)

            conditioning = {"mu": masked_means}
            if masked_scales is not None:
                conditioning["s"] = masked_scales
            conditioning_groups.append(conditioning)
        return conditioning_groups

    @staticmethod
    def _apply_group_operation(
        left_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        right_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        operation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> List[Optional[Dict[int, torch.Tensor]]]:
        if len(left_groups) != len(right_groups):
            raise ValueError("Prediction and target group counts must match.")

        output_groups: List[Optional[Dict[int, torch.Tensor]]] = []
        for left_group, right_group in zip(left_groups, right_groups):
            if left_group is None and right_group is None:
                output_groups.append(None)
                continue
            if not left_group or not right_group:
                raise ValueError("Prediction and target groups must have matching values.")
            if left_group.keys() != right_group.keys():
                raise ValueError("Prediction and target groups must have matching zooms.")
            output_groups.append({
                int(zoom): operation(left_group[zoom], right_group[zoom])
                for zoom in left_group
            })
        return output_groups

    def _loss_weights_from_sigma(
        self,
        sigma_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Optional[Sequence[Optional[Dict[int, torch.Tensor]]]] = None,
    ) -> Optional[List[Optional[Dict[int, torch.Tensor]]]]:
        if self.uncertainty_loss_exponent == 0:
            return None
        if not any(sigma_groups):
            raise ValueError(
                "Uncertainty loss preconditioning requires a deterministic model "
                "that predicts mean and log variance."
            )

        weights: List[Optional[Dict[int, torch.Tensor]]] = []
        for group_index, sigma_group in enumerate(sigma_groups):
            if not sigma_group:
                weights.append(None)
                continue
            group_weights = {}
            mask_group = (
                mask_groups[group_index]
                if mask_groups and group_index < len(mask_groups)
                else None
            )
            for zoom, sigma in sigma_group.items():
                if zoom in self.deterministic_zooms:
                    sigma = sigma.detach()
                    history = self._history_mask(mask_group, zoom)
                    if history is not None:
                        # Known values have zero conditioning noise and unit loss weight.
                        sigma = sigma.masked_fill(history, 1.0)
                    # Inverse variance can exceed the float16 range.
                    if sigma.dtype in {torch.float16, torch.bfloat16}:
                        sigma = sigma.float()
                    group_weights[zoom] = sigma.clamp_min(1e-6).pow(
                        -self.uncertainty_loss_exponent
                    )
            weights.append(group_weights)
        return weights

    def _prepare_flow_training_inputs(
        self,
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        target_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
        sample_configs: Mapping[int, Dict[str, Any]],
        *,
        include_loss_weights: bool = True,
    ) -> tuple[
        List[Optional[Dict[int, torch.Tensor]]],
        List[Optional[Dict[str, Dict[int, torch.Tensor]]]],
        Optional[List[Optional[Dict[int, torch.Tensor]]]],
    ]:
        deterministic_groups, sigma_groups = self._predict_deterministic(
            source_groups,
            mask_groups,
            emb_groups,
            sample_configs,
        )
        conditioning_groups = self._build_spatial_conditioning(
            deterministic_groups,
            sigma_groups,
            mask_groups,
        )
        residual_groups = self._apply_group_operation(
            target_groups,
            deterministic_groups,
            operator.sub,
        )
        return (
            self._preserve_known_source_values(
                residual_groups,
                source_groups,
                mask_groups,
            ),
            conditioning_groups,
            self._loss_weights_from_sigma(sigma_groups, mask_groups) if include_loss_weights else None,
        )

    def _prepare_flow_target_groups(
        self,
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        target_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
        sample_configs: Mapping[int, Dict[str, Any]],
    ) -> List[Optional[Dict[int, torch.Tensor]]]:
        residual_groups, _ = self._prepare_flow_target_and_conditioning(
            source_groups,
            target_groups,
            mask_groups,
            emb_groups,
            sample_configs,
        )
        return residual_groups

    def _prepare_flow_target_and_conditioning(
        self,
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        target_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
        sample_configs: Mapping[int, Dict[str, Any]],
    ) -> tuple[
        List[Optional[Dict[int, torch.Tensor]]],
        Optional[List[Optional[Dict[str, Dict[int, torch.Tensor]]]]],
    ]:
        residual_groups, conditioning_groups, _ = self._prepare_flow_training_inputs(
            source_groups,
            target_groups,
            mask_groups,
            emb_groups,
            sample_configs,
            include_loss_weights=False,
        )
        return residual_groups, conditioning_groups

    @staticmethod
    def _preserve_known_source_values(
        residual_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
    ) -> List[Optional[Dict[int, torch.Tensor]]]:
        """Keep observed source values as conditioning inside the residual flow."""
        conditioned_groups: List[Optional[Dict[int, torch.Tensor]]] = []
        for residual_group, source_group, mask_group in zip(
            residual_groups,
            source_groups,
            mask_groups,
        ):
            if not residual_group or not source_group or not mask_group:
                conditioned_groups.append(residual_group)
                continue

            conditioned_group: Dict[int, torch.Tensor] = {}
            for zoom, residual in residual_group.items():
                mask = mask_group[zoom]
                known = ~mask if mask.dtype == torch.bool else mask <= 0
                conditioned_group[int(zoom)] = torch.where(
                    known.expand_as(residual),
                    source_group[zoom],
                    residual,
                )
            conditioned_groups.append(conditioned_group)
        return conditioned_groups

    def _reconstruct_flow_prediction(
        self,
        flow_prediction_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
        sample_configs: Mapping[int, Dict[str, Any]],
        conditioning_groups: Optional[
            Sequence[Optional[Mapping[str, Mapping[int, torch.Tensor]]]]
        ] = None,
    ) -> List[Optional[Dict[int, torch.Tensor]]]:
        if self.spatial_conditioning_masked_only and conditioning_groups is not None:
            prediction_groups: List[Optional[Dict[int, torch.Tensor]]] = []
            for group_index, residual_group in enumerate(flow_prediction_groups):
                if residual_group is None:
                    prediction_groups.append(None)
                    continue
                conditioning = conditioning_groups[group_index]
                if conditioning is None:
                    raise ValueError(
                        "Residual reconstruction requires spatial conditioning."
                    )
                mean_group = conditioning["mu"]
                mask_group = mask_groups[group_index]
                predictions: Dict[int, torch.Tensor] = {}
                for zoom, residual in residual_group.items():
                    mean = mean_group[int(zoom)]
                    if mean.shape == residual.shape:
                        predictions[int(zoom)] = residual + mean
                        continue
                    mask = None if mask_group is None else mask_group.get(int(zoom))
                    if mask is None and mask_group is not None:
                        mask = mask_group.get(str(zoom))
                    if not isinstance(mask, torch.Tensor):
                        raise ValueError(
                            "Masked-only residual reconstruction requires a mask "
                            f"for zoom {zoom}."
                        )
                    indices = self._masked_time_indices(
                        mask,
                        residual,
                        int(zoom),
                    )
                    if mean.shape[2] != indices.numel():
                        raise ValueError(
                            "Masked spatial-conditioning time length must match the "
                            f"number of selected timesteps at zoom {zoom}; got "
                            f"{mean.shape[2]} and {indices.numel()}."
                        )
                    prediction = residual.clone()
                    prediction.index_copy_(
                        2,
                        indices,
                        residual.index_select(2, indices) + mean,
                    )
                    predictions[int(zoom)] = prediction
                prediction_groups.append(predictions)
            return self._restore_unmasked_source_values(
                prediction_groups,
                source_groups,
                mask_groups,
            )

        deterministic_groups = (
            [
                None
                if conditioning is None
                else {
                    int(zoom): value
                    for zoom, value in conditioning["mu"].items()
                }
                for conditioning in conditioning_groups
            ]
            if conditioning_groups is not None
            else self._predict_deterministic(
                source_groups,
                mask_groups,
                emb_groups,
                sample_configs,
            )[0]
        )
        prediction_groups = self._apply_group_operation(
            deterministic_groups,
            flow_prediction_groups,
            operator.add,
        )
        return self._restore_unmasked_source_values(
            prediction_groups,
            source_groups,
            mask_groups,
        )

    def _predict_step(
        self,
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        target_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        patch_index_zooms: Dict[int, torch.Tensor],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
    ) -> List[Optional[Dict[int, torch.Tensor]]]:
        sample_configs = self._get_sample_configs(stage="predict")
        sample_configs = merge_sampling_dicts(sample_configs, patch_index_zooms)
        sample = self.prepare_residual_prediction(
            source_groups, mask_groups, emb_groups, sample_configs
        )
        return self._decode_prediction_groups(
            sample(), target_groups, sample_configs
        )

    def prepare_residual_prediction(
        self,
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Optional[Sequence[Optional[Dict[int, torch.Tensor]]]],
        emb_groups: Optional[Sequence[Optional[Dict[str, Any]]]],
        sample_configs: Mapping[int, Dict[str, Any]],
    ) -> Callable[[], List[Optional[Dict[int, torch.Tensor]]]]:
        """Return a sampler that reuses the deterministic baseline for these inputs."""
        mask_groups = mask_groups if mask_groups is not None else [None] * len(source_groups)
        emb_groups = [
            dict(group) if group else {}
            for group in (
                emb_groups
                if emb_groups is not None
                else [None] * len(source_groups)
            )
        ]

        deterministic_groups, sigma_groups = self._predict_deterministic(
            source_groups,
            mask_groups,
            emb_groups,
            sample_configs,
        )
        conditioning_groups = self._build_spatial_conditioning(
            deterministic_groups,
            sigma_groups,
            mask_groups,
        )
        residual_template = [
            {int(zoom): torch.zeros_like(tensor) for zoom, tensor in group.items()}
            if group else None
            for group in deterministic_groups
        ]
        residual_template = self._preserve_known_source_values(
            residual_template,
            source_groups,
            mask_groups,
        )
        return partial(
            self._sample_residual_prediction,
            deterministic_groups,
            residual_template,
            conditioning_groups,
            source_groups,
            mask_groups,
            emb_groups,
            sample_configs,
        )

    def _sample_residual_prediction(
        self,
        deterministic_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        residual_template: Sequence[Optional[Dict[int, torch.Tensor]]],
        conditioning_groups: Sequence[Optional[Mapping[str, Mapping[int, torch.Tensor]]]],
        source_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        mask_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        emb_groups: Sequence[Optional[Dict[str, Any]]],
        sample_configs: Mapping[int, Dict[str, Any]],
    ) -> List[Optional[Dict[int, torch.Tensor]]]:
        """Draw one residual forecast from the prepared deterministic baseline."""
        residual_groups = self._sample_flow_groups(
            residual_template,
            mask_groups,
            emb_groups,
            sample_configs,
            conditioning_groups=conditioning_groups,
        )
        if self.flow_matching.temporal_difference:
            residual_groups = self.flow_matching.decode_temporal_differences(
                residual_groups,
                mask_groups,
                emb_groups,
            )

        prediction_groups = self._apply_group_operation(
            deterministic_groups,
            residual_groups,
            operator.add,
        )
        return self._restore_unmasked_source_values(
            prediction_groups,
            source_groups,
            mask_groups,
        )
