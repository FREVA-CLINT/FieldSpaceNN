import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from lightning.pytorch.utilities import rank_zero_only

from .mg_flowmatching_model import MGFlowMatchingModel
from ..mg_transformer.pl_mg_model import LightningMGModel
from ..mg_transformer.pl_mg_probabilistic import LightningProbabilisticModel
from ...modules.flowmatching.mg_flow_matching import MGFlowMatching
from ...modules.flowmatching.mg_sampler import EulerFlowSampler
from ...modules.grids.grid_utils import decode_zooms
from ...utils.helpers import merge_sampling_dicts


class LightningMGFlowMatchingModel(LightningMGModel, LightningProbabilisticModel):
    """
    Lightning wrapper for sequential multi-block flow-matching training and inference.
    """

    def __init__(
        self,
        model: MGFlowMatchingModel,
        flow_matching: MGFlowMatching,
        lr_groups: Mapping[str, Mapping[str, Any]],
        lambda_loss_dict: Mapping[str, Any],
        data_variables: Optional[Mapping[str, Any]] = None,
        weight_decay: float = 0.0,
        sampler: str = "euler",
        n_samples: int = 1,
        max_batchsize: int = -1,
        decode_zooms: bool = True,
        sampling_steps_per_block: int = 50,
        block_loss_weights: Optional[Sequence[float]] = None,
        restore_unmasked_source_after_prediction: bool = False,
    ) -> None:
        """
        Initialize the multi-block flow-matching Lightning wrapper.
        """
        super().__init__(
            model=model,
            lr_groups=lr_groups,
            lambda_loss_dict=lambda_loss_dict,
            data_variables=data_variables,
            weight_decay=weight_decay,
        )

        self.flow_matching: MGFlowMatching = flow_matching
        if sampler != "euler":
            raise ValueError(f"`sampler` must be 'euler', got `{sampler}`.")
        self.sampler: EulerFlowSampler = EulerFlowSampler(self.flow_matching)

        self.n_samples: int = int(n_samples)
        self.max_batchsize: int = int(max_batchsize)
        self.decode_zooms: bool = bool(decode_zooms)
        self.restore_unmasked_source_after_prediction: bool = bool(
            restore_unmasked_source_after_prediction
        )
        self.sampling_steps_per_block: int = int(sampling_steps_per_block)
        if self.sampling_steps_per_block <= 0:
            raise ValueError("`sampling_steps_per_block` must be > 0.")

        if block_loss_weights is None:
            self.block_loss_weights: List[float] = [1.0 / float(self.model.n_blocks)] * self.model.n_blocks
        else:
            if len(block_loss_weights) != self.model.n_blocks:
                raise ValueError(
                    "`block_loss_weights` length must match model.n_blocks. "
                    f"Got {len(block_loss_weights)} vs {self.model.n_blocks}."
                )
            self.block_loss_weights = [float(weight) for weight in block_loss_weights]

    def _get_sample_configs(self, stage):
        if stage == "predict":
            dataset = self.trainer.predict_dataloaders.dataset
        else:
            dataset = getattr(self.trainer.datamodule, f"dataset_{stage}")
        return dataset.sampling_zooms_collate or dataset.sampling_zooms

    def _prepare_flow_training_inputs(self, source, target, masks, emb, sample_configs):
        return dict(target), None, None

    def _compute_flow_losses(self, output, target, masks, emb, configs, prefix, weights):
        reference = next(iter(target.values()))
        variable_weights = self._variable_weights(reference, emb)
        normalizer = reference.shape[1] if self.loss_aggregation == "mean" else 1
        loss, metrics = self.loss_zooms(
            output, target, mask=masks, sample_configs=configs, prefix=f"{prefix}/",
            emb=emb, variable_weight_map=variable_weights, normalizer=normalizer,
            elementwise_weights=weights,
        )
        if self.loss_composed.has_elements:
            zoom = max(target)
            composed, composed_metrics = self.loss_composed(
                decode_zooms(output, configs, zoom), decode_zooms(target, configs, zoom),
                mask=decode_zooms(masks, configs, zoom) if masks else None,
                sample_configs=configs, prefix=f"{prefix}/composed_", emb=emb,
                variable_weight_map=variable_weights, normalizer=normalizer,
            )
            loss = loss + composed
            metrics.update(composed_metrics)
        return loss, metrics

    def _step(self, batch, batch_idx: int, stage: str):
        source, target, masks, emb, patches = batch
        configs = merge_sampling_dicts(self._get_sample_configs(stage), patches)
        endpoints, conditioning, weights = self._prepare_flow_training_inputs(
            source, target, masks, emb, configs,
        )
        reference = next(iter(endpoints.values()))
        total_loss = reference.new_zeros(())
        metrics = {}
        for index, block_weight in enumerate(self.block_loss_weights):
            block = self.model.get_block(index)
            time_range = self.model.get_time_range(index)
            times = self.flow_matching.sample_times(reference.shape[0], reference.device, time_range)
            target_velocity, velocity, _ = self.flow_matching.training_losses(
                block, endpoints, times, mask_zooms=masks, emb=emb,
                conditioning=conditioning, sample_configs=configs,
            )
            loss, block_metrics = self._compute_flow_losses(
                velocity, target_velocity, masks, emb, configs, f"{stage}/block_{index}", weights,
            )
            total_loss = total_loss + block_weight * loss
            metrics.update(block_metrics)
        self.log_dict({f"{stage}/total_loss": total_loss.item()}, prog_bar=True)
        self.log_dict(metrics, logger=True)
        if stage == "val" and batch_idx == 0 and rank_zero_only.rank == 0:
            with torch.no_grad():
                output = self._predict_step(source, target, patches, masks, emb, sample_configs=configs)
            self.logger.log_tensor_plot(
                plot_types=["healpix_plot_zooms_var"], input=source, output=output, gt=target,
                mask=masks, sample_configs=configs, emb=emb, plot_name=f"epoch_{self.current_epoch}",
            )
        return total_loss

    def predict_step(self, batch, batch_idx: int):
        return LightningProbabilisticModel.predict_step(self, batch, batch_idx)

    def _select_block_for_time(self, time_value: float, inference: bool = False) -> int:
        ranges = [self.model.get_time_range(i, inference=inference) for i in range(self.model.n_blocks)]
        for index, (start, end) in enumerate(ranges):
            if start - 1e-8 <= time_value <= end + 1e-8:
                return index
        return min(range(len(ranges)), key=lambda index: abs(time_value - sum(ranges[index]) / 2))

    def _sample_flow(self, fields, masks, emb, sample_configs, conditioning=None):
        state = None
        for index in range(self.model.n_blocks):
            state = self.sampler.sample_loop(
                self.model.get_block(index), fields, state=state,
                mask_zooms=masks, emb=emb, conditioning=conditioning, sample_configs=sample_configs,
                time_range=self.model.get_time_range(index, inference=True),
                n_steps=self.sampling_steps_per_block,
            )
        return state

    def _restore_unmasked_source_values(self, output, source, masks):
        return self.sampler._apply_known_values(output, source, masks)

    def _decode_prediction(self, prediction, target, configs):
        if not self.decode_zooms or not prediction:
            return prediction
        return decode_zooms(prediction, configs, max(target or self.model.in_zooms))

    def _predict_step(self, source, target, patches, masks, emb, *, sample_configs=None):
        configs = merge_sampling_dicts(sample_configs or self._get_sample_configs("predict"), patches)
        output = self._sample_flow(source, masks, emb, configs)
        if self.restore_unmasked_source_after_prediction:
            output = self._restore_unmasked_source_values(output, source, masks)
        output = self.flow_matching.decode_temporal_differences(output, masks, emb)
        return self._decode_prediction(output, target, configs)
