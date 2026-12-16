from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, List

import torch
from lightning.pytorch.utilities import rank_zero_only

from ...utils.helpers import merge_sampling_dicts
from ...modules.grids.grid_utils import decode_zooms
from .pl_mg_model import LightningMGModel

ROLLOUT_TIME_ALIGNED_EMBED_KEYS = (
    "StaticVariableEmbedder",
    "TimeEmbedder",
    "TimeProgressEmbedder",
    "TimeIndexEmbedder",
)


def _clone_embedding_value(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        cloned_dict = {}
        for key, item in value.items():
            normalized_key = (
                int(key) if isinstance(key, (int, str)) and str(key).lstrip("-").isdigit() else key
            )
            cloned_dict[normalized_key] = _clone_embedding_value(item)
        return cloned_dict
    return value


def get_rollout_embedding_time_slice(
    zoom: int,
    sample_configs_emb: Mapping[int, Dict[str, Any]],
    sample_configs_source: Mapping[int, Dict[str, Any]],
    step_idx: int,
    emb_time_len: int,
) -> slice:
    if zoom not in sample_configs_source:
        raise ValueError(f"Missing source sampling config for zoom {zoom}.")
    if zoom not in sample_configs_emb:
        raise ValueError(f"Missing embedding sampling config for zoom {zoom}.")

    source_cfg = sample_configs_source[zoom]
    emb_cfg = sample_configs_emb[zoom]
    source_n_past = int(source_cfg["n_past_ts"])
    source_n_future = int(source_cfg["n_future_ts"])
    emb_n_past = int(emb_cfg["n_past_ts"])
    emb_n_future = int(emb_cfg["n_future_ts"])

    source_time_len = source_n_past + source_n_future + 1
    start = emb_n_past - source_n_past + int(step_idx)
    end = start + source_time_len

    if start < 0 or end > emb_time_len:
        raise ValueError(
            f"Autoregressive rollout step {step_idx} at zoom {zoom} requires embedding time range "
            f"[{start}, {end}) inside a loaded embedding window of length {emb_time_len}. "
            f"Source window uses n_past_ts={source_n_past}, n_future_ts={source_n_future}; "
            f"embedding window uses n_past_ts={emb_n_past}, n_future_ts={emb_n_future}."
        )

    return slice(start, end)


def slice_rollout_embedding_zoom_map(
    embedding_map: Mapping[int, torch.Tensor],
    sample_configs_emb: Mapping[int, Dict[str, Any]],
    sample_configs_source: Mapping[int, Dict[str, Any]],
    step_idx: int,
) -> Dict[int, torch.Tensor]:
    aligned_embeddings: Dict[int, torch.Tensor] = {}
    for zoom_key, tensor in embedding_map.items():
        zoom = int(zoom_key)
        if tensor.ndim < 2:
            aligned_embeddings[zoom] = tensor.clone()
            continue

        time_slice = get_rollout_embedding_time_slice(
            zoom=zoom,
            sample_configs_emb=sample_configs_emb,
            sample_configs_source=sample_configs_source,
            step_idx=step_idx,
            emb_time_len=int(tensor.shape[1]),
        )
        aligned_embeddings[zoom] = tensor[:, time_slice].clone()

    return aligned_embeddings


def align_embeddings_to_rollout_step(emb, sample_configs_emb, sample_configs_source, step_idx):
    return {
        name: (
            slice_rollout_embedding_zoom_map(
                value, sample_configs_emb, sample_configs_source, step_idx
            )
            if name in ROLLOUT_TIME_ALIGNED_EMBED_KEYS and isinstance(value, Mapping)
            else _clone_embedding_value(value)
        )
        for name, value in (emb or {}).items()
    }


def _unwrap_dataset(dataset: Optional[Any]) -> Optional[Any]:
    current = dataset
    while current is not None and hasattr(current, "dataset"):
        nested = getattr(current, "dataset")
        if nested is None or nested is current:
            break
        current = nested
    return current


class LightningMGAutoregressiveModel(LightningMGModel):
    def __init__(
        self,
        model: Any,
        lr_groups: Mapping[str, Mapping[str, Any]],
        lambda_loss_dict: Mapping[str, Any],
        data_variables: Optional[Mapping[str, Any]] = None,
        weight_decay: float = 0.0,
        lambda_loss_groups: list = [],
        n_autoregressive_steps: int = 1,
        return_all_steps: bool = False,
    ) -> None:
        super().__init__(
            model=model,
            lr_groups=lr_groups,
            lambda_loss_dict=lambda_loss_dict,
            data_variables=data_variables,
            weight_decay=weight_decay,
            lambda_loss_groups=lambda_loss_groups,
        )
        if n_autoregressive_steps < 1:
            raise ValueError("n_autoregressive_steps must be at least 1.")
        self.n_autoregressive_steps = int(n_autoregressive_steps)
        self.return_all_steps = return_all_steps

    def _get_active_dataset(self) -> Optional[Any]:
        trainer = getattr(self, "trainer", None)
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            predict_dataloaders = getattr(trainer, "predict_dataloaders", None)
            predict_dataset = _unwrap_dataset(getattr(predict_dataloaders, "dataset", None))
            return predict_dataset

        for dataset_name in ("dataset_train", "dataset_val", "dataset_predict", "dataset_test"):
            dataset = _unwrap_dataset(getattr(datamodule, dataset_name, None))
            if dataset is not None:
                return dataset

        return None

    def forward_autoregressive(
        self,
        x_zooms: Dict[int, torch.Tensor],
        mask_zooms: Optional[Dict[int, torch.Tensor]] = None,
        emb: Optional[Dict[str, Any]] = None,
        sample_configs: Optional[Mapping[int, Dict[str, Any]]] = None,
        sample_configs_emb: Optional[Mapping[int, Dict[str, Any]]] = None,
        out_zoom: Optional[int] = None,
        n_steps: int = 0,
        return_all_steps: bool = False,
        **kwargs: Any,
    ):
        if n_steps <= 0:
            return [] if return_all_steps else dict(x_zooms)
        current = dict(x_zooms)
        configs = sample_configs or {}
        embedding_configs = sample_configs_emb or configs
        dataset = self._get_active_dataset()
        mask_ts_mode = getattr(dataset, "mask_ts_mode", "repeat")
        target_time_shift = getattr(dataset, "target_time_shift", 0)

        output_steps = []
        forecast = {zoom: [] for zoom in current}
        for step in range(n_steps):
            current_emb = align_embeddings_to_rollout_step(emb, embedding_configs, configs, step)
            output = self(current, mask_zooms=mask_zooms, emb=current_emb,
                          sample_configs=configs, out_zoom=out_zoom, **kwargs)
            next_fields = dict(current)
            for zoom in current.keys() & output.keys():
                last = output[zoom][:, :, -1:]
                base = current[zoom] if target_time_shift else output[zoom]
                rolled = torch.cat((base[:, :, 1:], last), dim=2)
                if not target_time_shift and mask_ts_mode == "zero":
                    rolled[:, :, -1] = 0
                next_fields[zoom] = rolled
                if not return_all_steps:
                    forecast[zoom].append(last)
            if return_all_steps:
                output_steps.append(next_fields)
            current = next_fields
        if return_all_steps:
            return output_steps
        return {zoom: torch.cat(values, dim=2) for zoom, values in forecast.items() if values}

    def get_losses(
        self, source, target, sample_configs, sample_configs_target=None,
        mask_zooms=None, emb=None, prefix="", sample_configs_emb=None,
    ):
        output = self.forward_autoregressive(
            source, mask_zooms=mask_zooms, emb=emb, sample_configs=sample_configs,
            sample_configs_emb=sample_configs_emb, n_steps=self.n_autoregressive_steps,
        )
        return self._compute_losses_from_output(
            output, target, sample_configs_target or sample_configs, mask_zooms, emb, prefix,
        )

    def _step(self, batch, batch_idx: int, stage: str):
        dataset = _unwrap_dataset(getattr(self.trainer.datamodule, f"dataset_{stage}"))
        source, target, masks, emb, patches = batch
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        target_cfg = merge_sampling_dicts(dataset.sampling_zooms_target, patches)
        emb_cfg = merge_sampling_dicts(dataset.sample_configs_emb, patches)
        loss, metrics, output = self.get_losses(
            source, target, configs, sample_configs_target=target_cfg, sample_configs_emb=emb_cfg,
            mask_zooms=masks, emb=emb, prefix=stage,
        )
        self.log_dict({f"{'validate' if stage == 'val' else stage}/total_loss": loss.item()}, prog_bar=True)
        self.log_dict(metrics, logger=True)
        if stage == "val" and batch_idx == 0 and rank_zero_only.rank == 0 and output:
            self.logger.log_tensor_plot(
                plot_types=["healpix_plot_zooms_var"], input=source, output=output, gt=target,
                mask=masks, sample_configs=configs, emb=emb, plot_name=f"epoch_{self.current_epoch}",
            )
        return loss

    def predict_step(self, batch, batch_idx: int):
        dataset = _unwrap_dataset(self.trainer.predict_dataloaders.dataset)
        source, target, masks, emb, patches = batch
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        target_cfg = merge_sampling_dicts(dataset.sampling_zooms_target, patches)
        emb_cfg = merge_sampling_dicts(dataset.sample_configs_emb, patches)
        output = self.forward_autoregressive(
            source, mask_zooms=masks, emb=emb, sample_configs=configs,
            sample_configs_emb=emb_cfg, n_steps=self.n_autoregressive_steps,
            return_all_steps=self.return_all_steps,
        )
        combined_zoom = max(target_cfg)
        initial = {zoom: tensor[:, :, -1:].clone() for zoom, tensor in source.items()}
        def compose(fields):
            return decode_zooms(fields, target_cfg, combined_zoom) if fields else {}
        return {
            "initial_input": initial,
            "initial_input_combined": compose(initial),
            "output": output,
            "output_combined": [compose(step) for step in output] if self.return_all_steps else compose(output),
            "patch_index_zooms": patches,
        }
