import argparse
import os
import shutil
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import healpy as hp
import hydra
import numpy as np
import torch
import xarray as xr
import zarr
from hydra.utils import instantiate
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import BasePredictionWriter
from omegaconf import DictConfig, ListConfig, OmegaConf

from .data.datasets_base import BaseDataset
from .data.pl_data_module import DataModule
from .modules.grids.grid_utils import decode_zooms
from .utils.helpers import load_from_state_dict, merge_sampling_dicts


PRECIPITATION_VARIABLE = "total_precipitation_6hr"


def _get_zoom_tensor(zoom_dict: Mapping[Any, torch.Tensor], zoom: int) -> torch.Tensor:
    if zoom in zoom_dict:
        return zoom_dict[zoom]
    zoom_str = str(zoom)
    if zoom_str in zoom_dict:
        return zoom_dict[zoom_str]
    raise KeyError(f"Zoom {zoom} not found. Available keys: {list(zoom_dict.keys())}")


def _grouped_variables(data_dict: Mapping[str, Any]) -> List[List[str]]:
    return [
        list(variables)
        for group_name, variables in data_dict["variables"].items()
        if group_name not in {"embedding", "embedding_1D"}
    ]


def _flatten_batch_indices(batch_indices: Any) -> List[int]:
    if batch_indices is None:
        return []
    if torch.is_tensor(batch_indices):
        return [int(idx) for idx in batch_indices.detach().cpu().view(-1).tolist()]
    if isinstance(batch_indices, np.ndarray):
        return [int(idx) for idx in batch_indices.reshape(-1).tolist()]
    if isinstance(batch_indices, (list, tuple)):
        out: List[int] = []
        for item in batch_indices:
            out.extend(_flatten_batch_indices(item))
        return out
    return [int(batch_indices)]


def _as_numpy_1d(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().view(-1).numpy()
    return np.asarray(value).reshape(-1)


def _as_file_list(files: Any) -> List[str]:
    if isinstance(files, ListConfig):
        return [str(file) for file in OmegaConf.to_container(files, resolve=True)]
    if isinstance(files, (list, tuple)):
        return [str(file) for file in files]
    return [str(files)]


def _create_array(
    group: Any,
    name: str,
    shape: Tuple[int, ...],
    chunks: Tuple[int, ...],
    dtype: Any,
    fill_value: Any,
    dimension_names: Sequence[str],
) -> Any:
    kwargs = {
        "shape": shape,
        "chunks": chunks,
        "dtype": dtype,
        "fill_value": fill_value,
    }
    try:
        array = group.create_array(name, dimension_names=tuple(dimension_names), **kwargs)
    except TypeError:
        try:
            array = group.create_array(name, **kwargs)
        except AttributeError:
            array = group.create_dataset(name, **kwargs)
    except AttributeError:
        array = group.create_dataset(name, **kwargs)

    array.attrs["_ARRAY_DIMENSIONS"] = list(dimension_names)
    return array


class HealPixZarrPredictionWriter(BasePredictionWriter):
    def __init__(
        self,
        output_path: str,
        dataset: BaseDataset,
        zoom: int,
        n_autoregressive_steps: int,
        ckpt_path: Optional[str] = None,
        overwrite: bool = False,
        time_chunk: int = 1,
        prediction_timedelta_chunk: Optional[int] = None,
        convention: str = "weatherbench2",
        include_initial_input_state: bool = False,
        lead_times: Optional[Sequence[int]] = None,
        combined_zoom: Optional[int] = None,
        n_members: int = 1,
        clamp_precipitation: bool = False,
    ) -> None:
        super().__init__(write_interval="batch")
        self.output_path = output_path
        self.dataset = dataset
        self.zoom = int(zoom)
        self.n_autoregressive_steps = int(n_autoregressive_steps)
        self.ckpt_path = ckpt_path
        self.overwrite = overwrite
        self.time_chunk = int(time_chunk)
        self.prediction_timedelta_chunk = int(prediction_timedelta_chunk or n_autoregressive_steps)
        self.convention = str(convention)
        self.include_initial_input_state = bool(include_initial_input_state)
        self.clamp_precipitation = clamp_precipitation

        self.grouped_variables = _grouped_variables(dataset.data_dict)
        self.variables = [var for group in self.grouped_variables for var in group]
        self.npix = int(hp.nside2npix(2 ** self.zoom))
        self.combined_zoom = (
            max(int(zoom) for zoom in dataset.sampling_zooms_target)
            if combined_zoom is None else combined_zoom
        )
        self.lead_times = lead_times
        self.n_members = n_members
        self.normalizer_zoom = (
            max(dataset.var_normalizers) if lead_times is None else self.combined_zoom
        )

        self._root = None
        self._arrays: Dict[str, Any] = {}
        self._time_lookup, self._time_coord, self._time_file = self._build_time_index()
        self._source_attrs, self._level_values = self._read_source_metadata()
        self._time_step = self._infer_time_step()

    @property
    def n_lead_times(self) -> int:
        if self.lead_times is not None:
            return len(self.lead_times)
        return self.n_autoregressive_steps + (1 if self.include_initial_input_state else 0)

    def _build_time_index(self) -> Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray]:
        time_lookup: "OrderedDict[Tuple[int, int], int]" = OrderedDict()
        rows = self.dataset.index_map[self.zoom]
        for row in rows:
            file_idx = int(row[0])
            for center_time_idx in row[2:]:
                key = (file_idx, int(center_time_idx))
                if key not in time_lookup:
                    time_lookup[key] = len(time_lookup)

        time_values_by_file = self._read_time_values()
        time_dtype = np.int64 if self.lead_times is None else np.result_type(*time_values_by_file.values())
        time_coord = np.zeros(len(time_lookup), dtype=time_dtype)
        time_file = np.zeros(len(time_lookup), dtype=np.int32)
        for key, time_array_idx in time_lookup.items():
            file_idx, source_time_idx = key
            time_file[time_array_idx] = file_idx
            time_coord[time_array_idx] = time_values_by_file[file_idx][source_time_idx]

        return dict(time_lookup), time_coord, time_file

    def _source_files_for_zoom(self) -> Sequence[str]:
        source_dict = self.dataset.data_dict["source"]
        if self.zoom in source_dict:
            return _as_file_list(source_dict[self.zoom]["files"])
        zoom_str = str(self.zoom)
        if zoom_str in source_dict:
            return _as_file_list(source_dict[zoom_str]["files"])
        source_zoom = max(int(zoom) for zoom in source_dict.keys())
        source_key = source_zoom if source_zoom in source_dict else str(source_zoom)
        return _as_file_list(source_dict[source_key]["files"])

    def _read_time_values(self) -> Dict[int, np.ndarray]:
        time_values_by_file = {}
        for file_idx, source_file in enumerate(self._source_files_for_zoom()):
            with xr.open_dataset(source_file, decode_times=False) as ds:
                time_values_by_file[file_idx] = np.asarray(ds.time.values)
        return time_values_by_file

    def _read_source_metadata(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[int, np.ndarray]]:
        source_attrs: Dict[str, Dict[str, Any]] = {}
        level_values: Dict[int, np.ndarray] = {}
        candidate_zooms = sorted({self.zoom, self.combined_zoom})
        for zoom in candidate_zooms:
            source_files = self._source_files_for_zoom_for_key(zoom)
            if not source_files:
                continue
            with xr.open_dataset(source_files[0], decode_times=False) as ds:
                for variable in self.variables:
                    if variable in ds and variable not in source_attrs:
                        source_attrs[variable] = dict(ds[variable].attrs)
                if "level" in ds.coords:
                    level_values[zoom] = np.asarray(ds["level"].values)

        return source_attrs, level_values

    def _infer_time_step(self) -> int | float:
        source_files = self._source_files_for_zoom()
        if not source_files:
            return 1
        with xr.open_dataset(source_files[0], decode_times=False) as ds:
            time_values = np.asarray(ds.time.values)
        if time_values.size < 2:
            return 1
        if self.lead_times is not None:
            return float(np.median(np.diff(time_values)))
        diffs = np.diff(time_values.astype(np.int64))
        if diffs.size == 0:
            return 1
        return int(np.median(diffs))

    def _source_files_for_zoom_for_key(self, zoom: int) -> Sequence[str]:
        source_dict = self.dataset.data_dict["source"]
        if zoom in source_dict:
            return _as_file_list(source_dict[zoom]["files"])
        zoom_str = str(zoom)
        if zoom_str in source_dict:
            return _as_file_list(source_dict[zoom_str]["files"])
        return self._source_files_for_zoom()

    def _init_group_store(
        self,
        group_root: Any,
        arrays: Dict[str, Any],
        zoom: int,
    ) -> None:
        npix = int(hp.nside2npix(2 ** zoom))

        lead_times = self.lead_times
        if lead_times is None:
            start_step = 0 if self.include_initial_input_state else 1
            lead_times = range(start_step, self.n_autoregressive_steps + 1)
        prediction_timedelta = np.asarray(lead_times, dtype=np.int64) * self._time_step
        valid_time = self._time_coord[:, None] + prediction_timedelta[None, :]
        self._write_coordinate_to_group(group_root, "time", self._time_coord, ("time",))
        self._write_coordinate_to_group(group_root, "time_file", self._time_file, ("time",))
        self._write_coordinate_to_group(
            group_root,
            "prediction_timedelta",
            prediction_timedelta,
            ("prediction_timedelta",),
        )
        self._write_coordinate_to_group(
            group_root,
            "valid_time",
            valid_time,
            ("time", "prediction_timedelta"),
        )
        if self.lead_times is not None:
            with xr.open_dataset(self._source_files_for_zoom()[0], decode_times=False) as dataset:
                time_attrs = {key: dataset.time.attrs[key] for key in ("units", "calendar") if key in dataset.time.attrs}
            group_root["time"].attrs.update(time_attrs)
            group_root["valid_time"].attrs.update(time_attrs)
            if " since " in time_attrs.get("units", ""):
                group_root["prediction_timedelta"].attrs["units"] = time_attrs["units"].split(" since ", 1)[0]
        self._write_coordinate_to_group(group_root, "cell", np.arange(npix, dtype=np.int64), ("cell",))
        if self.n_members > 1:
            self._write_coordinate_to_group(
                group_root, "member", np.arange(self.n_members, dtype=np.int64), ("member",)
            )
        if zoom in self._level_values:
            self._write_coordinate_to_group(group_root, "level", self._level_values[zoom], ("level",))

    def _ensure_group_arrays(
        self,
        group_root: Any,
        arrays: Dict[str, Any],
        prediction_groups: Sequence[Optional[Dict[int, torch.Tensor]]],
        zoom: int,
    ) -> None:
        npix = int(hp.nside2npix(2 ** zoom))

        for group_pred, variables in zip(prediction_groups, self.grouped_variables):
            if not group_pred:
                continue
            group_tensor = _get_zoom_tensor(group_pred, zoom)
            if int(group_tensor.shape[1]) != len(variables):
                raise ValueError(
                    "Prediction variable dimension does not match configured variable groups. "
                    f"shape={tuple(group_tensor.shape)}, variables={variables}"
                )
            for local_var_idx, variable in enumerate(variables):
                if variable in arrays:
                    continue
                arrays[variable] = self._create_variable_array_for_group(
                    group_root=group_root,
                    variable=variable,
                    sample_tensor=group_tensor[:, local_var_idx],
                    npix=npix,
                    n_lead=self.n_lead_times,
                )

    def _init_store(self, prediction: Mapping[str, Any]) -> None:
        if self._root is not None:
            return
        if os.path.exists(self.output_path):
            if not self.overwrite:
                raise FileExistsError(
                    f"Rollout output path already exists: {self.output_path}. "
                    "Set rollout.overwrite=true to replace it."
                )
            shutil.rmtree(self.output_path)
        output_dir = os.path.dirname(self.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        self._root = zarr.open_group(self.output_path, mode="w")
        self._root.attrs.update(
            {
                "healpix_nested": True,
                "healpix_zoom": self.combined_zoom,
                "n_autoregressive_steps": self.n_autoregressive_steps,
                "ckpt_path": self.ckpt_path,
                "source": (
                    "fieldspacenn multimodel rollout" if self.lead_times is not None
                    else "fieldspacenn autoregressive rollout combined"
                ),
                "convention": self.convention,
                "include_initial_input_state": self.include_initial_input_state,
            }
        )
        self._init_group_store(
            group_root=self._root,
            arrays=self._arrays,
            zoom=self.combined_zoom,
        )
        self._ensure_group_arrays(
            group_root=self._root,
            arrays=self._arrays,
            prediction_groups=prediction.get("output_combined") or prediction["output_members"][0],
            zoom=self.combined_zoom,
        )

    def _write_coordinate_to_group(self, group_root: Any, name: str, values: np.ndarray, dims: Sequence[str]) -> None:
        array = _create_array(
            group_root,
            name,
            shape=tuple(values.shape),
            chunks=tuple(values.shape) if values.shape else (),
            dtype=values.dtype,
            fill_value=0,
            dimension_names=dims,
        )
        array[...] = values

    def _create_variable_array_for_group(
        self,
        group_root: Any,
        variable: str,
        sample_tensor: torch.Tensor,
        npix: int,
        n_lead: Optional[int] = None,
    ) -> Any:
        _, tensor_n_lead, _, n_level, n_feature = sample_tensor.shape
        n_lead = int(n_lead if n_lead is not None else tensor_n_lead)
        time_chunk = min(self.time_chunk, max(1, len(self._time_coord)))
        prediction_timedelta_chunk = min(self.prediction_timedelta_chunk, max(1, int(n_lead)))

        if int(n_feature) != 1:
            shape = (len(self._time_coord), int(n_lead), int(n_level), npix, int(n_feature))
            chunks = (time_chunk, prediction_timedelta_chunk, int(n_level), npix, int(n_feature))
            dims = ("time", "prediction_timedelta", "level", "cell", "feature")
        elif int(n_level) == 1:
            shape = (len(self._time_coord), int(n_lead), npix)
            chunks = (time_chunk, prediction_timedelta_chunk, npix)
            dims = ("time", "prediction_timedelta", "cell")
        else:
            shape = (len(self._time_coord), int(n_lead), int(n_level), npix)
            chunks = (time_chunk, prediction_timedelta_chunk, int(n_level), npix)
            dims = ("time", "prediction_timedelta", "level", "cell")

        if self.n_members > 1:
            shape = (self.n_members, *shape)
            chunks = (1, *chunks)
            dims = ("member", *dims)

        array = _create_array(
            group_root,
            variable,
            shape=shape,
            chunks=chunks,
            dtype=np.float32,
            fill_value=np.nan,
            dimension_names=dims,
        )
        array.attrs.update(self._source_attrs.get(variable, {}))
        array.attrs["coordinates"] = "time prediction_timedelta valid_time cell"
        return array

    def _batch_time_indices(self, batch_indices: Any) -> np.ndarray:
        dataset_indices = _flatten_batch_indices(batch_indices)
        if not dataset_indices:
            raise ValueError("Lightning did not provide batch_indices; cannot place rollout output.")

        time_indices: List[int] = []
        rows = self.dataset.index_map[self.zoom]
        for dataset_idx in dataset_indices:
            row = rows[int(dataset_idx)]
            file_idx = int(row[0])
            for center_time_idx in row[2:]:
                time_indices.append(self._time_lookup[(file_idx, int(center_time_idx))])
        return np.asarray(time_indices, dtype=np.int64)

    def _batch_patch_cells(self, batch: Any, batch_size: int) -> List[np.ndarray]:
        patch_index_zooms = batch[-1]
        if self.zoom in patch_index_zooms:
            patch_indices = _as_numpy_1d(patch_index_zooms[self.zoom])
        else:
            patch_indices = _as_numpy_1d(patch_index_zooms[str(self.zoom)])
        if patch_indices.size != batch_size:
            raise ValueError(
                f"Patch index count {patch_indices.size} does not match output batch size {batch_size}."
            )
        return [
            self.dataset.get_indices_from_patch_idx(self.zoom, int(patch_idx)).reshape(-1)
            for patch_idx in patch_indices
        ]

    def _batch_patch_cells_for_zoom(
        self,
        patch_index_zooms: Mapping[Any, Any],
        batch_size: int,
        zoom: int,
    ) -> List[np.ndarray]:
        if zoom in patch_index_zooms:
            patch_indices = _as_numpy_1d(patch_index_zooms[zoom])
        else:
            patch_indices = _as_numpy_1d(patch_index_zooms[str(zoom)])
        if patch_indices.size != batch_size:
            raise ValueError(
                f"Patch index count {patch_indices.size} does not match output batch size {batch_size}."
            )
        return [
            self.dataset.get_indices_from_patch_idx(zoom, int(patch_idx)).reshape(-1)
            for patch_idx in patch_indices
        ]

    def _write_variable(
        self,
        arrays: Dict[str, Any],
        variable: str,
        tensor: torch.Tensor,
        time_indices: np.ndarray,
        cells: List[np.ndarray],
        lead_offset: int = 0,
        member: int = 0,
        is_forecast: bool = True,
    ) -> None:
        data = tensor.detach().cpu().float()
        if self.lead_times is None or self.dataset.normalize_data:
            data = self.dataset.var_normalizers[self.normalizer_zoom][variable].denormalize(data)
        if self.clamp_precipitation and is_forecast and variable == PRECIPITATION_VARIABLE:
            data = data.clamp_min(0)
        data_np = data.numpy().astype(np.float32, copy=False)

        for batch_pos, time_idx in enumerate(time_indices):
            cell_idx = cells[batch_pos]
            sample = data_np[batch_pos]
            lead_slice = slice(lead_offset, lead_offset + int(sample.shape[0]))
            indices = (time_idx, lead_slice)
            if self.n_members > 1:
                indices = (member, *indices)
            if sample.shape[-1] == 1:
                sample = sample[..., 0]

            if sample.ndim == 3 and sample.shape[-1] == 1:
                arrays[variable].oindex[(*indices, cell_idx)] = sample[:, :, 0]
            elif sample.ndim == 3:
                arrays[variable].oindex[(*indices, slice(None), cell_idx)] = np.moveaxis(sample, 1, 2)
            elif sample.ndim == 4:
                arrays[variable].oindex[(*indices, slice(None), cell_idx, slice(None))] = np.moveaxis(sample, 1, 2)
            else:
                raise ValueError(f"Unsupported sample shape for {variable}: {sample.shape}")

    def write_on_batch_end(
        self,
        trainer: Trainer,
        pl_module: Any,
        prediction: Mapping[str, Any],
        batch_indices: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int,
    ) -> None:
        if not trainer.is_global_zero:
            return
        if not prediction or not ("output_combined" in prediction or "output_members" in prediction):
            return

        self._init_store(prediction)
        time_indices = self._batch_time_indices(batch_indices)
        members = prediction["output_members"] if "output_members" in prediction else [prediction["output_combined"]]
        combined_first_group = next(group for group in members[0] if group)
        combined_batch_size = int(_get_zoom_tensor(combined_first_group, self.combined_zoom).shape[0])
        if time_indices.size != combined_batch_size:
            raise ValueError(
                f"Time index count {time_indices.size} does not match combined output batch size {combined_batch_size}."
            )
        if self.include_initial_input_state and "initial_input_combined" in prediction:
            self._ensure_group_arrays(
                group_root=self._root,
                arrays=self._arrays,
                prediction_groups=prediction["initial_input_combined"],
                zoom=self.combined_zoom,
            )
        self._ensure_group_arrays(
            group_root=self._root,
            arrays=self._arrays,
            prediction_groups=members[0],
            zoom=self.combined_zoom,
        )
        combined_cells = self._batch_patch_cells_for_zoom(
            patch_index_zooms=prediction["patch_index_zooms"],
            batch_size=combined_batch_size,
            zoom=self.combined_zoom,
        )
        if self.include_initial_input_state:
            if "initial_input_combined" not in prediction:
                raise ValueError(
                    "Prediction output is missing `initial_input_combined` required for lead_time=0."
                )
            for group_pred, variables in zip(prediction["initial_input_combined"], self.grouped_variables):
                if not group_pred:
                    continue
                group_tensor = _get_zoom_tensor(group_pred, self.combined_zoom)
                for local_var_idx, variable in enumerate(variables):
                    self._write_variable(
                        self._arrays,
                        variable,
                        group_tensor[:, local_var_idx],
                        time_indices,
                        combined_cells,
                        is_forecast=False,
                    )
        for member, groups in enumerate(members):
            for group_pred, variables in zip(groups, self.grouped_variables):
                if not group_pred:
                    continue
                group_tensor = _get_zoom_tensor(group_pred, self.combined_zoom)
                for local_var_idx, variable in enumerate(variables):
                    self._write_variable(
                        self._arrays,
                        variable,
                        group_tensor[:, local_var_idx],
                        time_indices,
                        combined_cells,
                        lead_offset=1 if self.include_initial_input_state else 0,
                        member=member,
                    )


def build_prediction_trainer(
    trainer_cfg: DictConfig,
    run_name: str,
) -> Trainer:
    # Use a clean root dir so Lightning does not auto-resume an HPC checkpoint
    # from the training snapshot directory during prediction-only runs.
    # Force fp32 here so prediction matches the manual validation/reference path.
    root_dir = Path(
        tempfile.mkdtemp(prefix=f"fieldspacenn_{run_name}_", dir="/tmp")
    )
    return instantiate(
        trainer_cfg,
        default_root_dir=str(root_dir),
        callbacks=[],
        logger=False,
        enable_checkpointing=False,
        precision="32-true",
    )


@hydra.main(version_base=None, config_path="../configs/", config_name="era5_prediction_rollout")
def _single_model_rollout(cfg: DictConfig) -> None:
    test_dataset: BaseDataset = instantiate(cfg.dataloader.dataset, data_dict=cfg.data_split["test"])

    model: Any = instantiate(cfg.model)
    if cfg.ckpt_path is not None:
        model = load_from_state_dict(model, cfg.ckpt_path, print_keys=True, device=model.device)[0]

    data_module: DataModule = instantiate(cfg.dataloader.datamodule, dataset_test=test_dataset)

    zoom = int(cfg.rollout.zoom) if cfg.rollout.zoom is not None else max(model.model.in_zooms)
    writer = HealPixZarrPredictionWriter(
        output_path=cfg.rollout.output_path,
        dataset=test_dataset,
        zoom=zoom,
        n_autoregressive_steps=model.n_autoregressive_steps,
        ckpt_path=cfg.ckpt_path,
        overwrite=cfg.rollout.overwrite,
        time_chunk=cfg.rollout.time_chunk,
        prediction_timedelta_chunk=cfg.rollout.prediction_timedelta_chunk,
        convention=cfg.rollout.convention,
        include_initial_input_state=cfg.rollout.include_initial_input_state,
        clamp_precipitation=cfg.rollout.get("clamp_precipitation", False),
    )

    trainer = build_prediction_trainer(cfg.trainer, run_name="rollout")
    trainer.callbacks.append(writer)

    start_time = time.time()
    trainer.predict(
        model=model,
        dataloaders=data_module.test_dataloader(),
        return_predictions=False,
    )
    zarr.consolidate_metadata(cfg.rollout.output_path)
    end_time = time.time()
    print(f"Wrote rollout to {cfg.rollout.output_path}")
    print(f"Rollout time: {end_time - start_time:.2f} seconds")
    print("Rollout config:")
    print(OmegaConf.to_yaml(cfg.rollout))


def rollout(cfg: Optional[DictConfig] = None) -> None:
    if cfg is not None:
        _single_model_rollout(cfg)
        return
    if any(arg == "--rollout-config" or arg.startswith("--rollout-config=") for arg in sys.argv[1:]):
        parser = argparse.ArgumentParser(description="Run a YAML-configured multi-model forecast.")
        parser.add_argument("--rollout-config", required=True, type=Path)
        parser.add_argument("overrides", nargs="*", help="Hydra overrides such as stages.coarse.repeat=1.")
        args = parser.parse_args()
        from .multimodel_rollout import run_rollout

        run_rollout(args.rollout_config, overrides=args.overrides)
        return
    _single_model_rollout()


if __name__ == "__main__":
    rollout()
