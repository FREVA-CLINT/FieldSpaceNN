import copy
import math
from numbers import Integral, Real
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import xarray as xr
from omegaconf import DictConfig, ListConfig, OmegaConf
from einops import rearrange
from torch.utils.data import Dataset
from xarray.coding.times import decode_cf_datetime
import warnings
warnings.filterwarnings("ignore", message=".*fails while guessing")
warnings.filterwarnings("ignore", message="ZarrUserWarning.*")

from ..modules.grids.grid_utils import get_coords_as_tensor,get_grid_type_from_var,get_mapping_weights,to_zoom, encode_zooms, decode_zooms, get_zoom_from_npix
from . import normalizer as normalizers
from ..utils.normalization import NormDictInput, load_norm_dict


# Reuse fully loaded files between train/validation dataset instances in the
# same process. This avoids holding duplicate copies when both splits point to
# the same backing stores.
_IN_MEMORY_DATASET_CACHE: Dict[str, xr.Dataset] = {}


def skewed_random_p(
    size: Union[int, Sequence[int], torch.Size],
    exponent: float = 2,
    max_p: float = 0.9,
) -> torch.Tensor:
    """
    Generate a skewed random probability tensor.

    :param size: Output size for the generated tensor (any torch.Size-compatible shape).
    :param exponent: Exponent controlling the skew of the distribution.
    :param max_p: Maximum probability value.
    :return: Tensor of shape ``size`` with values in ``[0, max_p]``.
    """
    uniform_random = torch.rand(size)
    skewed_random = max_p * (1 - uniform_random ** exponent)
    return skewed_random

def invert_dict(d: Mapping[Any, Any]) -> Dict[Any, List[Any]]:
    """
    Invert a dictionary mapping values to lists of keys.

    :param d: Input mapping to invert.
    :return: Dictionary that groups original keys by their values.
    """
    inverted_d = {}
    for key, value in d.items():
        inverted_d.setdefault(value, []).append(key)
    return inverted_d


def _normalize_sampling_times_emb_config(
    sampling_times_emb_cfg: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, int]]:
    """
    Normalize the optional shared embedding time-window configuration.

    Supported format:
    - dict: ``{n_past_ts: 3, n_future_ts: 1}``
    """
    if isinstance(sampling_times_emb_cfg, DictConfig):
        sampling_times_emb_cfg = OmegaConf.to_container(sampling_times_emb_cfg, resolve=True)

    if sampling_times_emb_cfg is None:
        return None

    if not isinstance(sampling_times_emb_cfg, Mapping):
        raise ValueError(
            f"Unsupported `sampling_times_emb` config type: {type(sampling_times_emb_cfg)}. "
            "Use a mapping with `n_past_ts` and `n_future_ts`."
        )

    missing_keys = [key for key in ("n_past_ts", "n_future_ts") if key not in sampling_times_emb_cfg]
    if missing_keys:
        raise ValueError(
            "`sampling_times_emb` must define both `n_past_ts` and `n_future_ts`. "
            f"Missing keys: {missing_keys}."
        )

    return {
        "n_past_ts": int(sampling_times_emb_cfg["n_past_ts"]),
        "n_future_ts": int(sampling_times_emb_cfg["n_future_ts"]),
    }


def _build_sample_configs_emb(
    sampling_zooms: Mapping[int, Mapping[str, Any]],
    sampling_times_emb: Optional[Mapping[str, int]],
) -> Dict[int, Dict[str, Any]]:
    """
    Build per-zoom embedding sample configs from source zoom configs plus a shared time window.
    """
    sample_configs_emb: Dict[int, Dict[str, Any]] = {
        int(zoom): copy.deepcopy(config)
        for zoom, config in sampling_zooms.items()
    }

    if sampling_times_emb is None:
        return sample_configs_emb

    n_past_ts = int(sampling_times_emb["n_past_ts"])
    n_future_ts = int(sampling_times_emb["n_future_ts"])
    for zoom in sample_configs_emb.keys():
        sample_configs_emb[zoom]["n_past_ts"] = n_past_ts
        sample_configs_emb[zoom]["n_future_ts"] = n_future_ts

    return sample_configs_emb


def _validate_probability(value: Any, parameter_name: str) -> float:
    """Return a finite probability in the inclusive interval [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"`{parameter_name}` must be a numeric probability in [0, 1].")
    probability = float(value)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"`{parameter_name}` must be finite and in [0, 1], got {value!r}.")
    return probability


def _validate_minimum_span(value: Any, parameter_name: str) -> int:
    """Return a non-negative integer minimum retained span."""
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError(f"`{parameter_name}` must be a non-negative integer, got {value!r}.")
    return int(value)


def _validate_dropout_indices(
    value: Any,
    parameter_name: str,
    expected_length: int,
) -> torch.Tensor:
    """Validate a fixed binary time-step dropout mask."""
    if value is None:
        return torch.zeros(expected_length, dtype=torch.bool)
    if not isinstance(value, (list, tuple, ListConfig, np.ndarray, torch.Tensor)):
        raise ValueError(
            f"`{parameter_name}` must be a binary sequence of length {expected_length}."
        )

    values = torch.as_tensor(list(value) if isinstance(value, ListConfig) else value)
    if values.ndim != 1 or values.numel() != expected_length:
        raise ValueError(
            f"`{parameter_name}` must have length {expected_length}, got shape {tuple(values.shape)}."
        )
    if values.dtype != torch.bool and not torch.all((values == 0) | (values == 1)):
        raise ValueError(f"`{parameter_name}` values must be binary (0/1 or bool).")
    return values.to(dtype=torch.bool)

#def create_mask(random_p, drop_mask, ):

class BaseDataset(Dataset):
    def __init__(
        self,
        mapping_fcn: Optional[Callable[..., Any]] = None,
        norm_dict: NormDictInput = None,
        lazy_load: bool = True,
        load_into_memory: bool = False,
        mask_zooms: Optional[Mapping[int, Any]] = None,
        p_dropout: float = 0,
        p_dropout_all: float = 0,
        random_p: bool = False,
        skewness_exp: float = 2,
        n_sample_variables: int = -1,
        deterministic: bool = False,
        output_binary_mask: bool = False,
        output_differences: bool = True,
        apply_diff: bool = True,
        output_max_zoom_only: bool = False,
        normalize_data: bool = True,
        mask_ts_mode: str = 'repeat',
        variables_as_features: bool = False,
        target_time_shift: int = 0,
        overwrite_depths: Optional[Sequence[float]] = None,
    ) -> None:
        """
        Initialize the dataset with sampling, masking, and normalization settings.

        :param mapping_fcn: Callable to build mapping weights between grids.
        :param norm_dict: Optional normalization-statistics mapping or legacy path to
            a YAML/JSON file. If omitted, data is left unchanged.
        :param lazy_load: Whether to lazily load xarray datasets.
        :param load_into_memory: Whether to load every unique source/target file once
            and serve all samples from a process-wide in-memory cache. This takes
            precedence over ``lazy_load``.
        :param mask_zooms: Optional mask configuration per zoom level.
        :param p_dropout: Base dropout probability for spatial masking.
        :param p_dropout_all: Probability to drop entire samples across zooms.
        :param random_p: Whether to sample dropout probabilities per variable.
        :param skewness_exp: Exponent used for skewed dropout sampling.
        :param n_sample_variables: Number of variables to sample per group (-1 for all).
        :param deterministic: Whether to use deterministic sampling behavior.
        :param output_binary_mask: Whether to output binary masks.
        :param output_differences: Whether to output temporal differences.
        :param apply_diff: Whether to apply zoom-difference transforms.
        :param output_max_zoom_only: Whether to output only the max zoom results.
        :param normalize_data: Whether to normalize variables with saved stats.
        :param mask_ts_mode: Strategy for masking the last timestep.
        :param variables_as_features: Whether to treat variables as features.
        :param target_time_shift: Shift applied to target sample centers relative to source centers.
        :param overwrite_depths: Optional replacement values for the vertical ``level``
            coordinate. Applied only when the loaded variables expose a ``level`` dimension.
        :return: None.
        """
        super(BaseDataset, self).__init__()

        if not hasattr(self, "sampling_zooms_target") or self.sampling_zooms_target is None:
            self.sampling_zooms_target = copy.deepcopy(self.sampling_zooms)
        if not hasattr(self, "sampling_times_emb"):
            self.sampling_times_emb = None

        self.sampling_zooms = {int(k): v for k, v in self.sampling_zooms.items()}
        self.sampling_zooms_target = {int(k): v for k, v in self.sampling_zooms_target.items()}
        self.target_encode_zooms: List[int] = sorted(self.sampling_zooms_target.keys())
        self.sampling_times_emb = _normalize_sampling_times_emb_config(self.sampling_times_emb)
        self.zooms: List[int] = sorted(self.sampling_zooms.keys())
        for zoom in self.zooms:
            if zoom not in self.sampling_zooms_target:
                self.sampling_zooms_target[zoom] = copy.deepcopy(self.sampling_zooms[zoom])
        self.sample_configs_emb: Dict[int, Dict[str, Any]] = _build_sample_configs_emb(
            self.sampling_zooms,
            self.sampling_times_emb,
        )
        self.zoom_patch_sample: List[int] = [self.sampling_zooms[zoom]['zoom_patch_sample'] for zoom in self.zooms]
        self.zoom_time_steps_past: List[int] = [self.sampling_zooms[zoom]['n_past_ts'] for zoom in self.zooms]
        self.zoom_time_steps_future: List[int] = [self.sampling_zooms[zoom]['n_future_ts'] for zoom in self.zooms]
        self.zoom_time_steps_past_target: List[int] = [self.sampling_zooms_target[zoom]['n_past_ts'] for zoom in self.zooms]
        self.zoom_time_steps_future_target: List[int] = [self.sampling_zooms_target[zoom]['n_future_ts'] for zoom in self.zooms]
        self.zoom_time_steps_past_emb: List[int] = [self.sample_configs_emb[zoom]['n_past_ts'] for zoom in self.zooms]
        self.zoom_time_steps_future_emb: List[int] = [self.sample_configs_emb[zoom]['n_future_ts'] for zoom in self.zooms]

        self.norm_dict = load_norm_dict(norm_dict)
        self.lazy_load: bool = lazy_load
        self.load_into_memory: bool = bool(load_into_memory)
        self._in_memory_datasets: Dict[str, xr.Dataset] = {}
        self.random_p: bool = random_p
        self.p_dropout: float = p_dropout
        self.skewness_exp: float = skewness_exp
        self.n_sample_variables: int = n_sample_variables
        self.deterministic: bool = deterministic
        self.output_differences: bool = output_differences
        self.output_binary_mask: bool = output_binary_mask
        self.mask_zooms: Optional[Mapping[int, Any]] = mask_zooms
        self.apply_diff: bool = apply_diff
        self.output_max_zoom_only: bool = output_max_zoom_only
        self.variables_as_features: bool = variables_as_features

        self.target_time_shift: int = target_time_shift
        self.overwrite_depths: Optional[torch.Tensor] = (
            torch.as_tensor(overwrite_depths, dtype=torch.float32)
            if overwrite_depths is not None
            else None
        )

        self.mask_ts_mode: str = mask_ts_mode
        self.p_dropout_all_zooms: Dict[int, float] = dict(
            zip(self.zooms, [self.sampling_zooms[zoom].get("p_drop", 0) for zoom in self.zooms])
        )
        self.p_drop_var_zooms: Dict[int, float] = {
            zoom: _validate_probability(
                self.sampling_zooms[zoom].get("p_drop_var", 0.0),
                f"sampling_zooms[{zoom}].p_drop_var",
            )
            for zoom in self.zooms
        }
        self.mask_n_last_ts_zooms: Dict[int, int] = dict(
            zip(self.zooms, [self.sampling_zooms[zoom].get("mask_n_last_ts", 0) for zoom in self.zooms])
        )

        self.p_dropout_all: float = p_dropout_all
        self._configure_time_step_masking()


        if "files" in self.data_dict['source'].keys():
            all_files = self.data_dict['source']["files"]

        all_files = []
        for data in self.data_dict['source'].values():
            if isinstance(data['files'], list) or isinstance(data['files'], ListConfig):
                all_files += data['files']
            else:
                all_files.append(data['files'])
        
        
        
        self.max_time_step_past: int = max(self.zoom_time_steps_past)
        self.max_time_step_future: int = max(self.zoom_time_steps_future)

        unique_time_steps_past = len(torch.tensor(self.zoom_time_steps_past).unique()) == 1
        unique_time_steps_future = len(torch.tensor(self.zoom_time_steps_future).unique()) == 1
        unique_zoom_patch_sample = len(torch.tensor(self.zoom_patch_sample).unique()) == 1

        if "timesteps" in self.data_dict.keys():
            self.sample_timesteps: List[int] = []
            for t in self.data_dict["timesteps"]:
                if isinstance(t, int) or "-" not in t:
                    self.sample_timesteps.append(int(t))
                else:
                    start, end = map(int, t.split("-"))
                    self.sample_timesteps += list(range(start, end))
            self.sample_timesteps = self.sample_timesteps
        else:
            self.sample_timesteps: Optional[List[int]] = None

        self.time_steps_files: List[int] = []
        for k, file in enumerate(self.data_dict['source'][self.zooms[0]]['files']):
            with xr.open_dataset(file) as ds:
                self.time_steps_files.append(len(ds.time))

        # Build index map of (file, time window, region) per zoom.
        # Store index maps as compact numpy arrays to reduce Python object overhead.
        # Each row is one independent sample: [file_idx, region_idx, center_time].
        self.index_map: Dict[int, List[List[int]]] = dict(
            zip(self.zooms, [[] for _ in self.zooms])
        )
        for file_idx, total_timesteps in enumerate(self.time_steps_files):
            # Ensure both source and target windows are inside the dataset.
            start_bounds = []
            end_bounds = []
            for zoom in self.zooms:
                n_past_ts_source = self.sampling_zooms[zoom]['n_past_ts']
                n_future_ts_source = self.sampling_zooms[zoom]['n_future_ts']
                n_past_ts_target = self.sampling_zooms_target[zoom]['n_past_ts']
                n_future_ts_target = self.sampling_zooms_target[zoom]['n_future_ts']
                n_past_ts_emb = self.sample_configs_emb[zoom]['n_past_ts']
                n_future_ts_emb = self.sample_configs_emb[zoom]['n_future_ts']

                start_bounds.append(max(
                    n_past_ts_source,
                    n_past_ts_target - self.target_time_shift,
                    n_past_ts_emb,
                ))
                end_bounds.append(min(
                    total_timesteps - 1 - n_future_ts_source,
                    total_timesteps - 1 - n_future_ts_target - self.target_time_shift,
                    total_timesteps - 1 - n_future_ts_emb,
                ))

            start_idx = max(start_bounds)
            end_idx = min(end_bounds)

            if end_idx < start_idx:
                continue

            if self.sample_timesteps is None:
                time_indices = list(range(start_idx, end_idx + 1))
            else:
                time_indices = [t for t in self.sample_timesteps if start_idx <= t <= end_idx]

            if len(time_indices) == 0:
                continue

            for center_time in time_indices:
                for zoom in self.zooms:
                    for region_idx_max in range(self.indices[max(self.zooms)].shape[0]):
                        if self.sampling_zooms[zoom]['zoom_patch_sample'] == -1:
                            region_idx_zoom = 0
                        else:
                            region_idx_zoom = region_idx_max//4**(self.sampling_zooms[max(self.zooms)]['zoom_patch_sample'] - self.sampling_zooms[zoom]['zoom_patch_sample'])

                        row = [int(file_idx), int(region_idx_zoom), int(center_time)]
                        self.index_map[zoom].append(row)
                
        self.index_map = {
            z: np.asarray(idx_map, dtype=np.int32) for z, idx_map in self.index_map.items()
        }

        variables = self.data_dict["variables"]
        self.variables = list(variables["fields"])
        self.static_variables = list(variables.get("embedding", ()))
        self.forcing_variables = list(variables.get("embedding_1D", ()))
        if not self.variables:
            raise ValueError("Configure at least one field variable")

        all_variables = self.variables + self.static_variables
        with xr.open_dataset(self.data_dict["source"][self.zooms[0]]["files"][0]) as reference:
            self.channel_variables: List[str] = []
            channel_levels = []
            level_indices = []
            for name in self.variables:
                levels = (
                    self._resolve_depth_values(reference[name]["level"].values).tolist()
                    if "level" in reference[name].dims
                    else [float("nan")]
                )
                self.channel_variables.extend([name] * len(levels))
                channel_levels.extend(levels)
                level_indices.extend(range(len(levels)))
            self.channel_levels = torch.tensor(channel_levels, dtype=torch.float32)
            self.channel_level_indices = torch.tensor(level_indices, dtype=torch.long)
            self.vars_grid_types = {
                name: get_grid_type_from_var(reference, name) for name in all_variables
            }
            self.grid_types = list(dict.fromkeys(self.vars_grid_types.values()))
            coords = [get_coords_as_tensor(reference, grid_type=grid) for grid in self.grid_types]

        self.grid_types_vars = invert_dict(self.vars_grid_types)

        unique_files = np.unique(np.array(all_files))

        self.single_source: bool = len(unique_files) == 1
        self.mapping: Dict[int, Dict[Any, Any]] = {}
        if self.single_source:
            # Single-source: build a shared mapping at the highest zoom and reuse across zooms.
            mapping_hr = dict(
                zip(self.grid_types, [mapping_fcn(coords_, max(self.zooms))[max(self.zooms)] for coords_ in coords])
            )
            self.mapping[max(self.zooms)] = mapping_hr
        else:
            for zoom in self.zooms:
                # Multi-source: build a per-zoom mapping using that zoom's grid.
                mapping_grid_type = {}
                for grid_type in self.grid_types:
                    with xr.open_dataset(self.data_dict['source'][zoom]['files'][0]) as ds:
                        coords = get_coords_as_tensor(ds, grid_type=grid_type)
                        mapping_grid_type[grid_type] = mapping_fcn(coords, zoom)[zoom]
                self.mapping[zoom] = mapping_grid_type

        self.load_once: bool = (
            unique_time_steps_past and unique_time_steps_future and unique_zoom_patch_sample and self.single_source
        )

        normalization_config = self.norm_dict

        self.var_normalizers: Dict[int, Dict[str, Any]] = {}
        self.forcing_normalizers: Dict[int, Dict[str, Any]] = {}
        for zoom in self.zooms:
            self.var_normalizers[zoom] = {}
            self.forcing_normalizers[zoom] = {}
            for var in all_variables:
                if normalization_config is None:
                    self.var_normalizers[zoom][var] = normalizers.IdentityNormalizer()
                elif str(zoom) in normalization_config[var].keys():
                    # Zoom-specific stats override global stats when available.
                    norm_class = normalization_config[var][str(zoom)]['normalizer']['class']
                    assert norm_class in normalizers.__dict__.keys(), f'normalizer class {norm_class} not defined'
                    self.var_normalizers[zoom][var] = normalizers.__getattribute__(norm_class)(
                        normalization_config[var][str(zoom)]['stats'],
                        normalization_config[var][str(zoom)]['normalizer'])
                else:
                    norm_class = normalization_config[var]['normalizer']['class']
                    assert norm_class in normalizers.__dict__.keys(), f'normalizer class {norm_class} not defined'
                    self.var_normalizers[zoom][var] = normalizers.__getattribute__(norm_class)(
                        normalization_config[var]['stats'],
                        normalization_config[var]['normalizer'])

            # Forcings may use the normalizer configuration, but raw physical
            # values remain valid when no statistics have been provided.
            for var in self.forcing_variables:
                if normalization_config is None or var not in normalization_config:
                    continue
                if str(zoom) in normalization_config[var].keys():
                    norm_definition = normalization_config[var][str(zoom)]
                else:
                    norm_definition = normalization_config[var]
                norm_class = norm_definition['normalizer']['class']
                assert norm_class in normalizers.__dict__.keys(), f'normalizer class {norm_class} not defined'
                self.forcing_normalizers[zoom][var] = normalizers.__getattribute__(norm_class)(
                    norm_definition['stats'],
                    norm_definition['normalizer'])
        self.normalize_data: bool = normalize_data
        self.len_dataset: int = len(list(self.index_map.values())[0])

        if self.load_into_memory:
            self._preload_datasets()


    def _configure_time_step_masking(self) -> None:
        """Validate temporal masking settings stored on each source zoom."""
        self.p_drop_ts_zooms: Dict[int, float] = {}
        self.min_unmasked_ts_zooms: Dict[int, int] = {}
        self.dropout_indices_zooms: Dict[int, torch.Tensor] = {}
        for zoom in self.zooms:
            sampling = self.sampling_zooms[zoom]
            probability = _validate_probability(
                sampling.get("p_drop_ts", 0.0),
                f"sampling_zooms[{zoom}].p_drop_ts",
            )
            minimum_span = _validate_minimum_span(
                sampling.get("min_unmasked_ts", 0),
                f"sampling_zooms[{zoom}].min_unmasked_ts",
            )
            window_length = (
                1
                + int(sampling["n_past_ts"])
                + int(sampling["n_future_ts"])
            )
            if minimum_span > window_length:
                raise ValueError(
                    f"Minimum unmasked span {minimum_span} for zoom {zoom} exceeds "
                    f"its source-window length {window_length}."
                )
            dropout_indices = _validate_dropout_indices(
                sampling.get("dropout_indices"),
                f"sampling_zooms[{zoom}].dropout_indices",
                expected_length=window_length,
            )
            self.p_drop_ts_zooms[zoom] = probability
            self.min_unmasked_ts_zooms[zoom] = minimum_span
            self.dropout_indices_zooms[zoom] = dropout_indices

    def _time_offsets(self, zoom: int) -> torch.Tensor:
        """Return center-relative offsets for one zoom's source window."""
        sampling = self.sampling_zooms[zoom]
        return torch.arange(
            -int(sampling["n_past_ts"]),
            int(sampling["n_future_ts"]) + 1,
            dtype=torch.long,
        )

    @staticmethod
    def _mask_short_unmasked_runs(mask: torch.Tensor, minimum_span: int) -> torch.Tensor:
        """Mask every retained run shorter than ``minimum_span``."""
        if minimum_span <= 1 or mask.numel() == 0:
            return mask.clone()

        result = mask.clone()
        run_start: Optional[int] = None
        for index in range(mask.numel() + 1):
            is_unmasked = index < mask.numel() and not bool(mask[index])
            if is_unmasked and run_start is None:
                run_start = index
            elif not is_unmasked and run_start is not None:
                if index - run_start < minimum_span:
                    result[run_start:index] = True
                run_start = None
        return result

    def _generate_time_step_masks(self) -> Dict[int, torch.Tensor]:
        """Draw additional masks per zoom and inherit all lower-zoom masks."""
        masks: Dict[int, torch.Tensor] = {}
        masked_lower_offsets = set()
        for zoom in self.zooms:
            offsets = self._time_offsets(zoom)
            probability = self.p_drop_ts_zooms[zoom]
            if probability == 0:
                mask = torch.zeros(offsets.numel(), dtype=torch.bool)
            elif probability == 1:
                mask = torch.ones(offsets.numel(), dtype=torch.bool)
            else:
                mask = torch.rand(offsets.numel()) < probability

            mask = torch.logical_or(mask, self.dropout_indices_zooms[zoom])

            if masked_lower_offsets:
                inherited = torch.tensor(
                    [int(offset) in masked_lower_offsets for offset in offsets],
                    dtype=torch.bool,
                )
                mask = torch.logical_or(mask, inherited)
            mask = self._mask_short_unmasked_runs(
                mask,
                self.min_unmasked_ts_zooms[zoom],
            )
            masks[zoom] = mask
            masked_lower_offsets.update(
                int(offset) for offset in offsets[mask].tolist()
            )
        return masks

    @staticmethod
    def _merge_time_step_mask(
        existing_mask: Optional[torch.Tensor],
        time_step_mask: torch.Tensor,
        data: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast and merge a temporal mask into a field mask."""
        if data.ndim != 4:
            raise ValueError(f"Expected unbatched field data with 4 dims, got {tuple(data.shape)}.")
        if time_step_mask.numel() != data.shape[1]:
            raise ValueError(
                f"Time-step mask length {time_step_mask.numel()} does not match "
                f"field time length {data.shape[1]}."
            )
        temporal = time_step_mask.view(1, -1, 1, 1).expand(
            data.shape[0],
            data.shape[1],
            data.shape[2],
            1,
        )
        if existing_mask is None:
            return temporal.clone()
        if existing_mask.dtype.is_floating_point:
            merged = existing_mask.clone()
            merged[temporal.expand_as(merged)] = 0
            return merged
        return torch.logical_or(existing_mask.to(torch.bool), temporal.expand_as(existing_mask))

    def _generate_variable_masks(
        self,
        n_variables: int,
        zooms: Optional[Sequence[int]] = None,
    ) -> Dict[int, torch.Tensor]:
        """Draw per-variable masks and inherit every mask from lower zooms."""
        variable_masks: Dict[int, torch.Tensor] = {}
        inherited = torch.zeros(n_variables, dtype=torch.bool)
        active_zooms = self.zooms if zooms is None else sorted(zooms)
        for zoom in active_zooms:
            probability = self.p_drop_var_zooms[zoom]
            if probability == 0:
                mask = torch.zeros(n_variables, dtype=torch.bool)
            elif probability == 1:
                mask = torch.ones(n_variables, dtype=torch.bool)
            else:
                mask = torch.rand(n_variables) < probability
            inherited = torch.logical_or(inherited, mask)
            variable_masks[zoom] = inherited.clone()
        return variable_masks

    @staticmethod
    def _merge_variable_mask(
        existing_mask: Optional[torch.Tensor],
        variable_mask: torch.Tensor,
        data: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast and merge a per-variable mask into a field mask."""
        if data.ndim != 4:
            raise ValueError(f"Expected unbatched field data with 4 dims, got {tuple(data.shape)}.")
        if variable_mask.numel() != data.shape[0]:
            raise ValueError(
                f"Variable mask length {variable_mask.numel()} does not match "
                f"field variable count {data.shape[0]}."
            )
        per_variable = variable_mask.view(-1, 1, 1, 1).expand(
            data.shape[0],
            data.shape[1],
            data.shape[2],
            1,
        )
        if existing_mask is None:
            return per_variable.clone()
        if existing_mask.dtype.is_floating_point:
            merged = existing_mask.clone()
            merged[per_variable.expand_as(merged)] = 0
            return merged
        return torch.logical_or(
            existing_mask.to(torch.bool),
            per_variable.expand_as(existing_mask),
        )


    def _dataset_file_paths(self) -> List[str]:
        """Return unique source and target file paths in configuration order."""
        paths: List[str] = []
        for role in ("source", "target"):
            role_config = self.data_dict.get(role)
            if not role_config:
                continue

            entries = [role_config] if "files" in role_config else role_config.values()
            for entry in entries:
                files = entry["files"]
                if isinstance(files, (list, tuple, ListConfig)):
                    paths.extend(str(path) for path in files)
                else:
                    paths.append(str(files))

        return list(dict.fromkeys(paths))

    def _preload_datasets(self) -> None:
        """Load all configured datasets and retain process-wide shared references."""
        for path in self._dataset_file_paths():
            if path not in _IN_MEMORY_DATASET_CACHE:
                _IN_MEMORY_DATASET_CACHE[path] = xr.load_dataset(path, decode_times=False)
            self._in_memory_datasets[path] = _IN_MEMORY_DATASET_CACHE[path]


    def get_indices_from_patch_idx(self, patch_idx: int) -> np.ndarray:
        """
        Resolve a patch index to the underlying pixel indices.

        :param patch_idx: Patch index within the sampling grid.
        :return: NumPy array of indices for the patch (shape ``(n,)`` or ``(n, 1)``).
        """
        raise NotImplementedError

    def _get_file_path(self, role: str, zoom: int, file_index: int) -> str:
        """Resolve a configured source or target path for one sample."""
        file_zoom = max(self.zooms) if self.single_source else zoom
        return str(self.data_dict[role][file_zoom]["files"][file_index])

    def _translate_time_indices(
        self,
        file_path: str,
        time_indices: Sequence[int],
    ) -> np.ndarray:
        """Translate file-relative indices into the active dataset's positions."""
        del file_path
        return np.asarray(time_indices, dtype=np.int64)

    def _infer_mapping_zoom(self, ds: xr.Dataset, requested_zoom: int) -> int:
        """Infer the mapping zoom from an already opened dataset."""
        if "cell" in ds.sizes:
            mapping_zoom = get_zoom_from_npix(ds.sizes["cell"])
        elif "ncells" in ds.sizes:
            mapping_zoom = get_zoom_from_npix(ds.sizes["ncells"])
        else:
            mapping_zoom = requested_zoom if requested_zoom in self.mapping else max(self.mapping.keys())

        if mapping_zoom is None:
            mapping_zoom = requested_zoom if requested_zoom in self.mapping else max(self.mapping.keys())
        return int(mapping_zoom)

    def get_files(
        self,
        file_path_source: str,
        file_path_target: Optional[str] = None,
        drop_source: bool = False,
    ) -> Tuple[xr.Dataset, Optional[xr.Dataset]]:
        """
        Load source and target datasets from disk.

        :param file_path_source: Path to the source dataset file.
        :param file_path_target: Optional path to the target dataset file.
        :param drop_source: Whether to skip loading target when sharing the source.
        :return: Tuple of (source dataset, target dataset or None).
        """
        if self.load_into_memory:
            try:
                ds_source = self._in_memory_datasets[str(file_path_source)]
            except KeyError as exc:
                raise KeyError(
                    f"Dataset file was not preloaded: {file_path_source}"
                ) from exc
        elif self.lazy_load:
            ds_source = xr.open_dataset(file_path_source, decode_times=False)
        else:
            ds_source = xr.load_dataset(file_path_source, decode_times=False)

        if file_path_target is None:
            ds_target = None

        elif file_path_target == file_path_source and not drop_source:
            ds_target = None
            
        else:
            if self.load_into_memory:
                try:
                    ds_target = self._in_memory_datasets[str(file_path_target)]
                except KeyError as exc:
                    raise KeyError(
                        f"Dataset file was not preloaded: {file_path_target}"
                    ) from exc
            elif self.lazy_load:
                ds_target = xr.open_dataset(file_path_target, decode_times=False)
            else:
                ds_target = xr.load_dataset(file_path_target, decode_times=False)

        return ds_source, ds_target

    #def map_data(self):

    def select_ranges(
        self,
        ds: xr.Dataset,
        time_indices: Sequence[int],
        patch_idx: int,
        mapping: Mapping[Any, Any],
        mapping_zoom: int,
        zoom: int,
    ) -> xr.Dataset:
        """
        Slice a dataset to the time window and spatial patch for a zoom.

        :param ds: Input xarray dataset to slice.
        :param time_indices: Center time indices for the sample window.
        :param patch_idx: Patch index within the zoom grid.
        :param mapping: Grid mapping dictionary keyed by grid type.
        :param mapping_zoom: Zoom level associated with the mapping.
        :param zoom: Zoom level of the requested data.
        :return: Sliced dataset for the requested time window and patch.
        """
        # Fetch raw patch indices
        isel_dict = {"time": time_indices}
        patch_dim = [d for d in ds.dims if "cell" in d or "ncells" in d]
        patch_dim = patch_dim[0] if patch_dim else None

        for grid_type, variables_grid_type in self.grid_types_vars.items():
            mapping = mapping[grid_type]
            patch_indices = self.get_indices_from_patch_idx(zoom, patch_idx)

            # Resolve indices either on the target grid (post-map) or the source grid (pre-map).
            post_map = mapping_zoom > zoom or (patch_dim is None and mapping_zoom >= zoom)
            if post_map:
                indices = mapping['indices'][..., [0]].reshape(-1, 4 ** (mapping_zoom - zoom))
                if patch_dim:
                    isel_dict[patch_dim] = indices.view(-1)

            else:
                indices = mapping['indices'][..., [0]]

                if patch_dim:
                    isel_dict[patch_dim] = indices[patch_indices].view(-1)

        ds_zoom = ds.isel(isel_dict)
    
        return ds_zoom
    
    def get_data(
        self,
        ds: xr.Dataset,
        patch_idx: int,
        variables_sample: Sequence[str],
        mapping: Mapping[str, Any],
        mapping_zoom: int,
        zoom: int,
        drop_mask: Optional[torch.Tensor] = None,
        channel_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Read fields as (variable channel, time, cell, feature) in variable-major order."""
        patch_dim = next((dim for dim in ds.dims if "cell" in dim), None)
        post_map = mapping_zoom > zoom or patch_dim is None
        patch_indices = self.get_indices_from_patch_idx(zoom, patch_idx)
        fields, weights = [], []
        for variable in variables_sample:
            grid_mapping = mapping[self.vars_grid_types[variable]]
            field = ds[variable]
            is_profile = "level" in field.dims
            leading_dims = ("time", "level") if is_profile else ("time",)
            arr = field.transpose(*leading_dims, ...).to_numpy()
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32, copy=False)
            values = torch.from_numpy(arr).unsqueeze(-1)
            if self.normalize_data:
                values = self.var_normalizers[zoom][variable].normalize(values)
            values = values.transpose(0, 1) if is_profile else values.unsqueeze(0)
            values = values.reshape(*values.shape[:2], -1, 1)
            if patch_dim is None:
                values = values[:, :, grid_mapping["indices"][..., 0].reshape(-1)]
            coverage = get_mapping_weights(grid_mapping)[..., 0]
            if not post_map:
                coverage = coverage[patch_indices]
            weights.append(coverage.reshape(1, 1, -1, 1).expand_as(values))
            fields.append(values)

        data = torch.cat(fields)
        coverage = torch.cat(weights)
        if channel_indices is not None:
            data = data.index_select(0, channel_indices)
            coverage = coverage.index_select(0, channel_indices)
        valid = torch.isfinite(data)
        data = data.masked_fill(~valid, 0)
        if drop_mask is not None:
            spatial_mask = drop_mask if post_map else drop_mask[..., patch_indices]
            valid = valid & ~spatial_mask.unsqueeze(-1)
        weights_for_zoom = coverage * valid
        data, mask = to_zoom(
            data, mapping_zoom, zoom, mask=weights_for_zoom,
            binarize_mask=self.output_binary_mask,
        )
        if post_map:
            data = data[:, :, patch_indices]
            mask = mask[:, :, patch_indices]
        if mask.dtype == torch.bool:
            mask = ~mask
        return data, mask


    def _decode_time_values(self, ds: xr.Dataset) -> np.ndarray:
        """
        Decode a dataset time coordinate into absolute datetimes.

        :param ds: Input dataset with a ``time`` coordinate.
        :return: NumPy array of decoded datetime-like values.
        """
        time_values = np.asarray(ds["time"].values)
        if np.issubdtype(time_values.dtype, np.datetime64):
            return time_values

        time_coord = ds["time"]
        units = time_coord.attrs.get("units") or time_coord.encoding.get("units")
        calendar = time_coord.attrs.get("calendar") or time_coord.encoding.get("calendar")
        if units is not None:
            return decode_cf_datetime(time_values, units=units, calendar=calendar)

        if np.issubdtype(time_values.dtype, np.number):
            return pd.to_datetime(time_values, unit="s", utc=True).tz_localize(None).to_numpy()

        raise ValueError("Could not decode dataset time coordinate; missing CF units and non-datetime dtype.")

    def _get_time_progress(self, ds: xr.Dataset) -> torch.Tensor:
        """
        Build raw cyclical time phases for a zoom sample.

        The output stores only raw fractions, not precomputed sinusoidal features.

        :param ds: Zoom-sliced dataset for the current sample.
        :return: Tensor of shape ``(t, 2)`` containing
            ``[day_fraction, year_fraction]``.
        """
        decoded_times = self._decode_time_values(ds)
        timestamps = pd.DatetimeIndex(decoded_times.reshape(-1))
        timestamps_date = pd.DatetimeIndex(timestamps.date)

        utc_day_fraction = np.asarray(
            (timestamps - timestamps_date) / pd.Timedelta(days=1),
            dtype=np.float32,
        )
        year_length = (365 + np.asarray(timestamps.is_leap_year, dtype=np.int64)).astype(np.float32)
        year_fraction = (
            np.asarray(timestamps.dayofyear, dtype=np.int64).astype(np.float32) - 1.0 + utc_day_fraction
        ) / year_length

        day_fraction = torch.from_numpy(utc_day_fraction)
        year_fraction = torch.from_numpy(year_fraction)

        return torch.stack((day_fraction, year_fraction), dim=-1).to(torch.float32)

    def _resolve_depth_values(self, level_values: Any) -> torch.Tensor:
        depth_values = torch.tensor(np.array(level_values, copy=True), dtype=torch.float32)
        if self.overwrite_depths is None:
            return depth_values

        overwrite_depths = self.overwrite_depths.to(dtype=depth_values.dtype)
        if overwrite_depths.numel() != depth_values.numel():
            raise ValueError(
                f"`overwrite_depths` has length {overwrite_depths.numel()}, but dataset level "
                f"coordinate has length {depth_values.numel()}."
            )
        return overwrite_depths

    def get_forcing_data(
        self,
        ds: xr.Dataset,
        time_indices: Sequence[int],
        variables: Sequence[str],
        zoom: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Load time-dependent one-dimensional forcing profiles.

        :param ds: Input dataset containing the forcing variables.
        :param time_indices: Exact time indices used by the corresponding field sample.
        :param variables: Forcing variable names to load.
        :param zoom: Zoom whose optional normalization statistics should be used.
        :return: Mapping of forcing name to tensors shaped ``(t, n)``.
        """
        forcing_data: Dict[str, torch.Tensor] = {}
        for variable in variables:
            if variable not in ds:
                raise KeyError(f"Forcing variable '{variable}' is missing from the source dataset.")

            dims = ds[variable].dims
            if 'time' not in dims:
                raise ValueError(
                    f"Forcing variable '{variable}' must contain a time dimension, got {dims}."
                )

            profile_dims = [dim for dim in dims if dim != 'time']
            if len(profile_dims) != 1:
                raise ValueError(
                    f"Forcing variable '{variable}' must have exactly one non-time dimension, "
                    f"got {dims}."
                )

            values = (
                ds[variable]
                .isel(time=time_indices)
                .transpose('time', profile_dims[0])
                .to_numpy()
            )
            if values.dtype == np.float64:
                values = values.astype(np.float32, copy=False)

            forcing = torch.from_numpy(values)
            if self.normalize_data and variable in self.forcing_normalizers[zoom]:
                forcing = self.forcing_normalizers[zoom][variable].normalize(forcing)
            forcing = torch.nan_to_num(forcing)
            forcing_data[variable] = forcing

        return forcing_data

   #def get_masks_zooms(self, grid_type):

    def get_mask(self, n_variables: int, nt: int, n: int, p_dropout: float) -> torch.Tensor:
        """Draw one spatial and temporal dropout mask shared across channels."""
        if self.random_p:
            p_dropout = skewed_random_p(1, exponent=self.skewness_exp, max_p=p_dropout)
        return (torch.rand(nt, n) < p_dropout).expand(n_variables, -1, -1)

    def _finalize_fields(
        self,
        data_source: Mapping[int, torch.Tensor],
        data_target: Mapping[int, torch.Tensor],
        mask_mapping_zooms: Mapping[int, torch.Tensor],
        patch_index_zooms: Mapping[int, torch.Tensor],
        hr_dopout: bool,
    ) -> Tuple[Any, Any, Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[int, torch.Tensor]]:
        """
        Finalize field data by applying masks, reshaping, and zoom transforms.

        :param data_source: Mapping from zoom to source tensor of shape ``(v, t, n, f)``.
        :param data_target: Mapping from zoom to target tensor of shape ``(v, t, n, f)``.
        :param mask_mapping_zooms: Mapping from zoom to mask tensor of shape ``(v, t, n, f)``.
        :param patch_index_zooms: Mapping from zoom to scalar patch-index tensors.
        :param hr_dopout: Whether high-resolution dropout is active.
        :return: Tuple ``(data_source, data_target, sample_configs, mask_mapping_zooms)`` where
            data tensors remain unbatched as ``(v, t, n, f)`` (or
            ``(1, t, n, f)`` when ``variables_as_features`` is enabled).
        """
        sample_configs_source = copy.deepcopy(self.sampling_zooms)
        sample_configs_target = copy.deepcopy(self.sampling_zooms_target)
        target_return_zooms = [
            zoom
            for zoom in getattr(self, "target_encode_zooms", sample_configs_target.keys())
            if zoom in sample_configs_target
        ]
        if not data_source:
            for key, value in patch_index_zooms.items():
                if key in sample_configs_source:
                    sample_configs_source[key]['patch_index'] = value
                if key in sample_configs_target:
                    sample_configs_target[key]['patch_index'] = value
            sample_configs_target = {
                zoom: sample_configs_target[zoom] for zoom in target_return_zooms
            }
            return {}, {}, sample_configs_source, sample_configs_target, {}
        if data_target is None:
            # Defer target construction until here to avoid masking it with source dropouts.
            data_target = {zoom: data_source[zoom].clone() for zoom in data_source.keys()}
        else:
            for zoom in list(data_source.keys()):
                if zoom not in data_target or data_target[zoom] is None:
                    data_target[zoom] = data_source[zoom].clone()

        if self.apply_diff:
            data_source = encode_zooms(data_source, sample_configs_source, patch_index_zooms)

            target_encode_zooms = set(target_return_zooms)
            if target_encode_zooms == set(sample_configs_target.keys()):
                data_target = encode_zooms(data_target, sample_configs_target, patch_index_zooms)
            else:
                data_target_encode = {
                    zoom: data_target[zoom]
                    for zoom in sorted(data_target.keys())
                    if zoom in target_encode_zooms
                }
                sample_configs_target_encode = {
                    zoom: sample_configs_target[zoom]
                    for zoom in sorted(sample_configs_target.keys())
                    if zoom in target_encode_zooms
                }
                encode_zooms(data_target_encode, sample_configs_target_encode, patch_index_zooms)

        available_zooms = sorted(data_source.keys())

        if not hr_dopout and self.p_dropout_all > 0:
            drop = False
            for zoom in available_zooms:

                if self.p_dropout_all_zooms[zoom] > 0 and not drop:
                    drop = torch.rand(1) < self.p_dropout_all_zooms[zoom]

                if drop:
                    mask_mapping_zooms[zoom] = torch.ones_like(data_source[zoom], dtype=bool)

        # Apply computed masks to zero-out dropped entries.
        for zoom in data_source.keys():
            # mask data
            if mask_mapping_zooms[zoom] is not None:
                if mask_mapping_zooms[zoom].dtype == torch.float:
                    mask_zoom = mask_mapping_zooms[zoom] == 0
                else:
                    mask_zoom = mask_mapping_zooms[zoom]
            
                if mask_zoom.any():
                    data_source[zoom][mask_zoom.expand_as(data_source[zoom])] = 0

            if self.variables_as_features:
                data_source[zoom] = rearrange(data_source[zoom], 'v t n f -> 1 t n (v f)')
                data_target[zoom] = rearrange(data_target[zoom], 'v t n f -> 1 t n (v f)')

                if mask_mapping_zooms[zoom] is None:
                    mask_mapping_zooms[zoom] = torch.zeros_like(data_source[zoom],dtype=bool)
                else:
                    mask_mapping_zooms[zoom] = rearrange(mask_mapping_zooms[zoom], 'v t n f -> 1 t n (v f)')
            else:
                if mask_mapping_zooms[zoom] is None:
                    mask_mapping_zooms[zoom] = torch.zeros_like(data_source[zoom],dtype=bool)

        for key, value in patch_index_zooms.items():
            if key in sample_configs_source:
                sample_configs_source[key]['patch_index'] = value
            if key in sample_configs_target:
                sample_configs_target[key]['patch_index'] = value

        data_target = {
            zoom: data_target[zoom]
            for zoom in target_return_zooms
            if zoom in data_target
        }
        sample_configs_target = {
            zoom: sample_configs_target[zoom]
            for zoom in target_return_zooms
        }
        
        
        # Optionally mask the last timesteps and repeat or zero them out.
        if any(self.sampling_zooms[zoom].get('mask_n_last_ts', 0) > 0 for zoom in available_zooms):
            for zoom in available_zooms:
                sampling_zoom = self.sampling_zooms[zoom]
                mask_n_last_ts = sampling_zoom.get('mask_n_last_ts', 0)
                if mask_n_last_ts > 0:
                    time_len = data_source[zoom].shape[1]
                    n_mask = min(mask_n_last_ts, time_len)
                    if n_mask == 0:
                        continue
                    
                    if mask_mapping_zooms[zoom].numel()==1:
                        mask_mapping_zooms[zoom] = torch.zeros_like(data_source[zoom],dtype=bool)

                    mask_mapping_zooms[zoom][:, -n_mask:] = True
                   
                    if self.mask_ts_mode == 'repeat' and time_len > n_mask:
                        repeat_source = data_source[zoom][:, -(n_mask + 1)].unsqueeze(1)
                        data_source[zoom][:, -n_mask:] = repeat_source.expand_as(data_source[zoom][:, -n_mask:])
                    else:
                        data_source[zoom][:, -n_mask:] = 0.

        if self.output_max_zoom_only:
            max_zoom = max(data_source.keys())
            max_target_zoom = max(data_target.keys()) if data_target else max_zoom
            data_source = decode_zooms(data_source, sample_configs_source, max_zoom)
            data_target = decode_zooms(data_target, sample_configs_target, max_target_zoom)
            mask_mapping_zooms = {max_zoom: mask_mapping_zooms[max_zoom]}

        return data_source, data_target, sample_configs_source, sample_configs_target, mask_mapping_zooms


    def __getitem__(
        self,
        index: int,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any], Dict[int, torch.Tensor]]:
        """Load a sample with one field, target, and mask per zoom."""
        n_channels = len(self.channel_variables)
        channel_ids = torch.arange(n_channels)
        if 0 < self.n_sample_variables < n_channels:
            channel_ids = torch.randperm(n_channels)[: self.n_sample_variables].sort().values
        selected_names = [self.channel_variables[idx] for idx in channel_ids.tolist()]
        selected_variables = list(dict.fromkeys(selected_names))
        selected_variable_set = set(selected_variables)
        loaded_ids = [
            idx for idx, variable in enumerate(self.channel_variables) if variable in selected_variable_set
        ]
        positions = {channel: idx for idx, channel in enumerate(loaded_ids)}
        channel_indices = torch.tensor([positions[idx] for idx in channel_ids.tolist()])
        hr_dopout = self.p_dropout > 0 and torch.rand(1) > self.p_dropout_all
        time_step_masks = self._generate_time_step_masks()
        variable_masks = self._generate_variable_masks(len(channel_ids))
        drop_mask_input = None
        if self.single_source and hr_dopout:
            nt = 1 + self.max_time_step_future + self.max_time_step_past
            drop_mask_input = self.get_mask(
                len(channel_ids), nt, self.indices[max(self.zooms)].size, self.p_dropout
            )

        source_fields, target_fields, masks = {}, {}, {}
        time_values, time_progress = {}, {}
        static_fields, forcing_fields = {}, {}
        patch_index_zooms = {}

        loaded = False
        ds_source = None
        ds_target = None
        for zoom in self.zooms:
            row = self.index_map[zoom][index]
            file_index = int(row[0])
            patch_index = int(row[1])
            time_indices = row[2:].tolist()
            source_file = self._get_file_path("source", zoom, file_index)
            target_file = self._get_file_path("target", zoom, file_index)

            if not loaded:
                ds_source, ds_target = self.get_files(source_file, file_path_target=target_file, drop_source=self.p_dropout>0)
                loaded = True if self.load_once else False
            mapping_zoom = self._infer_mapping_zoom(ds_source, zoom)

            # Align the global dropout mask to this zoom's time window.
            if drop_mask_input is not None:
                ts_start = self.max_time_step_past - self.sampling_zooms[zoom]['n_past_ts']
                ts_end = self.max_time_step_future - self.sampling_zooms[zoom]['n_future_ts']
                drop_mask_zoom = drop_mask_input[:, ts_start:(drop_mask_input.shape[1] - ts_end)]
            else:
                drop_mask_zoom = None

            start_times_source = np.array(time_indices) - self.sampling_zooms[zoom]['n_past_ts'] 
            end_times_source = np.array(time_indices) + self.sampling_zooms[zoom]['n_future_ts']

            time_indices_source_original = np.stack(
                [np.arange(s, e + 1) for s, e in zip(start_times_source, end_times_source)],
                axis=0
            ).reshape(-1)
            time_indices_source = self._translate_time_indices(
                source_file,
                time_indices_source_original,
            )

            ds_source_zoom = self.select_ranges(ds_source,
                    time_indices_source,
                    patch_index,
                    self.mapping[mapping_zoom],
                    mapping_zoom,
                    zoom)

            start_times_emb = np.array(time_indices) - self.sample_configs_emb[zoom]['n_past_ts']
            end_times_emb = np.array(time_indices) + self.sample_configs_emb[zoom]['n_future_ts']
            time_indices_emb_original = np.stack(
                [np.arange(s, e + 1) for s, e in zip(start_times_emb, end_times_emb)],
                axis=0
            ).reshape(-1)
            time_indices_emb = self._translate_time_indices(
                source_file,
                time_indices_emb_original,
            )

            if (
                self.sample_configs_emb[zoom]['n_past_ts'] == self.sampling_zooms[zoom]['n_past_ts']
                and self.sample_configs_emb[zoom]['n_future_ts'] == self.sampling_zooms[zoom]['n_future_ts']
            ):
                ds_emb_zoom = ds_source_zoom
            else:
                ds_emb_zoom = self.select_ranges(
                    ds_source,
                    time_indices_emb,
                    patch_index,
                    self.mapping[mapping_zoom],
                    mapping_zoom,
                    zoom,
                )

            time_values[zoom] = torch.as_tensor(
                np.array(ds_emb_zoom.time.values, copy=True),
                dtype=torch.float32,
            ).reshape(-1)
            time_progress[zoom] = self._get_time_progress(ds_emb_zoom)
            
            target_window_differs = (
                self.target_time_shift != 0
                or
                self.sampling_zooms_target[zoom]['n_past_ts'] != self.sampling_zooms[zoom]['n_past_ts']
                or self.sampling_zooms_target[zoom]['n_future_ts'] != self.sampling_zooms[zoom]['n_future_ts']
            )
            if ds_target is not None or target_window_differs:
                ds_target = ds_source if ds_target is None else ds_target
                target_time_indices = np.array(time_indices) + self.target_time_shift
                start_times_target = target_time_indices - self.sampling_zooms_target[zoom]['n_past_ts']
                end_times_target = target_time_indices + self.sampling_zooms_target[zoom]['n_future_ts']
                time_indices_target_original = np.stack(
                    [np.arange(s, e + 1) for s, e in zip(start_times_target, end_times_target)],
                    axis=0
                ).reshape(-1)
                time_indices_target = self._translate_time_indices(
                    target_file,
                    time_indices_target_original,
                )
                ds_target_zoom = self.select_ranges(
                    ds_target,
                    time_indices_target,
                    patch_index,
                    self.mapping[mapping_zoom],
                    mapping_zoom,
                    zoom,
                )
            else:
                ds_target_zoom = None

            source, mask = self.get_data(
                ds_source_zoom, patch_index, selected_variables, self.mapping[mapping_zoom],
                mapping_zoom, zoom, drop_mask_zoom, channel_indices,
            )
            mask = self._merge_time_step_mask(mask, time_step_masks[zoom], source)
            masks[zoom] = self._merge_variable_mask(mask, variable_masks[zoom], source)
            source_fields[zoom] = source
            if ds_target_zoom is None:
                target_fields[zoom] = source.clone() if drop_mask_zoom is None else self.get_data(
                    ds_source_zoom, patch_index, selected_variables, self.mapping[mapping_zoom],
                    mapping_zoom, zoom, channel_indices=channel_indices,
                )[0]
            else:
                target_fields[zoom] = self.get_data(
                    ds_target_zoom, patch_index, selected_variables, self.mapping[mapping_zoom],
                    mapping_zoom, zoom, channel_indices=channel_indices,
                )[0]

            if self.static_variables:
                static, _ = self.get_data(
                    ds_emb_zoom, patch_index, self.static_variables, self.mapping[mapping_zoom],
                    mapping_zoom, zoom,
                )
                static_fields[zoom] = rearrange(static, "v t n f -> t n (v f)")
            if self.forcing_variables:
                forcing_fields[zoom] = self.get_forcing_data(
                    ds_source, time_indices_emb, self.forcing_variables, zoom,
                )
            patch_index_zooms[zoom] = torch.tensor(patch_index)

        if not self.load_into_memory:
            ds_source.close()
            if ds_target is not None and ds_target is not ds_source:
                ds_target.close()

        source_fields, target_fields, self.sample_configs_source, self.sample_configs_target, masks = (
            self._finalize_fields(source_fields, target_fields, masks, patch_index_zooms, hr_dopout)
        )
        variable_ids = torch.zeros(1, dtype=torch.long) if self.variables_as_features else channel_ids
        emb = {
            "variables_sampled": variable_ids,
            "VariableEmbedder": variable_ids,
            "MGEmbedder": variable_ids,
            "variable_names_sampled": selected_names,
            "pressure_levels": self.channel_levels[channel_ids],
            "level_indices": self.channel_level_indices[channel_ids],
            "PressureLevelEmbedder": self.channel_levels[channel_ids],
            "TimeEmbedder": time_values,
            "TimeProgressEmbedder": time_progress,
            "TimeIndexEmbedder": time_progress,
        }
        if static_fields:
            emb["StaticVariableEmbedder"] = static_fields
        if forcing_fields:
            emb["ForcingEmbedder"] = forcing_fields

        self.sample_configs_emb = _build_sample_configs_emb(self.sampling_zooms, self.sampling_times_emb)
        for zoom, patch_index in patch_index_zooms.items():
            self.sample_configs_emb[zoom]["patch_index"] = patch_index
        return source_fields, target_fields, masks, emb, patch_index_zooms


    def __len__(self) -> int:
        """
        Return the length of the dataset.

        :return: Number of available samples.
        """
        return self.len_dataset
