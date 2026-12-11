"""Schedule forecasts on a shared timeline of normalized HEALPix fields."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain, islice
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from lightning.pytorch import LightningModule
from omegaconf import DictConfig, OmegaConf

from .data.datasets_base import BaseDataset, _build_sample_configs_emb, _normalize_variables_config
from .models.mg_diffusion.pl_mg_diffusion_model import LightningMGDiffusionModel
from .models.mg_flowmatching.pl_mg_flowmatching_model import LightningMGFlowMatchingModel
from .models.mg_flowmatching.pl_mg_residual_flowmatching_model import (
    LightningMGResidualFlowMatchingModel,
)
from .models.mg_transformer.pl_mg_autoregressive_model import (
    ROLLOUT_TIME_ALIGNED_EMBED_KEYS,
    align_embedding_groups_to_rollout_step,
    get_rollout_embedding_time_slice,
)
from .models.mg_transformer.pl_mg_diffusion_model import Lightning_MG_diffusion_transformer
from .models.mg_transformer.pl_mg_model import LightningMGModel
from .modules.grids.grid_utils import decode_zooms
from .rollout import PRECIPITATION_VARIABLE, _grouped_variables
from .utils.helpers import load_from_state_dict, merge_sampling_dicts
from .utils.two_channel_prediction import split_mean_and_log_variance


PROBABILISTIC_MODELS = (
    LightningMGFlowMatchingModel,
    LightningMGDiffusionModel,
    Lightning_MG_diffusion_transformer,
)


def _window(config, shift=0):
    return range(shift - config["n_past_ts"], shift + config["n_future_ts"] + 1)


def _integer(value, label, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        required = "an integer" if minimum is None else f"an integer >= {minimum}"
        raise ValueError(f"{label} must be {required}.")
    return value


def _zoom_map(config):
    return {int(zoom): value for zoom, value in config.items()}


def _model_path(value, directory):
    path = Path(value).expanduser()
    return directory / path if not path.is_absolute() else path


@dataclass
class Stage:
    name: str
    config: DictConfig
    checkpoint: Path
    sampling: dict
    model_sampling: dict
    embedding_sampling: dict
    target_times: dict
    masked_times: dict
    output_times: dict
    mask_mode: str
    inference_steps: int | None
    mean_log_variance: bool


@dataclass
class Invocation:
    stage: Stage
    center: int
    # (zoom, absolute lead) -> source name. Masked slots are omitted.
    inputs: dict[tuple[int, int], str]


@dataclass
class RolloutPlan:
    stages: list[Stage]
    invocations: list[Invocation]
    source_sampling: dict
    embedding_window: dict
    output_components: dict[int, str]
    lead_times: list[int]
    n_members: int
    apply_diff: bool
    clamp_precipitation_after_call: bool = False


def _read_stage(name: str, options: DictConfig, directory: Path) -> Stage:
    config_path = _model_path(options["composed_config"], directory)
    config = OmegaConf.load(config_path)
    if "model_overrides" in options:
        config.model = OmegaConf.merge(config.model, options.model_overrides)
    if config.model.get("deterministic_checkpoint_path"):
        config.model.deterministic_checkpoint_path = str(
            _model_path(config.model.deterministic_checkpoint_path, config_path.parent)
        )
    loader = OmegaConf.to_container(config.dataloader.dataset, resolve=True)
    sampling = _zoom_map(loader["sampling_zooms"])
    model_sampling = _zoom_map(loader.get("sampling_zooms_collate") or sampling)
    targets = _zoom_map(loader.get("sampling_zooms_target") or sampling)
    if loader.get("output_max_zoom_only") or loader.get("variables_as_features"):
        raise ValueError(f"{name} requires grouped fields at the configured zooms.")
    if set(model_sampling) != set(sampling) or any(
        _window(model_sampling[zoom]) != _window(window)
        or model_sampling[zoom]["zoom_patch_sample"] != window["zoom_patch_sample"]
        for zoom, window in sampling.items()
    ):
        raise ValueError(f"{name} has incompatible source and collate sampling windows.")
    if set(targets) - set(sampling):
        raise ValueError(f"{name} target zooms must also have source sampling windows.")
    if any(target["zoom_patch_sample"] != sampling[zoom]["zoom_patch_sample"] for zoom, target in targets.items()):
        raise ValueError(f"{name} must use the same patch grid for source and target at each zoom.")

    target_times = {
        zoom: _window(window, loader.get("target_time_shift", 0))
        for zoom, window in targets.items()
    }
    masked_times = {}
    for zoom, sampling_config in sampling.items():
        window = _window(sampling_config)
        count = sampling_config.get("mask_n_last_ts", 0)
        masked_times[zoom] = set(range(max(window.start, window.stop - count), window.stop))
    if "output_times" in options:
        output_times = {
            zoom: tuple(_integer(offset, f"{name}.output_times[{zoom}]") for offset in offsets)
            for zoom, offsets in _zoom_map(options.output_times).items()
        }
    else:
        output_times = {}
        for zoom, times in target_times.items():
            input_times = _window(sampling[zoom])
            output_times[zoom] = tuple(
                offset for offset in times
                if not masked_times[zoom] or offset not in input_times or offset in masked_times[zoom]
            )
        output_times = {zoom: offsets for zoom, offsets in output_times.items() if offsets}

    if not output_times:
        raise ValueError(f"{name} does not have any forecast output times.")
    for zoom, offsets in output_times.items():
        if zoom not in sampling or not offsets or len(set(offsets)) != len(offsets):
            raise ValueError(f"{name}.output_times[{zoom}] must select unique offsets at a configured zoom.")
        valid = set(_window(sampling[zoom])) | set(target_times.get(zoom, ()))
        if set(offsets) - valid:
            raise ValueError(f"{name}.output_times[{zoom}] includes offsets outside the trained windows.")

    mode = loader.get("mask_ts_mode", "repeat")
    steps = options.get("inference_steps")
    if steps is not None:
        _integer(steps, f"{name}.inference_steps", minimum=1)
    return Stage(
        name=name,
        config=config,
        checkpoint=_model_path(options["checkpoint"], directory),
        sampling=sampling,
        model_sampling=model_sampling,
        embedding_sampling=_build_sample_configs_emb(sampling, loader.get("sampling_times_emb")),
        target_times=target_times,
        masked_times=masked_times,
        output_times=output_times,
        mask_mode=mode,
        inference_steps=steps,
        mean_log_variance=options.get("mean_log_variance", False),
    )


def _plan_invocations(stage, options, available):
    first_offset = min(min(offsets) for offsets in stage.output_times.values())
    start = _integer(options.get("start", 1 - first_offset), f"{stage.name}.start")
    stride = _integer(options.get("stride", 1), f"{stage.name}.stride", minimum=1)
    repeat = _integer(options.get("repeat", 1), f"{stage.name}.repeat", minimum=1)
    routes = OmegaConf.to_container(options.get("inputs", OmegaConf.create({})), resolve=True)
    routes = _zoom_map(routes)
    if set(routes) - set(stage.sampling):
        raise ValueError(f"{stage.name}.inputs contains a zoom absent from its source sampling.")
    choices = {}
    for zoom, window in stage.sampling.items():
        routing = routes.get(zoom, {})
        default = routing.get("default", ["self", "source"])
        overrides = {int(offset): names for offset, names in routing.get("times", {}).items()}
        input_times = set(_window(window)) - stage.masked_times[zoom]
        if set(overrides) - input_times:
            raise ValueError(f"{stage.name}.inputs[{zoom}] routes an absent or masked input offset.")
        for offset in sorted(input_times):
            names = overrides.get(offset, default)
            names = [names] if isinstance(names, str) else names
            names = [stage.name if name == "self" else name for name in names]
            if not names or set(names) - (available.keys() | {"source"}):
                raise ValueError(f"{stage.name}.inputs[{zoom}] refers to an unknown stage.")
            choices[zoom, offset] = names, offset in overrides

    for center in range(start, start + stride * repeat, stride):
        inputs = {}
        for (zoom, offset), (names, explicit) in choices.items():
            lead = center + offset
            for name in names:
                # Observations stop at the forecast origin unless explicitly routed.
                if name == "source":
                    if lead > 0 and not explicit:
                        continue
                elif (zoom, lead) not in available[name]:
                    continue
                inputs[zoom, lead] = name
                break
            else:
                raise ValueError(
                    f"{stage.name} at center {center} has no routed input for zoom {zoom}, "
                    f"offset {offset} (lead {lead}). Tried {names}."
                )

        available[stage.name].update(
            (zoom, center + offset)
            for zoom, offsets in stage.output_times.items()
            for offset in offsets
        )
        yield Invocation(stage, center, inputs)


def _interleave_invocations(stage_invocations, calls_per_round):
    while True:
        advanced = False
        for invocations, count in zip(stage_invocations, calls_per_round, strict=True):
            for invocation in islice(invocations, count):
                advanced = True
                yield invocation
        if not advanced:
            return


def build_rollout_plan(config: DictConfig, directory: Path) -> RolloutPlan:
    stages = []
    patch_zooms = {}
    apply_diff = None
    for name, options in config.stages.items():
        if name in {"self", "source"}:
            raise ValueError(f"{name} is reserved for input routing.")
        stage = _read_stage(name, options, directory)
        stage_apply_diff = stage.config.dataloader.dataset.get("apply_diff", True)
        if apply_diff is not None and stage_apply_diff != apply_diff:
            raise ValueError("Rollout stages must use the same apply_diff setting.")
        apply_diff = stage_apply_diff
        stages.append(stage)
        for zoom, window in stage.sampling.items():
            patch_zoom = window["zoom_patch_sample"]
            if patch_zooms.setdefault(zoom, patch_zoom) != patch_zoom:
                raise ValueError(f"Rollout stages disagree on the patch grid at zoom {zoom}.")
    if not stages:
        raise ValueError("Configure at least one rollout stage.")

    interleave = config.get("interleave", False)
    if type(interleave) is not bool:
        raise ValueError("interleave must be true or false.")
    clamp_precipitation = config.get("clamp_precipitation_after_call", False)
    if type(clamp_precipitation) is not bool:
        raise ValueError("clamp_precipitation_after_call must be true or false.")
    available = {stage.name: set() for stage in stages}
    stage_invocations = [
        _plan_invocations(stage, config.stages[stage.name], available) for stage in stages
    ]
    if interleave:
        calls_per_round = [
            _integer(config.stages[stage.name].get("calls_per_round", 1), f"{stage.name}.calls_per_round", minimum=1)
            for stage in stages
        ]
        invocations = list(_interleave_invocations(stage_invocations, calls_per_round))
    else:
        invocations = list(chain.from_iterable(stage_invocations))

    embedding_start = embedding_end = 0
    source_times = {zoom: [0, 0] for zoom in patch_zooms}
    for invocation in invocations:
        for window in invocation.stage.embedding_sampling.values():
            offsets = _window(window, invocation.center)
            embedding_start = min(embedding_start, offsets.start)
            embedding_end = max(embedding_end, offsets.stop - 1)
        for (zoom, lead), name in invocation.inputs.items():
            if name == "source":
                bounds = source_times[zoom]
                bounds[:] = min(bounds[0], lead), max(bounds[1], lead)
    if apply_diff:
        # Encoding a fine field needs the corresponding coarse time and patch.
        fine_to_coarse = sorted(patch_zooms, reverse=True)
        for fine, coarse in zip(fine_to_coarse, fine_to_coarse[1:]):
            low, high = source_times[fine]
            bounds = source_times[coarse]
            bounds[:] = min(bounds[0], low), max(bounds[1], high)
    source_sampling = {
        zoom: {"n_past_ts": -low, "n_future_ts": high, "zoom_patch_sample": patch_zooms[zoom]}
        for zoom, (low, high) in source_times.items()
    }

    components = _zoom_map(config.output.components)
    if not components:
        raise ValueError("output.components must select at least one forecast zoom.")
    if not apply_diff and len(components) > 1:
        raise ValueError("Select one output zoom when the stages use full fields (apply_diff=false).")
    component_times = []
    for zoom, name in components.items():
        leads = {lead for predicted_zoom, lead in available.get(name, ()) if predicted_zoom == zoom}
        if not leads:
            raise ValueError(f"output.components selects zoom {zoom}, which stage {name!r} did not forecast.")
        component_times.append(leads)
    common_times = set.intersection(*component_times)
    lead_times = list(config.output.get("lead_times", sorted(common_times)))
    if (
        not lead_times or any(type(lead) is not int for lead in lead_times)
        or lead_times != sorted(set(lead_times)) or set(lead_times) - common_times
    ):
        raise ValueError("output.lead_times must be ascending, unique leads available for every output component.")

    return RolloutPlan(
        stages, invocations, source_sampling,
        {"n_past_ts": -embedding_start, "n_future_ts": embedding_end},
        components, lead_times, _integer(config.get("n_members", 1), "n_members", minimum=1),
        apply_diff, clamp_precipitation,
    )


def _load_model(stage: Stage) -> LightningMGModel:
    model = instantiate(stage.config.model)
    if not isinstance(model, LightningMGModel):
        raise TypeError(f"{stage.name} must use a LightningMGModel forecast wrapper.")
    model, matched = load_from_state_dict(model, str(stage.checkpoint), device="cpu")
    if not matched:
        raise ValueError(f"No model weights matched {stage.checkpoint}.")
    if isinstance(model, PROBABILISTIC_MODELS):
        model.decode_zooms = False
    if stage.inference_steps is not None:
        if not isinstance(model, LightningMGFlowMatchingModel):
            raise ValueError(
                f"{stage.name}.inference_steps sets solver steps per flow block. "
                "Use model_overrides to configure a diffusion schedule."
            )
        model.sampling_steps_per_block = stage.inference_steps
    return model


def _time_embeddings(embeddings, source_configs, stage, center):
    # The shared aligner slices ordinary time embeddings. Forcing values have
    # one extra mapping level for the variable names.
    normal_embeddings = []
    for group in embeddings:
        aligned_group = {}
        for key, value in (group or {}).items():
            if key in ROLLOUT_TIME_ALIGNED_EMBED_KEYS:
                value = {zoom: tensor for zoom, tensor in value.items() if zoom in stage.sampling}
            if key != "ForcingEmbedder":
                aligned_group[key] = value
        normal_embeddings.append(aligned_group)
    aligned = align_embedding_groups_to_rollout_step(
        normal_embeddings, source_configs, stage.embedding_sampling, center
    )
    for original, group in zip(embeddings, aligned):
        if original and "ForcingEmbedder" in original:
            aligned_forcings = {}
            for zoom, forcings in original["ForcingEmbedder"].items():
                if zoom in stage.embedding_sampling:
                    aligned_forcings[zoom] = {
                        name: tensor[:, get_rollout_embedding_time_slice(
                            zoom, source_configs, stage.embedding_sampling, center, tensor.shape[1]
                        )]
                        for name, tensor in forcings.items()
                    }
            group["ForcingEmbedder"] = aligned_forcings
    return aligned


def _build_inputs(invocation, observations, observation_masks, state, source_sampling):
    stage = invocation.stage
    groups, masks = [], []
    for group_index, observed_group in enumerate(observations):
        group, mask = {}, {}
        for zoom, config in stage.sampling.items():
            if zoom not in observed_group:
                continue
            observed = observed_group[zoom]
            placeholder = torch.zeros_like(observed[:, :, 0])
            frames, frame_masks = [], []
            for offset in _window(config):
                lead = invocation.center + offset
                if offset in stage.masked_times[zoom]:
                    frames.append(placeholder)
                    frame_masks.append(torch.ones_like(placeholder, dtype=torch.bool))
                    continue
                origin = invocation.inputs[zoom, lead]
                if origin == "source":
                    index = lead + source_sampling[zoom]["n_past_ts"]
                    frame = observed[:, :, index]
                    frame_mask = observation_masks[group_index][zoom][:, :, index].expand_as(frame)
                else:
                    frame = state[origin][zoom, lead][group_index]
                    if frame is None:
                        raise ValueError(f"{origin} is missing group {group_index}, zoom {zoom}, lead {lead}.")
                    frame_mask = torch.zeros_like(frame, dtype=torch.bool)
                frames.append(frame)
                frame_masks.append(frame_mask)
                if stage.mask_mode == "repeat":
                    placeholder = frame
            group[zoom] = torch.stack(frames, dim=2)
            mask[zoom] = torch.stack(frame_masks, dim=2)
        groups.append(group)
        masks.append(mask)
    return groups, masks


def _select_output(stage, prediction, observations, center, source_aligned):
    selected = {}
    for zoom, offsets in stage.output_times.items():
        for offset in offsets:
            selected[zoom, center + offset] = []
        input_window = _window(stage.sampling[zoom])
        target_window = stage.target_times.get(zoom, range(0))
        windows = (input_window, target_window) if source_aligned else (target_window, input_window)
        for group_index, (group, observed) in enumerate(zip(prediction, observations, strict=True)):
            if zoom not in observed:
                for offset in offsets:
                    selected[zoom, center + offset].append(None)
                continue
            if not group or zoom not in group:
                raise ValueError(f"{stage.name} did not return group {group_index} at zoom {zoom}.")
            tensor = group[zoom]
            if stage.mean_log_variance:
                mean, _ = split_mean_and_log_variance(tensor)
                tensor = mean.unsqueeze(-1)
            observed_shape = observed[zoom].shape
            if (
                tensor.ndim != 6
                or tensor.shape[:2] != observed_shape[:2]
                or tensor.shape[3:] != observed_shape[3:]
            ):
                raise ValueError(
                    f"{stage.name} group {group_index}, zoom {zoom} returned shape {tuple(tensor.shape)}, "
                    f"incompatible with source shape {tuple(observed_shape)}."
                )
            window = next(
                (window for window in windows if len(window) == tensor.shape[2] and set(offsets) <= set(window)),
                None,
            )
            if window is None:
                raise ValueError(
                    f"{stage.name} group {group_index}, zoom {zoom} returned {tensor.shape[2]} time slots. "
                    f"Cannot locate output offsets {offsets} in its source or target window."
                )
            for offset in offsets:
                selected[zoom, center + offset].append(tensor[:, :, offset - window.start].clone())
    return selected


def _clamp_preserving_mean(field, floor, children_per_cell):
    """Project each coarse cell's values above the floor while preserving its feasible sum."""
    excess = (field - floor).unflatten(-3, (-1, children_per_cell))
    total = excess.sum(dim=-3, keepdim=True).clamp_min(0)
    ranked = excess.sort(dim=-3, descending=True).values
    counts = torch.arange(1, children_per_cell + 1, device=field.device, dtype=field.dtype)
    # The largest prefix offset is the shift that gives the required sum after clamping.
    offsets = (ranked.cumsum(dim=-3) - total) / counts.view(-1, 1, 1)
    shift = offsets.amax(dim=-3, keepdim=True)
    projected = (excess - shift).clamp_min_(0).flatten(-4, -3) + floor
    needs_clamp = (excess < 0).any(dim=-3, keepdim=True).expand_as(excess).flatten(-4, -3)
    return torch.where(needs_clamp, projected, field)


class MultiModelForecast(LightningModule):
    def __init__(
        self, plan: RolloutPlan, models: dict[str, LightningMGModel], dataset: BaseDataset | None = None
    ):
        super().__init__()
        self.plan = plan
        self.models = torch.nn.ModuleDict(models)
        self.embedding_sampling = _build_sample_configs_emb(plan.source_sampling, plan.embedding_window)
        self.precipitation_channel = None
        self.precipitation_normalizers = {}
        if plan.clamp_precipitation_after_call:
            if dataset is None:
                raise ValueError("Precipitation clamping after model calls requires the rollout dataset.")
            for group_index, variables in enumerate(_grouped_variables(dataset.data_dict)):
                if PRECIPITATION_VARIABLE in variables:
                    channel_index = variables.index(PRECIPITATION_VARIABLE)
                    self.precipitation_channel = group_index, slice(channel_index, channel_index + 1)
                    if dataset.normalize_data:
                        self.precipitation_normalizers = {
                            zoom: normalizers[PRECIPITATION_VARIABLE]
                            for zoom, normalizers in dataset.var_normalizers.items()
                        }
                    break

    def predict_step(self, batch, batch_idx):
        observations, _, observation_masks, embeddings, patches = batch
        frame_configs = merge_sampling_dicts(
            {
                zoom: {**sampling, "n_past_ts": 0, "n_future_ts": 0}
                for zoom, sampling in self.plan.source_sampling.items()
            },
            patches,
        )
        states = [{stage.name: {} for stage in self.plan.stages} for _ in range(self.plan.n_members)]
        for invocation in self.plan.invocations:
            self._run_invocation(
                invocation, observations, observation_masks, embeddings, patches, states, frame_configs
            )

        return {
            "output_members": [self._combine_outputs(state, observations, frame_configs) for state in states],
            "patch_index_zooms": patches,
        }

    def _run_invocation(self, invocation, observations, observation_masks, embeddings, patches, states, frame_configs):
        stage = invocation.stage
        model = self.models[stage.name]
        sample_configs = merge_sampling_dicts(stage.model_sampling, patches)
        stage_embeddings = _time_embeddings(embeddings, self.embedding_sampling, stage, invocation.center)
        members_by_history = {}
        for state in states:
            # Shared forecasts keep the same tensor objects across members.
            history = tuple(
                id(frame)
                for slot, origin in invocation.inputs.items() if origin != "source"
                for frame in state[origin][slot]
            )
            members_by_history.setdefault(history, []).append(state)

        for members in members_by_history.values():
            inputs, masks = _build_inputs(
                invocation, observations, observation_masks, members[0], self.plan.source_sampling
            )
            if isinstance(model, LightningMGResidualFlowMatchingModel):
                sample = model.prepare_residual_prediction(inputs, masks, stage_embeddings, sample_configs)
            elif isinstance(model, PROBABILISTIC_MODELS):
                sample = partial(
                    model._predict_step, inputs, [], patches, masks, stage_embeddings,
                    sample_configs=stage.model_sampling,
                )
            else:
                prediction = model(
                    x_zooms_groups=inputs, mask_zooms_groups=masks, emb_groups=stage_embeddings,
                    sample_configs=sample_configs,
                )
                selected = _select_output(stage, prediction, observations, invocation.center, False)
                for state in members:
                    self._store_prediction(selected, invocation, observations, state, frame_configs)
                continue
            for state in members:
                selected = _select_output(stage, sample(), observations, invocation.center, True)
                self._store_prediction(selected, invocation, observations, state, frame_configs)
            del sample

    def _store_prediction(self, selected, invocation, observations, state, frame_configs):
        stage_name = invocation.stage.name
        state[stage_name].update(selected)
        if self.precipitation_channel is None:
            return

        group_index, variable = self.precipitation_channel
        precipitation_slots = [slot for slot, groups in selected.items() if groups[group_index] is not None]
        if not self.plan.apply_diff:
            for zoom, lead in precipitation_slots:
                groups = selected[zoom, lead]
                field = groups[group_index][:, variable].unsqueeze(2)
                floor = self._precipitation_floor(field, zoom)
                state[stage_name][zoom, lead] = self._replace_precipitation(groups, field.clamp_min(floor))
            return

        observed = observations[group_index]
        for lead in sorted({lead for _, lead in precipitation_slots}):
            forecasts, contributions = {}, {}
            for zoom in observed:
                slot = zoom, lead
                origin = stage_name if slot in selected else invocation.inputs.get(
                    slot, self.plan.output_components.get(zoom)
                )
                if origin == "source":
                    index = lead + self.plan.source_sampling[zoom]["n_past_ts"]
                    contributions[zoom] = observed[zoom][:, variable, index:index + 1]
                elif origin is not None and slot in state[origin]:
                    forecasts[zoom] = origin
                    frame = state[origin][slot][group_index]
                    contributions[zoom] = frame[:, variable].unsqueeze(2)

            finest = max(forecasts)
            zooms = sorted(zoom for zoom in observed if zoom <= finest)
            if any(zoom not in contributions for zoom in zooms):
                # The remaining scales may be forecast by a later call at this lead.
                continue

            finest_field = contributions[finest]
            coarser = {zoom: contributions[zoom] for zoom in zooms[:-1]}
            coarse_field = decode_zooms(coarser, frame_configs, finest)[finest] if coarser else 0
            composed = coarse_field + finest_field
            floor = self._precipitation_floor(composed, finest)
            origin = forecasts[finest]
            model = self.models[origin]
            if (
                len(zooms) > 1 and isinstance(model, LightningMGFlowMatchingModel)
                and model.flow_matching.hard_residual_constraints
            ):
                clamped = _clamp_preserving_mean(composed, floor, 4 ** (finest - zooms[-2]))
            else:
                clamped = composed.clamp_min(floor)

            # Store the correction at the finest forecast scale for subsequent calls.
            groups = state[origin][finest, lead]
            residual = torch.where(clamped == composed, finest_field, clamped - coarse_field)
            state[origin][finest, lead] = self._replace_precipitation(groups, residual)

    def _precipitation_floor(self, field, zoom):
        zero = torch.zeros_like(field[:1, :, :, :1])
        normalizer = self.precipitation_normalizers.get(zoom)
        return zero if normalizer is None else normalizer.normalize(zero)

    def _replace_precipitation(self, groups, precipitation):
        group_index, variable = self.precipitation_channel
        groups = list(groups)
        groups[group_index] = groups[group_index].clone()
        groups[group_index][:, variable] = precipitation.squeeze(2)
        return groups

    def _combine_outputs(self, state, observations, frame_configs):
        components = self.plan.output_components
        zoom = max(components)
        result = []
        for group_index in range(len(observations)):
            fields = {}
            for level, name in components.items():
                frames = [state[name][level, lead][group_index] for lead in self.plan.lead_times]
                if frames[0] is not None:
                    fields[level] = torch.stack(frames, dim=2)
            if self.plan.apply_diff and fields:
                result.append(decode_zooms(fields, frame_configs, zoom))
            else:
                result.append({zoom: fields[zoom]} if zoom in fields else {})
        return result


def _load_dataset(config, directory, plan):
    data_config = plan.stages[0].config
    if "data_config" in config:
        data_config = OmegaConf.load(_model_path(config.data_config, directory))
    split = config.get("split", "test")
    data = OmegaConf.merge(data_config.data_split[split], config.get("data_overrides", {}))
    data = OmegaConf.to_container(data, resolve=True)
    source = _zoom_map(data["source"])
    missing = set(plan.source_sampling) - set(source)
    if missing:
        raise ValueError(f"The rollout data split is missing source zooms {sorted(missing)}.")
    data["source"] = {zoom: source[zoom] for zoom in plan.source_sampling}
    data["target"] = data["source"]

    variable_groups, variable_ids = _normalize_variables_config(data["variables"])
    for stage in plan.stages:
        training_data = stage.config.get("data_split", {}).get("train", {})
        if "variables" in training_data:
            groups, ids = _normalize_variables_config(training_data["variables"])
            if list(groups.items()) != list(variable_groups.items()) or ids != variable_ids:
                raise ValueError(f"{stage.name} uses different variable groups or IDs from the rollout dataset.")

    loader_options = OmegaConf.merge(data_config.dataloader.dataset, config.get("dataset_overrides", {}))
    loader_options = OmegaConf.to_container(loader_options, resolve=True)
    if loader_options.get("variables_as_features"):
        raise ValueError("The rollout dataset must use grouped fields.")
    for stage in plan.stages:
        normalized = stage.config.dataloader.dataset.get("normalize_data", True)
        if normalized != loader_options.get("normalize_data", True):
            raise ValueError(f"{stage.name} uses a different normalize_data setting from the rollout dataset.")
    loader_options.update(
        sampling_zooms=plan.source_sampling,
        sampling_zooms_collate=None,
        sampling_zooms_target=plan.source_sampling,
        sampling_times_emb=plan.embedding_window,
        apply_diff=plan.apply_diff,
        target_time_shift=0,
        output_max_zoom_only=False,
        output_binary_mask=True,
        p_dropout=0,
        p_dropout_all=0,
        n_sample_variables=-1,
    )
    dataset = instantiate(loader_options, data_dict=data)
    if not len(dataset):
        raise ValueError("The source split has no forecast origins with the required time windows.")
    if plan.apply_diff:
        output_zoom = max(plan.output_components)
        for group, zooms in dataset.group_zooms.items():
            if group in {"embedding", "embedding_1D"}:
                continue
            for stage in plan.stages:
                stage_zooms = set(stage.sampling) & zooms
                missing_parents = (
                    stage_zooms and any(zoom < max(stage_zooms) for zoom in zooms - stage_zooms)
                )
                if missing_parents:
                    raise ValueError(f"{stage.name} omits a coarser input needed for the {group!r} zoom components.")
            if set(plan.output_components) & zooms and any(
                zoom <= output_zoom for zoom in zooms - plan.output_components.keys()
            ):
                raise ValueError(f"output.components omits a zoom needed to reconstruct the {group!r} fields.")

    datamodule_options = OmegaConf.merge(
        data_config.dataloader.datamodule,
        {"use_costum_ddp_sampler": False, "shuffle": False},
        config.get("datamodule", {}),
    )
    datamodule = instantiate(datamodule_options, dataset_test=dataset)
    return dataset, datamodule


def run_rollout(config_path: Path, overrides: Sequence[str] = ()) -> None:
    import zarr

    from .rollout import HealPixZarrPredictionWriter, build_prediction_trainer

    if overrides:
        with initialize_config_dir(config_dir=str(config_path.parent.resolve()), version_base=None):
            config = compose(config_name=config_path.name, overrides=list(overrides))
    else:
        config = OmegaConf.load(config_path)
    plan = build_rollout_plan(config, config_path.parent)
    output_path = _model_path(config.output.path, config_path.parent)
    overwrite = config.output.get("overwrite", False)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Rollout output path already exists: {output_path}. "
            "Set output.overwrite=true to replace it."
        )

    dataset, datamodule = _load_dataset(config, config_path.parent, plan)
    models = {stage.name: _load_model(stage) for stage in plan.stages}
    trainer_config = OmegaConf.merge(
        {"_target_": "lightning.Trainer", "accelerator": "auto", "devices": 1},
        config.get("trainer", {}),
    )
    trainer = build_prediction_trainer(trainer_config, run_name="multimodel_rollout")
    if trainer.num_devices != 1 or trainer.num_nodes != 1:
        raise ValueError("Multi-model Zarr rollout requires one prediction device.")
    writer = HealPixZarrPredictionWriter(
        output_path=str(output_path),
        dataset=dataset,
        zoom=max(plan.output_components),
        combined_zoom=max(plan.output_components),
        n_autoregressive_steps=len(plan.lead_times),
        lead_times=plan.lead_times,
        n_members=plan.n_members,
        overwrite=overwrite,
        time_chunk=config.output.get("time_chunk", 1),
        prediction_timedelta_chunk=config.output.get("prediction_timedelta_chunk"),
        clamp_precipitation=config.output.get("clamp_precipitation", False),
    )
    trainer.callbacks.append(writer)
    trainer.predict(
        model=MultiModelForecast(plan, models, dataset),
        dataloaders=datamodule.test_dataloader(),
        return_predictions=False,
    )
    if writer._root is None:
        raise RuntimeError("No forecast batches were written.")
    zarr.consolidate_metadata(str(output_path))
    print(f"Wrote rollout to {output_path}")
