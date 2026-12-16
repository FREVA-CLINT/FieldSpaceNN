import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ...modules.grids.grid_layer import GridLayer

ZoomFields = Dict[int, torch.Tensor]


@dataclass
class BlockWrapContext:
    mask_zooms: Dict[int, torch.Tensor]
    emb: Dict[str, Any]
    sample_configs: Mapping[int, Dict[str, Any]]


class BlockWrapOperation(nn.Module):
    operation_kind = "base"

    def pre(
        self,
        x_zooms: ZoomFields,
        context: BlockWrapContext,
    ) -> Tuple[ZoomFields, Any]:
        return x_zooms, None

    def post(
        self,
        x_zooms: ZoomFields,
        state: Any,
        context: BlockWrapContext,
    ) -> ZoomFields:
        return x_zooms


class BlockWrapConfig:
    operation_kind = "base"

    def build(
        self,
        *,
        grid_layers: nn.ModuleDict,
    ) -> BlockWrapOperation:
        raise NotImplementedError

    def get_stage_input_zooms(self, current_in_zooms: Sequence[int]) -> List[int]:
        return [int(zoom) for zoom in current_in_zooms]

    def get_stage_input_features(
        self,
        *,
        current_in_zooms: Sequence[int],
        current_in_features: Sequence[int],
    ) -> List[int]:
        del current_in_zooms
        return [int(feature) for feature in current_in_features]

    def get_stage_output_layout(
        self,
        *,
        stage_in_zooms: Sequence[int],
        stage_in_features: Sequence[int],
        stage_out_zooms: Sequence[int],
        stage_out_features: Sequence[int],
    ) -> Tuple[List[int], List[int]]:
        del stage_in_zooms
        del stage_in_features
        return (
            [int(zoom) for zoom in stage_out_zooms],
            [int(feature) for feature in stage_out_features],
        )


def create_block_wrap_operation(
    wrap_conf: Any,
    *,
    grid_layers: nn.ModuleDict,
) -> BlockWrapOperation:
    if not isinstance(wrap_conf, BlockWrapConfig):
        raise TypeError(
            "block_wrap_configs entries must instantiate BlockWrapConfig targets, "
            f"got {type(wrap_conf).__name__}."
        )

    operation = wrap_conf.build(grid_layers=grid_layers)
    if not isinstance(operation, BlockWrapOperation):
        raise TypeError(
            f"{type(wrap_conf).__name__}.build() must return a BlockWrapOperation, "
            f"got {type(operation).__name__}."
        )

    return operation


def validate_block_wrap_operation_sequence(operations: Mapping[str, BlockWrapOperation]) -> None:
    seen_kinds: Dict[str, str] = {}
    for name, operation in operations.items():
        kind = getattr(operation, "operation_kind", type(operation).__name__)
        if kind in seen_kinds:
            raise ValueError(
                f"Duplicate block wrap operation kind `{kind}` is not supported: "
                f"`{seen_kinds[kind]}` and `{name}`."
            )
        seen_kinds[kind] = name


def apply_saved_residuals(
    *,
    x_zooms: ZoomFields,
    saved_zooms: ZoomFields,
    mask_zooms: ZoomFields,
    saved_masks: ZoomFields,
    mode: str,
    gamma: Optional[Union[torch.Tensor, nn.ParameterDict]] = None,
) -> ZoomFields:
    outputs = dict(x_zooms)
    for zoom, saved in saved_zooms.items():
        current = x_zooms[zoom]
        if current.shape != saved.shape:
            raise ValueError(f"Residual fields at zoom {zoom} must have matching shapes")
        if mode == "add":
            outputs[zoom] = saved + current
        elif mode == "add_residual":
            weight = gamma[str(zoom)] if isinstance(gamma, nn.ParameterDict) else gamma
            outputs[zoom] = saved + weight * current
        elif mode == "masked":
            mask = mask_zooms[zoom]
            if mask.shape != current.shape or saved_masks[zoom].shape != saved.shape:
                raise ValueError(f"Residual masks at zoom {zoom} must match field shapes")
            outputs[zoom] = (
                torch.where(mask, current, saved)
                if mask.dtype == torch.bool
                else saved * (1 - mask) + current * mask
            )
        else:
            raise ValueError(f"Unsupported residual mode {mode!r}")
    return outputs


class ResidualBlockWrapConfig(BlockWrapConfig):
    operation_kind = "residual"

    def __init__(
        self,
        mode: str = "add",
        zooms: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> None:
        self.mode: str
        self.zooms: Optional[List[int]]

        zooms = None if zooms is None else [int(zoom) for zoom in zooms]

        inputs = copy.deepcopy(locals())
        for input_name, value in inputs.items():
            if input_name == "kwargs":
                for kw_name, kw_value in value.items():
                    setattr(self, kw_name, kw_value)
            else:
                setattr(self, input_name, value)

    def build(
        self,
        *,
        grid_layers: nn.ModuleDict,
    ) -> BlockWrapOperation:
        gamma_zooms = (
            self.zooms
            if self.zooms is not None
            else [int(zoom) for zoom in grid_layers.keys()]
        )
        return ResidualBlockWrapOperation(
            mode=self.mode,
            zooms=self.zooms,
            gamma_zooms=gamma_zooms,
        )


class ResidualBlockWrapOperation(BlockWrapOperation):
    operation_kind = "residual"

    def __init__(
        self,
        mode: str = "add",
        zooms: Optional[Sequence[int]] = None,
        gamma_zooms: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.zooms = None if zooms is None else [int(zoom) for zoom in zooms]
        self.gamma = (
            nn.ParameterDict(
                {
                    str(int(zoom)): nn.Parameter(torch.tensor(1.0e-12))
                    for zoom in (gamma_zooms or self.zooms or [])
                }
            )
            if mode == "add_residual"
            else None
        )

    def pre(
        self,
        x_zooms: ZoomFields,
        context: BlockWrapContext,
    ) -> Tuple[ZoomFields, Tuple[ZoomFields, ZoomFields]]:
        zooms = x_zooms if self.zooms is None else self.zooms
        saved = {zoom: x_zooms[zoom] for zoom in zooms}
        masks = {zoom: context.mask_zooms[zoom] for zoom in zooms} if self.mode == "masked" else {}
        return x_zooms, (saved, masks)

    def post(
        self,
        x_zooms: ZoomFields,
        state: Tuple[ZoomFields, ZoomFields],
        context: BlockWrapContext,
    ) -> ZoomFields:
        saved, masks = state
        return apply_saved_residuals(
            x_zooms=x_zooms, saved_zooms=saved, mask_zooms=context.mask_zooms,
            saved_masks=masks, mode=self.mode, gamma=self.gamma,
        )


class AddZoomsBlockWrapConfig(BlockWrapConfig):
    """Preserve selected input zooms across a wrapped block stage."""

    operation_kind = "add_zooms"

    def __init__(
        self,
        zooms: Sequence[int],
        **kwargs: Any,
    ) -> None:
        self.zooms = [int(zoom) for zoom in zooms]
        for name, value in kwargs.items():
            setattr(self, name, value)

    def build(
        self,
        *,
        grid_layers: nn.ModuleDict,
    ) -> BlockWrapOperation:
        del grid_layers
        return AddZoomsBlockWrapOperation(zooms=self.zooms)

    def get_stage_output_layout(
        self,
        *,
        stage_in_zooms: Sequence[int],
        stage_in_features: Sequence[int],
        stage_out_zooms: Sequence[int],
        stage_out_features: Sequence[int],
    ) -> Tuple[List[int], List[int]]:
        input_features = {
            int(zoom): int(feature)
            for zoom, feature in zip(stage_in_zooms, stage_in_features)
        }
        missing_zooms = [zoom for zoom in self.zooms if zoom not in input_features]
        if missing_zooms:
            raise ValueError(
                "Add-zooms block wrap requires selected zooms to be present in "
                f"the stage input; missing {missing_zooms}."
            )

        output_zooms = list(self.zooms)
        output_features = [input_features[zoom] for zoom in self.zooms]
        for zoom, feature in zip(stage_out_zooms, stage_out_features):
            zoom = int(zoom)
            if zoom in output_zooms:
                raise ValueError(
                    "Add-zooms block wrap cannot restore a zoom that is also "
                    f"emitted by the wrapped blocks: {zoom}."
                )
            output_zooms.append(zoom)
            output_features.append(int(feature))
        return output_zooms, output_features


class AddZoomsBlockWrapOperation(BlockWrapOperation):
    """Reinsert selected pre-stage zoom tensors into the post-stage mappings."""

    operation_kind = "add_zooms"

    def __init__(self, zooms: Sequence[int]) -> None:
        super().__init__()
        self.zooms = [int(zoom) for zoom in zooms]

    def pre(
        self,
        x_zooms: ZoomFields,
        context: BlockWrapContext,
    ) -> Tuple[ZoomFields, ZoomFields]:
        missing = set(self.zooms) - x_zooms.keys()
        if missing:
            raise ValueError(f"Add-zooms block wrap is missing input zooms {sorted(missing)}")
        return x_zooms, {zoom: x_zooms[zoom] for zoom in self.zooms}

    def post(
        self,
        x_zooms: ZoomFields,
        state: ZoomFields,
        context: BlockWrapContext,
    ) -> ZoomFields:
        duplicates = x_zooms.keys() & state.keys()
        if duplicates:
            raise ValueError(f"Add-zooms block wrap cannot restore emitted zooms {sorted(duplicates)}")
        return {**state, **x_zooms}


class ShiftZoomsBlockWrapConfig(BlockWrapConfig):
    operation_kind = "shift_zooms"

    def __init__(
        self,
        token_zoom: int,
        zooms: Optional[Sequence[int]] = None,
        q_zooms: Union[Sequence[int], int] = -1,
        kv_zooms: Union[Sequence[int], int] = -1,
        multi_shift: bool = False,
        direction: str = "east",
        **kwargs: Any,
    ) -> None:
        self.token_zoom: int
        self.zooms: Optional[Sequence[int]]
        self.q_zooms: Union[Sequence[int], int]
        self.kv_zooms: Union[Sequence[int], int]
        self.multi_shift: bool
        self.direction: str

        inputs = copy.deepcopy(locals())
        for input_name, value in inputs.items():
            if input_name == "kwargs":
                for kw_name, kw_value in value.items():
                    setattr(self, kw_name, kw_value)
            else:
                setattr(self, input_name, value)

    def build(
        self,
        *,
        grid_layers: nn.ModuleDict,
    ) -> BlockWrapOperation:
        zooms = _resolve_shift_zooms(self.zooms, self.q_zooms, self.kv_zooms)
        return ShiftZoomsBlockWrapOperation(
            grid_layers=grid_layers,
            token_zoom=self.token_zoom,
            zooms=zooms,
            multi_shift=self.multi_shift,
            direction=self.direction,
        )


class ShiftZoomsBlockWrapOperation(BlockWrapOperation):
    operation_kind = "shift_zooms"

    def __init__(
        self,
        *,
        grid_layers: Mapping[str, GridLayer],
        token_zoom: int,
        zooms: Sequence[int],
        multi_shift: bool = False,
        direction: str = "east",
    ) -> None:
        super().__init__()
        self.grid_layers = grid_layers
        self.token_zoom = token_zoom
        self.zooms = list(zooms)
        self.multi_shift = multi_shift
        self.direction = direction

        if not self.zooms:
            raise ValueError("ShiftZoomsBlockWrapOperation requires at least one zoom.")

        if not multi_shift and str(int(token_zoom + 1)) not in grid_layers:
            raise ValueError(
                f"ShiftZoomsBlockWrapOperation requires grid layer `{token_zoom + 1}` when multi_shift is False."
            )

        if multi_shift:
            missing = [zoom for zoom in self.zooms if str(int(zoom)) not in grid_layers]
            if missing:
                raise ValueError(
                    "ShiftZoomsBlockWrapOperation requires grid layers for all shifted zooms, "
                    f"missing {missing}."
                )

    def _apply_shift(
        self,
        x_zooms: ZoomFields,
        context: BlockWrapContext,
        reverse: bool,
    ) -> ZoomFields:
        outputs = dict(x_zooms)
        for zoom in self.zooms:
            if zoom not in outputs:
                raise ValueError(f"Shift block wrap requires zoom {zoom}")
            if zoom not in context.sample_configs:
                raise ValueError(f"Shift block wrap requires sample_configs for zoom {zoom}")
            grid = self.grid_layers[str(zoom if self.multi_shift else self.token_zoom + 1)]
            outputs[zoom] = grid.apply_shift(
                outputs[zoom], self.direction, **context.sample_configs[zoom], reverse=reverse
            )[0]
        return outputs

    def pre(self, x_zooms: ZoomFields, context: BlockWrapContext) -> Tuple[ZoomFields, None]:
        return self._apply_shift(x_zooms, context, reverse=False), None

    def post(self, x_zooms: ZoomFields, state: None, context: BlockWrapContext) -> ZoomFields:
        return self._apply_shift(x_zooms, context, reverse=True)


def _resolve_shift_zooms(
    zooms: Optional[Sequence[int]],
    q_zooms: Union[Sequence[int], int],
    kv_zooms: Union[Sequence[int], int],
) -> List[int]:
    if zooms is not None:
        return [int(zoom) for zoom in zooms]

    ordered_zooms: List[int] = []
    for zoom_collection in (q_zooms, kv_zooms):
        if isinstance(zoom_collection, int):
            if zoom_collection == -1:
                continue
            ordered_zooms.append(int(zoom_collection))
            continue

        for zoom in zoom_collection:
            zoom_int = int(zoom)
            if zoom_int not in ordered_zooms:
                ordered_zooms.append(zoom_int)

    if not ordered_zooms:
        raise ValueError(
            "ShiftZoomsBlockWrapConfig requires either `zooms` or at least one configured q_zooms/kv_zooms entry."
        )

    return ordered_zooms
