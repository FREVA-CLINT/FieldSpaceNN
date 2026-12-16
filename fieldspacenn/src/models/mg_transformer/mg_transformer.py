import copy
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from ...modules.field_space.field_space_base import DiffDecoder, GLOBAL_EMBEDDER_CACHE_KEY
from ...modules.embedding.embedder import get_embedder
from ...utils.two_channel_prediction import LogVarianceTransform
from .block_wrap_operations import (
    BlockWrapContext,
    BlockWrapConfig,
    BlockWrapOperation,
    create_block_wrap_operation,
    validate_block_wrap_operation_sequence,
)
from .mg_base_model import MG_base_model, create_encoder_decoder_block, create_missing_zooms


class BlockExecutionStage(nn.Module):
    def __init__(
        self,
        *,
        wrap_operations: Optional[Mapping[str, BlockWrapOperation]] = None,
        blocks: Optional[Mapping[str, nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.wrap_operations = nn.ModuleDict(wrap_operations or {})
        self.blocks = nn.ModuleDict(blocks or {})
        if self.wrap_operations:
            validate_block_wrap_operation_sequence(self.wrap_operations)

    def forward(
        self,
        fields: Dict[int, torch.Tensor],
        context: BlockWrapContext,
    ) -> Dict[int, torch.Tensor]:
        wrap_states: List[tuple[BlockWrapOperation, Any]] = []

        for operation in self.wrap_operations.values():
            fields, state = operation.pre(fields, context)
            wrap_states.append((operation, state))

        for block in self.blocks.values():
            fields = block(
                fields,
                sample_configs=context.sample_configs,
                mask_zooms=context.mask_zooms,
                emb=context.emb,
            )

        for operation, state in reversed(wrap_states):
            fields = operation.post(fields, state, context)

        return fields


class MG_Transformer(MG_base_model):
    """
    Multi-grid transformer composed of configurable encoder/decoder blocks.
    """

    def __init__(
        self,
        mgrids: Sequence[Mapping[str, Any]],
        block_configs: Optional[Mapping[str, Any]] = None,
        in_zooms: Sequence[int] = (),
        block_wrap_configs: Optional[Mapping[str, Any]] = None,
        pre_block_configs: Optional[Mapping[str, Any]] = None,
        in_features: int = 1,
        n_variables: int = 1,
        initialize_indexed_variables_with_same_values: bool = True,
        initialize_indexed_space_with_same_values: bool = True,
        use_global_embedder: bool = False,
        log_variance_transform: Optional[LogVarianceTransform] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the multi-grid transformer and its block stack.

        :param mgrids: Multi-grid configuration used by the base model.
        :param block_configs: Mapping of block configurations.
        :param in_zooms: Input zoom levels used by the model.
        :param block_wrap_configs: Optional mapping of wrap stages or global wrap operations.
        :param pre_block_configs: Optional blocks executed before wrap operations begin.
        :param in_features: Number of input features per variable.
        :param n_variables: Number of flattened variable channels.
        :param initialize_indexed_variables_with_same_values: Flag
            controlling identical initialization of variable-indexed parameter rows.
        :param initialize_indexed_space_with_same_values: Flag
            controlling identical initialization of space-indexed parameter rows.
        :param log_variance_transform: Optional transform for two-channel mean/log-variance outputs.
        :param kwargs: Additional arguments forwarded to block factories.
        :return: None.
        """
        super().__init__(mgrids)

        self.in_zooms: Sequence[int] = in_zooms
        self.in_features: int = in_features
        self.n_variables = n_variables
        self.initialize_indexed_variables_with_same_values = initialize_indexed_variables_with_same_values
        self.initialize_indexed_space_with_same_values = initialize_indexed_space_with_same_values
        self.use_global_embedder = use_global_embedder
        self.block_build_kwargs = dict(kwargs)
        self.global_embedders = (
            self._build_global_embedders(block_configs, block_wrap_configs, pre_block_configs)
            if use_global_embedder
            else nn.ModuleDict()
        )
        if self.global_embedders:
            self.block_build_kwargs["global_embedders"] = self.global_embedders

        self.block_stages: nn.ModuleDict = nn.ModuleDict()
        self.block_wrap_operations: nn.ModuleDict = nn.ModuleDict()
        self.Blocks: nn.ModuleDict = nn.ModuleDict()
        self.pre_stage = BlockExecutionStage()

        current_in_zooms = list(in_zooms)
        current_in_features = [in_features] * len(in_zooms)
        block_configs = {} if block_configs is None else block_configs
        pre_block_configs = {} if pre_block_configs is None else pre_block_configs

        if pre_block_configs:
            pre_blocks, current_in_zooms, current_in_features = self._build_blocks(
                block_configs=pre_block_configs,
                in_zooms=current_in_zooms,
                in_features=current_in_features,
                block_build_kwargs=dict(self.block_build_kwargs),
            )
            self.pre_stage = BlockExecutionStage(blocks=pre_blocks)

        has_stage_local_blocks = (
            block_wrap_configs is not None
            and any(bool(getattr(wrap_conf, "block_configs", None)) for wrap_conf in block_wrap_configs.values())
        )

        if has_stage_local_blocks:
            for wrap_key, wrap_conf in block_wrap_configs.items():
                assert isinstance(wrap_key, str), "block wrap keys should be strings"
                stage_block_configs = getattr(wrap_conf, "block_configs", None)
                if not stage_block_configs:
                    raise ValueError(
                        "When any block_wrap_configs entry defines block_configs, every block_wrap_configs entry "
                        "must define block_configs."
                    )

                stage_build_kwargs = dict(self.block_build_kwargs)
                stage_wrap_operations = nn.ModuleDict()
                stage_in_zooms = list(current_in_zooms)
                stage_in_features = list(current_in_features)
                if isinstance(wrap_conf, BlockWrapConfig):

                    stage_in_zooms = wrap_conf.get_stage_input_zooms(current_in_zooms)
                    stage_in_features = wrap_conf.get_stage_input_features(
                        current_in_zooms=current_in_zooms,
                        current_in_features=current_in_features,
                    )
                stage_wrap_operations[wrap_key] = create_block_wrap_operation(
                    wrap_conf,
                    grid_layers=self.grid_layers,
                )

                stage_blocks, current_in_zooms, current_in_features = self._build_blocks(
                    block_configs=stage_block_configs,
                    in_zooms=stage_in_zooms,
                    in_features=stage_in_features,
                    block_build_kwargs=stage_build_kwargs,
                )
                if isinstance(wrap_conf, BlockWrapConfig):
                    current_in_zooms, current_in_features = wrap_conf.get_stage_output_layout(
                        stage_in_zooms=stage_in_zooms,
                        stage_in_features=stage_in_features,
                        stage_out_zooms=current_in_zooms,
                        stage_out_features=current_in_features,
                    )
                self.block_stages[wrap_key] = BlockExecutionStage(
                    wrap_operations=stage_wrap_operations,
                    blocks=stage_blocks,
                )

            if block_configs:
                trailing_blocks, current_in_zooms, current_in_features = self._build_blocks(
                    block_configs=block_configs,
                    in_zooms=current_in_zooms,
                    in_features=current_in_features,
                    block_build_kwargs=dict(self.block_build_kwargs),
                )
                self.block_stages["unwrapped_blocks"] = BlockExecutionStage(blocks=trailing_blocks)

            if self.block_stages:
                final_stage = list(self.block_stages.values())[-1]
                if final_stage.blocks:
                    list(final_stage.blocks.values())[-1].out_features = [current_in_features[0]]

        else:
            if block_wrap_configs:
                for wrap_key, wrap_conf in block_wrap_configs.items():
                    assert isinstance(wrap_key, str), "block wrap keys should be strings"
                    self.block_wrap_operations[wrap_key] = create_block_wrap_operation(
                        wrap_conf,
                        grid_layers=self.grid_layers,
                    )
                validate_block_wrap_operation_sequence(self.block_wrap_operations)

            self.Blocks, current_in_zooms, current_in_features = self._build_blocks(
                block_configs=block_configs,
                in_zooms=current_in_zooms,
                in_features=current_in_features,
                block_build_kwargs=dict(self.block_build_kwargs),
            )

            if self.Blocks:
                list(self.Blocks.values())[-1].out_features = [current_in_features[0]]

        self.decoder: DiffDecoder = DiffDecoder()
        self.log_variance_transform = log_variance_transform

    def _iter_embedding_block_configs(
        self,
        block_configs: Optional[Mapping[str, Any]],
        block_wrap_configs: Optional[Mapping[str, Any]],
        pre_block_configs: Optional[Mapping[str, Any]],
    ) -> Iterable[Any]:
        if pre_block_configs is not None:
            yield from pre_block_configs.values()

        if block_configs is not None:
            yield from block_configs.values()

        if block_wrap_configs is None:
            return

        for wrap_conf in block_wrap_configs.values():
            stage_block_configs = getattr(wrap_conf, "block_configs", None)
            if stage_block_configs:
                yield from stage_block_configs.values()

    def _resolve_embed_input_zoom(self, block_conf: Any) -> int:
        embed_confs = getattr(block_conf, "embed_confs", {}) or {}
        if "input_zoom" in embed_confs:
            return int(embed_confs["input_zoom"])

        q_zooms = getattr(block_conf, "q_zooms", None)
        if q_zooms is not None:
            if isinstance(q_zooms, int):
                return (
                    int(min(self.in_zooms))
                    if q_zooms == -1
                    else int(q_zooms)
                )
            return int(min(q_zooms))

        block_in_zooms = getattr(block_conf, "in_zooms", None)
        if block_in_zooms:
            return int(min(block_in_zooms))
        return int(min(self.in_zooms))

    def _build_global_embedders(
        self,
        block_configs: Optional[Mapping[str, Any]],
        block_wrap_configs: Optional[Mapping[str, Any]],
        pre_block_configs: Optional[Mapping[str, Any]],
    ) -> nn.ModuleDict:
        global_embedders = nn.ModuleDict()
        global_embed_confs_by_zoom: Dict[str, Dict[str, Any]] = {}

        for block_conf in self._iter_embedding_block_configs(
            block_configs,
            block_wrap_configs,
            pre_block_configs,
        ):
            embed_confs = getattr(block_conf, "embed_confs", None)
            if not embed_confs or not embed_confs.get("embed_names"):
                continue

            input_zoom = self._resolve_embed_input_zoom(block_conf)
            zoom_key = str(input_zoom)

            if zoom_key not in global_embed_confs_by_zoom:
                merged_embed_confs = copy.deepcopy(embed_confs)
                merged_embed_confs["embed_names"] = self._normalize_embed_names(embed_confs["embed_names"])
                global_embed_confs_by_zoom[zoom_key] = merged_embed_confs
                continue

            merged_embed_confs = global_embed_confs_by_zoom[zoom_key]
            merged_mode = merged_embed_confs.get("embed_mode", "sum")
            block_mode = embed_confs.get("embed_mode", "sum")
            if block_mode != merged_mode:
                raise ValueError(
                    f"Embedding configs for input zoom {input_zoom} use "
                    f"incompatible embed modes: {merged_mode!r} and {block_mode!r}"
                )
            merged_embed_confs["embed_names"] = self._merge_embed_name_lists(
                merged_embed_confs["embed_names"],
                embed_confs["embed_names"],
            )
            for embed_name, embed_conf in embed_confs.get("embed_confs", {}).items():
                if embed_name not in merged_embed_confs["embed_confs"]:
                    merged_embed_confs["embed_confs"][embed_name] = copy.deepcopy(embed_conf)

        for zoom_key, embed_confs in global_embed_confs_by_zoom.items():
            global_embedders[zoom_key] = get_embedder(
                **embed_confs,
                grid_layers=self.grid_layers,
                zoom=int(zoom_key),
            )

        return global_embedders

    @staticmethod
    def _normalize_embed_names(embed_names: Sequence[Any]) -> List[str]:
        if not embed_names:
            return []

        first_entry = embed_names[0]
        if isinstance(first_entry, Sequence) and not isinstance(first_entry, str):
            normalized: List[str] = []
            for group in embed_names:
                for embed_name in group:
                    if embed_name not in normalized:
                        normalized.append(str(embed_name))
            return normalized

        return [str(embed_name) for embed_name in embed_names]

    def _merge_embed_name_lists(
        self,
        base_embed_names: Sequence[Any],
        new_embed_names: Sequence[Any],
    ) -> List[str]:
        merged = self._normalize_embed_names(base_embed_names)
        for embed_name in self._normalize_embed_names(new_embed_names):
            if embed_name not in merged:
                merged.append(embed_name)
        return merged

    def _build_blocks(
        self,
        *,
        block_configs: Mapping[str, Any],
        in_zooms: Sequence[int],
        in_features: Sequence[int],
        block_build_kwargs: Mapping[str, Any],
    ) -> tuple[nn.ModuleDict, List[int], List[int]]:
        blocks = nn.ModuleDict()
        current_in_zooms = list(in_zooms)
        current_in_features = list(in_features)
        n_variables = self.n_variables
        for block_key, block_conf in block_configs.items():
            block = create_encoder_decoder_block(
                block_conf,
                current_in_zooms,
                current_in_features,
                n_variables,
                self.grid_layers,
                self.initialize_indexed_variables_with_same_values,
                self.initialize_indexed_space_with_same_values,
                **block_build_kwargs,
            )
            blocks[block_key] = block
            current_in_features = list(block.out_features)
            current_in_zooms = list(block.out_zooms)
            n_variables = getattr(block, "n_variables_out", block.n_variables)
        self.n_variables = n_variables
        return blocks, current_in_zooms, current_in_features

    def _prime_global_embedding_cache(
        self,
        emb: Dict[str, Any],
        sample_configs: Mapping[int, Any],
    ) -> None:
        if self.global_embedders:
            emb[GLOBAL_EMBEDDER_CACHE_KEY] = {
                zoom: embedder(emb, sample_configs=sample_configs, output_zoom=int(zoom))
                for zoom, embedder in self.global_embedders.items()
            }

    def decode(
        self,
        x_zooms: Dict[int, torch.Tensor],
        sample_configs: Mapping[int, Any],
        out_zoom: Optional[int] = None,
        emb: Optional[Mapping[str, Any]] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Decode a single zoom-mapping into a requested zoom.

        :param x_zooms: Mapping from zoom level to tensor of shape ``(b, v, t, n, f)``.
        :param sample_configs: Sampling configuration dictionary per zoom.
        :param out_zoom: Optional target zoom level to decode outputs into.
        :param emb: Optional embedding dictionary for decoding.
        :return: Decoded zoom mapping.
        """
        emb = emb or {}
        return self.decoder(x_zooms, emb=emb, sample_configs=sample_configs, out_zoom=out_zoom)

    def forward(
        self,
        x_zooms: Dict[int, torch.Tensor],
        mask_zooms: Optional[Dict[int, torch.Tensor]] = None,
        emb: Optional[Dict[str, Any]] = None,
        sample_configs: Optional[Mapping[int, Any]] = None,
        out_zoom: Optional[int] = None,
    ) -> Dict[int, torch.Tensor]:
        """Run the transformer on one (batch, variable, time, cell, feature) field per zoom."""
        fields, masks, embeddings, configs = create_missing_zooms(
            x_zooms, self.in_zooms, mask_zooms, emb, sample_configs
        )
        self._prime_global_embedding_cache(embeddings, configs)
        context = BlockWrapContext(mask_zooms=masks, emb=embeddings, sample_configs=configs)
        fields = self._run_execution_stages(fields, context)
        if out_zoom is not None:
            fields = self.decoder(fields, sample_configs=configs, out_zoom=out_zoom)
        if self.log_variance_transform is not None:
            fields = {
                zoom: self.log_variance_transform(tensor) if tensor.shape[-1] == 2 else tensor
                for zoom, tensor in fields.items()
            }
        return fields

    def _run_execution_stages(
        self,
        fields: Dict[int, torch.Tensor],
        context: BlockWrapContext,
    ) -> Dict[int, torch.Tensor]:
        if self.pre_stage.blocks:
            fields = self.pre_stage(fields, context)

        if getattr(self, "block_stages", None):
            for stage in self.block_stages.values():
                fields = stage(fields, context)
            return fields

        return self._run_block_sequence_with_wraps(fields, context)

    def _run_block_sequence_with_wraps(
        self,
        fields: Dict[int, torch.Tensor],
        context: BlockWrapContext,
    ) -> Dict[int, torch.Tensor]:
        wrap_states: List[tuple[BlockWrapOperation, Any]] = []

        for operation in self.block_wrap_operations.values():
            fields, state = operation.pre(fields, context)
            wrap_states.append((operation, state))

        for block in self.Blocks.values():
            fields = block(
                fields,
                sample_configs=context.sample_configs,
                mask_zooms=context.mask_zooms,
                emb=context.emb,
            )

        for operation, state in reversed(wrap_states):
            fields = operation.post(fields, state, context)

        return fields
