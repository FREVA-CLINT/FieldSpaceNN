import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from ...modules.field_space.field_space_base import (
    GLOBAL_EMBEDDER_CACHE_KEY,
    ConservativeLayer,
    ConservativeLayerConfig,
)
from ...modules.field_space.field_space_layer import FieldSpaceLayerModule, FieldSpaceLayerConfig
from ...modules.field_space.field_space_attention import FieldSpaceAttentionModule,FieldSpaceAttentionConfig
from ...modules.field_space.field_space_operator import (
    FieldSpaceOperatorConfig,
    FieldSpaceOperatorModule,
)
from ...modules.field_space.healpix_convolution import MultiZoomHealpixConvBase, MultiZoomHealpixConvConfig
from ...modules.field_space.zoom_level_transform import (
    ExpandFeaturesLayer,
    ExpandFeaturesLayerConfig,
    ReencodeZoomsLayer,
    ReencodeZoomsLayerConfig,
    SelectFeaturesLayer,
    SelectFeaturesLayerConfig,
    ZoomLevelTransformConfig,
    ZoomLevelTransformLayer,
)
from ...modules.grids.grid_layer import GridLayer
from ...utils.helpers import check_get

defaults = {
    "predict_var":False,
    'n_head_channels': 32,
    'att_dim': 256,
    'att_dim_mixed': 0,
    "fac_mode": "Tucker",
    "emb_modulation_mode": "shift_scale",
    'embed_confs': {},
    'embed_confs_factor': {},
    'dropout': 0,
    'with_residual': False,
    'use_mask': False
}

def create_missing_zooms(
    x_zooms: Mapping[int, torch.Tensor],
    in_zooms: Sequence[int],
    mask_zooms: Optional[Mapping[int, torch.Tensor]] = None,
    emb: Optional[Mapping[str, Any]] = None,
    sample_configs: Optional[Mapping[Any, Any]] = None,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any], Dict[Any, Any]]:
    """Fill missing model zooms using the finest available field as a shape reference."""
    fields = {int(zoom): value for zoom, value in x_zooms.items()}
    for zoom, field in fields.items():
        if field.ndim != 5:
            raise ValueError(f"Field at zoom {zoom} must have shape (batch, variable, time, cell, feature)")
    masks = {int(zoom): value for zoom, value in (mask_zooms or {}).items() if value is not None}
    embeddings = dict(emb or {})
    configs = copy.deepcopy(dict(sample_configs or {}))
    ref_zoom = max(fields)
    ref = fields[ref_zoom]
    missing_zooms = set(in_zooms) - fields.keys()
    for zoom in sorted(missing_zooms):
        cells = int(ref.shape[3] * 4 ** (zoom - ref_zoom))
        fields[zoom] = ref.new_zeros((*ref.shape[:3], cells, *ref.shape[4:]))
        if masks and zoom not in masks:
            ref_mask = masks[max(masks)]
            masks[zoom] = ref_mask.new_ones((*ref_mask.shape[:3], cells, *ref_mask.shape[4:]))

    for name, value in embeddings.items():
        if name == GLOBAL_EMBEDDER_CACHE_KEY or not isinstance(value, Mapping) or not value:
            continue
        try:
            values_by_zoom = {int(key): tensor for key, tensor in value.items()}
        except (TypeError, ValueError):
            continue
        if not values_by_zoom.keys() & x_zooms.keys():
            continue
        fallback = values_by_zoom[max(values_by_zoom)]
        embeddings[name] = {**dict.fromkeys(missing_zooms, fallback), **values_by_zoom}

    zoom_configs = [key for key in configs if isinstance(key, int)]
    if zoom_configs:
        fallback = configs[max(zoom_configs)]
        for zoom in in_zooms:
            if zoom not in configs:
                configs[zoom] = copy.deepcopy(fallback)
    return fields, masks, embeddings, configs


def create_encoder_decoder_block(
    block_conf: Any,
    in_zooms: Sequence[int],
    in_features: Sequence[int],
    n_variables: int,
    grid_layers: nn.ModuleDict,
    initialize_indexed_variables_with_same_values: bool = True,
    initialize_indexed_space_with_same_values: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """
    Build an encoder or decoder block based on the configuration type.

    :param block_conf: Block configuration object (e.g., FieldLayerConfig).
    :param in_zooms: Input zoom levels for the block.
    :param in_features: Feature counts per zoom.
    :param n_variables: Number of flattened variable channels.
    :param grid_layers: Grid layers used to map spatial neighborhoods.
    :param initialize_indexed_variables_with_same_values: Flag
        controlling identical initialization of variable-indexed parameter rows.
    :param initialize_indexed_space_with_same_values: Flag
        controlling identical initialization of space-indexed parameter rows.
    :param kwargs: Additional configuration overrides.
    :return: Instantiated block module with ``out_features`` set.
    """
    # These layout settings are model-wide defaults, but a block can override
    # any of them. They arrive as explicit factory arguments, unlike the shared
    # keyword settings resolved below, so apply the same local-first precedence.
    def block_override(name: str, inherited: Any) -> Any:
        value = getattr(block_conf, name, None)
        return inherited if value is None else value

    n_variables = int(block_override("n_variables", n_variables))
    initialize_indexed_variables_with_same_values = block_override(
        "initialize_indexed_variables_with_same_values",
        initialize_indexed_variables_with_same_values,
    )
    initialize_indexed_space_with_same_values = block_override(
        "initialize_indexed_space_with_same_values",
        initialize_indexed_space_with_same_values,
    )

    embed_confs = check_get([block_conf, kwargs, defaults], "embed_confs")
    embed_confs_factor = check_get(
        [block_conf, kwargs, defaults],
        "embed_confs_factor",
    )
    fac_mode = check_get([block_conf, kwargs, defaults], "fac_mode")
    emb_modulation_mode = check_get(
        [block_conf, kwargs, defaults],
        "emb_modulation_mode",
    )
    dropout = check_get([block_conf, kwargs, defaults], "dropout")
    out_zooms = check_get([block_conf, {'out_zooms':in_zooms}], "out_zooms")
    use_mask = check_get([block_conf, kwargs, defaults], "use_mask")
    n_head_channels = check_get([block_conf,kwargs,defaults], "n_head_channels")
    att_dim = check_get([block_conf,kwargs,defaults], "att_dim")
    att_dim_mixed = check_get([block_conf,kwargs,defaults], "att_dim_mixed")
    global_embedders = kwargs.get("global_embedders")

    # Select the correct block implementation based on the config type.
    if isinstance(block_conf, ConservativeLayerConfig):
        block = ConservativeLayer(
            in_zooms,
            first_feature_only=block_conf.first_channel_only,
            mean_strengths=block_conf.mean_strengths,
        )
        block.out_features = in_features

    elif isinstance(block_conf, ExpandFeaturesLayerConfig):
        block = ExpandFeaturesLayer(
            config=block_conf,
            in_zooms=in_zooms,
            in_features=in_features,
        )

    elif isinstance(block_conf, SelectFeaturesLayerConfig):
        block = SelectFeaturesLayer(
            config=block_conf,
            in_zooms=in_zooms,
            in_features=in_features,
        )

    elif isinstance(block_conf, ReencodeZoomsLayerConfig):
        block = ReencodeZoomsLayer(
            config=block_conf,
            in_zooms=in_zooms,
            in_features=in_features,
        )

    elif isinstance(block_conf, ZoomLevelTransformConfig):
        block = ZoomLevelTransformLayer(
            config=block_conf,
            in_zooms=in_zooms,
            in_features=in_features,
        )

    elif isinstance(block_conf, FieldSpaceOperatorConfig):
        stage_zooms = [int(zoom) for zoom in in_zooms]
        operator_in_zooms = block_conf.in_zooms
        if operator_in_zooms == -1:
            operator_in_zooms = stage_zooms
        else:
            operator_in_zooms = [int(zoom) for zoom in operator_in_zooms]

        feature_by_zoom = {
            zoom: int(n_features)
            for zoom, n_features in zip(stage_zooms, in_features)
        }
        missing_zooms = [
            zoom for zoom in operator_in_zooms if zoom not in feature_by_zoom
        ]
        if missing_zooms:
            raise ValueError(
                f"Operator in_zooms {missing_zooms} are not present in stage in_zooms"
            )
        operator_in_features = [
            feature_by_zoom[zoom] for zoom in operator_in_zooms
        ]
        operator_target_zooms = (
            operator_in_zooms
            if block_conf.target_zooms is None
            else [int(zoom) for zoom in block_conf.target_zooms]
        )
        missing_targets = [
            zoom for zoom in operator_target_zooms
            if zoom not in operator_in_zooms
        ]
        if missing_targets:
            raise ValueError(
                f"Operator target_zooms {missing_targets} are not present in in_zooms"
            )
        operator_out_zooms = (
            stage_zooms
            if block_conf.out_zooms is None
            else [int(zoom) for zoom in block_conf.out_zooms]
        )
        missing_outputs = [
            zoom for zoom in operator_out_zooms if zoom not in feature_by_zoom
        ]
        if missing_outputs:
            raise ValueError(
                f"Operator out_zooms {missing_outputs} are not present in stage in_zooms"
            )
        operator_dim = (
            int(att_dim)
            if block_conf.operator_dim is None
            else int(block_conf.operator_dim)
        )
        operator_dropout = (
            float(getattr(block_conf, "dropout"))
            if hasattr(block_conf, "dropout")
            else float(kwargs.get("dropout", defaults["dropout"]))
        )

        block = FieldSpaceOperatorModule(
            grid_layers=grid_layers,
            in_zooms=operator_in_zooms,
            out_zooms=operator_out_zooms,
            target_zooms=operator_target_zooms,
            in_features=operator_in_features,
            output_features=[feature_by_zoom[zoom] for zoom in operator_out_zooms],
            n_variables=n_variables,
            token_zoom=block_conf.token_zoom,
            operators=block_conf.operators,
            num_heads=block_conf.num_heads,
            sequence_zooms=block_conf.sequence_zooms,
            include_neighbors=block_conf.include_neighbors,
            ranks_in=block_conf.ranks_in,
            ranks_out=block_conf.ranks_out,
            constant_in_factor=block_conf.constant_in_factor,
            constant_out_factor=block_conf.constant_out_factor,
            include_variable_dependency=block_conf.include_variable_dependency,
            include_time_dependency=block_conf.include_time_dependency,
            include_space_dependency=block_conf.include_space_dependency,
            constant_variable_dependency=(
                block_conf.constant_variable_dependency
            ),
            constant_time_dependency=block_conf.constant_time_dependency,
            constant_space_dependency=block_conf.constant_space_dependency,
            ranks_variable=block_conf.ranks_variable,
            ranks_time=block_conf.ranks_time,
            ranks_space=block_conf.ranks_space,
            initializations=block_conf.initializations,
            share_factors_across_heads=block_conf.share_factors_across_heads,
            use_embedding_factor=block_conf.use_embedding_factor,
            operator_dim=operator_dim,
            n_times=block_conf.n_times,
            token_len_time=block_conf.token_len_time,
            token_overlap_space=block_conf.token_overlap_space,
            operator_output_overlap_space=(
                block_conf.operator_output_overlap_space
            ),
            latent_operator_mlp=block_conf.latent_operator_mlp,
            direct_operator_mlp=block_conf.direct_operator_mlp,
            multizoom_mode=block_conf.multizoom_mode,
            token_overlap_time=block_conf.token_overlap_time,
            token_overlap_mlp_time=block_conf.token_overlap_mlp_time,
            operator_projection_rank_time=(
                block_conf.operator_projection_rank_time
            ),
            operator_projection_rank_space=(
                block_conf.operator_projection_rank_space
            ),
            operator_projection_rank_features=(
                block_conf.operator_projection_rank_features
            ),
            operator_projection_rank_variables=(
                block_conf.operator_projection_rank_variables
            ),
            include_variable_dependency_operator_projection=(
                block_conf.include_variable_dependency_operator_projection
            ),
            use_embedding_factor_value_projection=(
                block_conf.use_embedding_factor_value_projection
            ),
            mlp_projection_rank_time=block_conf.mlp_projection_rank_time,
            mlp_projection_rank_space=block_conf.mlp_projection_rank_space,
            mlp_projection_rank_features=(
                block_conf.mlp_projection_rank_features
            ),
            mlp_projection_rank_variables=(
                block_conf.mlp_projection_rank_variables
            ),
            include_variable_dependency_mlp=(
                block_conf.include_variable_dependency_mlp
            ),
            use_embedding_factor_mlp=block_conf.use_embedding_factor_mlp,
            rank_embedding=block_conf.rank_embedding,
            mlp_factor=block_conf.mlp_factor,
            head_wise_layer_norm=block_conf.head_wise_layer_norm,
            variable_dependent_layer_norm=(
                block_conf.variable_dependent_layer_norm
            ),
            use_mlp_norm=block_conf.use_mlp_norm,
            update=block_conf.update,
            dropout=operator_dropout,
            checkpoint_operator_groups=block_conf.checkpoint_operator_groups,
            embed_confs=embed_confs,
            embed_confs_factor=embed_confs_factor,
            global_embedders=global_embedders,
            emb_modulation_mode=emb_modulation_mode,
            fac_mode=fac_mode,
        )

    elif isinstance(block_conf, FieldSpaceAttentionConfig):
        stage_zooms = [int(zoom) for zoom in in_zooms]
        attention_in_zooms = block_conf.in_zooms
        if attention_in_zooms is None:
            attention_in_zooms = block_conf.q_zooms
        if attention_in_zooms == -1:
            attention_in_zooms = stage_zooms
        else:
            attention_in_zooms = [int(zoom) for zoom in attention_in_zooms]

        feature_by_zoom = {
            zoom: n_features
            for zoom, n_features in zip(stage_zooms, in_features)
        }
        missing_zooms = [
            zoom for zoom in attention_in_zooms if zoom not in feature_by_zoom
        ]
        if missing_zooms:
            raise ValueError(
                f"Attention in_zooms {missing_zooms} are not present in stage in_zooms"
            )
        attention_in_features = [
            feature_by_zoom[zoom] for zoom in attention_in_zooms
        ]

        block = FieldSpaceAttentionModule(
                grid_layers,
                attention_in_zooms,
                out_zooms,
                in_features = attention_in_features,
                token_zoom = block_conf.token_zoom,
                q_zooms  = block_conf.q_zooms,
                kv_zooms = block_conf.kv_zooms,
                target_zooms = block_conf.target_zooms,
                use_mask = use_mask,
                att_dim = att_dim,
                att_dim_mixed = att_dim_mixed,
                n_variables = n_variables,
                            initialize_indexed_variables_with_same_values = initialize_indexed_variables_with_same_values,
                initialize_indexed_space_with_same_values = initialize_indexed_space_with_same_values,
                token_len_time = block_conf.token_len_time,
                token_overlap_space = block_conf.token_overlap_space,
                token_overlap_time = block_conf.token_overlap_time,
                token_overlap_mlp_time = block_conf.token_overlap_mlp_time,
                rank_variables = block_conf.rank_variables,
                rank_space = block_conf.rank_space,
                n_rank_space = block_conf.n_rank_space,
                rank_time = block_conf.rank_time,
                n_rank_time = block_conf.n_rank_time,
                rank_features = block_conf.rank_features,
                rank_embedding = block_conf.rank_embedding,
                n_times = block_conf.n_times,
                seq_len_zoom = block_conf.seq_len_zoom,
                seq_len_time =  block_conf.seq_len_time,
                seq_overlap_space = block_conf.seq_overlap_space,
                seq_overlap_time = block_conf.seq_overlap_time,
                with_var_att= block_conf.with_var_att,
                relative_biases=block_conf.relative_biases,
                update = block_conf.update,
                dropout = dropout,
                n_head_channels = n_head_channels,
                embed_confs = embed_confs,
                embed_confs_factor=embed_confs_factor,
                global_embedders = global_embedders,
                separate_mlp_norm = block_conf.separate_mlp_norm,
                mlp_residual_from_attention = block_conf.mlp_residual_from_attention,
                use_indexed_emb_layer = block_conf.use_indexed_emb_layer,
                use_indexed_layer_norm = block_conf.use_indexed_layer_norm,
                use_indexed_qkv = block_conf.use_indexed_qkv,
                use_indexed_mlp = block_conf.use_indexed_mlp,
                use_ranks_emb_layer = block_conf.use_ranks_emb_layer,
                use_ranks_qkv = block_conf.use_ranks_qkv,
                use_ranks_mlp = block_conf.use_ranks_mlp,
                use_indexed_att_gammas = block_conf.use_indexed_att_gammas,
                use_indexed_mlp_gammas = block_conf.use_indexed_mlp_gammas,
                block_type = block_conf.block_type,
                fac_mode=fac_mode,
                emb_modulation_mode=emb_modulation_mode)
        block.out_features = in_features

    elif isinstance(block_conf, MultiZoomHealpixConvConfig):
        block = MultiZoomHealpixConvBase(
            x_zooms=in_zooms,
            in_zooms=block_conf.in_zooms,
            target_zooms=block_conf.target_zooms,
            out_zooms=check_get([block_conf, {"out_zooms": block_conf.target_zooms}], "out_zooms"),
            in_features=in_features,
            target_features=check_get([block_conf, {"target_features": in_features}], "target_features"),
            share_weights=check_get([block_conf, {"share_weights": False}], "share_weights"),
            n_variables=n_variables,
            rank_space=check_get([block_conf, {"rank_space": None}], "rank_space"),
            rank_time=check_get([block_conf, {"rank_time": None}], "rank_time"),
            fac_mode=fac_mode,
            grid_layers=grid_layers,
            use_neighborhood=check_get([block_conf, {"use_neighborhood": True}], "use_neighborhood"),
            norm=check_get([block_conf, {"norm": "group"}], "norm"),
            act=check_get([block_conf, {"act": "silu"}], "act"),
            residual=check_get([block_conf, {"residual": True}], "residual"),
            num_groups=check_get([block_conf, {"num_groups": 8}], "num_groups"),
            eps=check_get([block_conf, {"eps": 1e-5}], "eps"),
        )

    elif isinstance(block_conf, FieldSpaceLayerConfig):
        block = FieldSpaceLayerModule(
                grid_layers,
                in_zooms,
                block_conf.in_zooms,
                block_conf.target_zooms,
                block_conf.field_zoom,
                out_zooms=block_conf.out_zooms or block_conf.target_zooms,
                n_variables=n_variables,
                n_variables_out=block_conf.n_variables_out,
                initialize_indexed_variables_with_same_values=initialize_indexed_variables_with_same_values,
                initialize_indexed_space_with_same_values=initialize_indexed_space_with_same_values,
                in_features=in_features,
                target_features=check_get([block_conf,{"target_features": in_features}], "target_features"),
                mult = block_conf.mult,
                hidden_dim = block_conf.hidden_dim,
                in_token_len_time = block_conf.in_token_len_time,
                out_token_len_time = block_conf.out_token_len_time,
                token_overlap_space = block_conf.token_overlap_space,
                token_overlap_time = block_conf.token_overlap_time,
                rank_space = block_conf.rank_space,
                rank_time = block_conf.rank_time,
                rank_variables = block_conf.rank_variables,
                rank_embedding = block_conf.rank_embedding,
                n_times = block_conf.n_times,
                n_rank_space = block_conf.n_rank_space,
                n_rank_time = block_conf.n_rank_time,
                update = check_get([block_conf, {"update": None}], "update"),
                residual = check_get([block_conf, {"residual": None}], "residual"),
                residual_gamma = check_get([block_conf, {"residual_gamma": None}], "residual_gamma"),
                type= block_conf.type,
                hidden_dim_mixed=block_conf.hidden_dim_mixed,
                use_indexed_input=block_conf.use_indexed_input,
                use_indexed_output=block_conf.use_indexed_output,
                use_indexed_mlp=block_conf.use_indexed_mlp,
                embed_confs=embed_confs,
                embed_confs_factor=embed_confs_factor,
                global_embedders=global_embedders,
                emb_modulation_mode=emb_modulation_mode,
                layer_norm=block_conf.layer_norm,
                use_indexed_emb_layer=block_conf.use_indexed_emb_layer,
                use_indexed_layer_norm=block_conf.use_indexed_layer_norm,
                use_ranks_emb_layer=block_conf.use_ranks_emb_layer,
                block_type=block_conf.block_type,
                fac_mode=fac_mode)

    # Let stack builders propagate the resolved layout when a block does not
    # explicitly transform it via n_variables_out.
    block.n_variables = n_variables
    return block

class MG_base_model(nn.Module):
    """
    Base class for multi-grid models with shared grid layers.
    """

    def __init__(
        self,
        mgrids: Sequence[Mapping[str, Any]],
    ) -> None:
        """
        Initialize grid layers for each zoom level in the multi-grid configuration.

        :param mgrids: List of grid dictionaries containing adjacency and coordinate data.
        :return: None.
        """
        super().__init__()

        # Create grid layers for each unique global level
        zooms = []
        self.grid_layers: nn.ModuleDict = nn.ModuleDict()
        for zoom, mgrid in enumerate(mgrids):
            self.grid_layers[str(int(zoom))] = GridLayer(zoom, mgrid['adjc'], mgrid['adjc_mask'], mgrid['coords'], coord_system='polar')
            zooms.append(zoom)

        self.register_buffer('zooms', torch.tensor(zooms), persistent=False)
        self.zoom_max: int = int(self.zooms[-1])

        self.grid_layer_max: GridLayer = self.grid_layers[str(int(self.zooms[-1]))]
