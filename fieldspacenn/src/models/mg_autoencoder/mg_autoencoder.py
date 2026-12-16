from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from ..mg_transformer.mg_base_model import MG_base_model, create_encoder_decoder_block, create_missing_zooms
from ..mg_transformer.mg_transformer import BlockExecutionStage
from ..mg_transformer.block_wrap_operations import (
    BlockWrapConfig,
    BlockWrapContext,
    create_block_wrap_operation,
)
from ...modules.field_space.field_space_base import DiffDecoder

class MG_AutoEncoder(MG_base_model):
    """
    Multi-grid autoencoder composed of configurable encoder and decoder blocks.
    """

    def __init__(
        self,
        mgrids: Any,
        in_zooms: Sequence[int],
        encoder_block_configs: Mapping[str, Any],
        decoder_block_configs: Mapping[str, Any],
        in_features: int = 1,
        out_features: int = 1,
        n_variables: int = 1,
        **kwargs: Any,
    ) -> None:
        """
        Initialize a multi-grid autoencoder with configurable encoder/decoder blocks.

        :param mgrids: Multi-grid configuration used by the base model.
        :param in_zooms: Input zoom levels used by the model.
        :param encoder_block_configs: Mapping of encoder block configurations.
        :param decoder_block_configs: Mapping of decoder block configurations.
        :param in_features: Number of input features per variable.
        :param out_features: Number of output features per variable.
        :param n_variables: Number of variable channels.
        :param kwargs: Additional arguments forwarded to block factories.
        :return: None.
        """
        super().__init__(mgrids)
        self.max_zoom: int = max(in_zooms)
        self.in_zooms: Sequence[int] = in_zooms

        self.in_features: int = in_features 


        self.out_features: int = out_features
        self.n_variables = n_variables

        in_features = [in_features] * len(in_zooms)
        self.encoder_blocks, in_zooms, in_features = self._build_block_stack(
            encoder_block_configs,
            in_zooms,
            in_features,
            self.n_variables,
            kwargs,
        )

        self.bottleneck_zooms: Sequence[int] = in_zooms

        self.decoder_blocks, in_zooms, in_features = self._build_block_stack(
            decoder_block_configs,
            in_zooms,
            in_features,
            self.n_variables,
            kwargs,
        )

        self.decoder: DiffDecoder = DiffDecoder()

    def _build_block_stack(self, configs, in_zooms, in_features, n_variables, kwargs):
        modules = nn.ModuleDict()
        in_zooms, in_features = list(in_zooms), list(in_features)

        def build_block(conf):
            nonlocal in_zooms, in_features, n_variables
            block = create_encoder_decoder_block(
                conf, in_zooms, in_features, n_variables, self.grid_layers, **kwargs
            )
            in_zooms, in_features = list(block.out_zooms), list(block.out_features)
            n_variables = getattr(block, "n_variables_out", block.n_variables)
            return block

        for name, conf in configs.items():
            if isinstance(conf, BlockWrapConfig):
                stage_in_zooms = conf.get_stage_input_zooms(in_zooms)
                stage_in_features = conf.get_stage_input_features(
                    current_in_zooms=in_zooms, current_in_features=in_features
                )
                in_zooms, in_features = stage_in_zooms, stage_in_features
                stage_blocks = nn.ModuleDict({
                    key: build_block(block_conf)
                    for key, block_conf in (getattr(conf, "block_configs", None) or {}).items()
                })
                in_zooms, in_features = conf.get_stage_output_layout(
                    stage_in_zooms=stage_in_zooms, stage_in_features=stage_in_features,
                    stage_out_zooms=in_zooms, stage_out_features=in_features,
                )
                modules[name] = BlockExecutionStage(
                    wrap_operations=nn.ModuleDict({name: conf.build(grid_layers=self.grid_layers)}),
                    blocks=stage_blocks,
                )
            else:
                modules[name] = build_block(conf)
        self.n_variables = n_variables
        return modules, in_zooms, in_features

    @staticmethod
    def _run_block_stack(blocks, x_zooms, sample_configs, mask_zooms, emb):
        context = BlockWrapContext(
            mask_zooms={} if mask_zooms is None else mask_zooms,
            emb={} if emb is None else emb,
            sample_configs=sample_configs,
        )
        for block in blocks.values():
            if isinstance(block, BlockExecutionStage):
                x_zooms = block(x_zooms, context)
            else:
                x_zooms = block(
                    x_zooms, sample_configs=context.sample_configs,
                    mask_zooms=context.mask_zooms, emb=context.emb,
                )
        return x_zooms

    def ae_encode(self, x_zooms, sample_configs=None, mask_zooms=None, emb=None):
        return self._run_block_stack(
            self.encoder_blocks, x_zooms, sample_configs or {}, mask_zooms, emb,
        )

    def ae_decode(self, x_zooms, sample_configs=None, mask_zooms=None, emb=None, out_zoom=None):
        configs = sample_configs or {}
        fields = self._run_block_stack(self.decoder_blocks, x_zooms, configs, mask_zooms, emb)
        return self.decoder(fields, sample_configs=configs, out_zoom=out_zoom)

    def forward(self, x_zooms, sample_configs=None, mask_zooms=None, emb=None, out_zoom=None):
        fields, masks, embeddings, configs = create_missing_zooms(
            x_zooms, self.in_zooms, mask_zooms, emb, sample_configs,
        )
        encoded = self.ae_encode(fields, configs, masks, embeddings)
        return self.ae_decode(encoded, configs, masks, embeddings, out_zoom)
