from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from lightning.pytorch.utilities import rank_zero_only
from ..mg_transformer.pl_mg_probabilistic import LightningProbabilisticModel
from ...models.mg_transformer.pl_mg_model import LightningMGModel
from ...modules.grids.grid_utils import decode_zooms
from ...utils.helpers import merge_sampling_dicts


class LightningMGAutoEncoderModel(LightningMGModel, LightningProbabilisticModel):
    def __init__(
        self,
        model: Any,
        lr_groups: Mapping[str, Mapping[str, Any]],
        lambda_loss_dict: Dict[str, float],
        data_variables: Optional[Mapping[str, Any]] = None,
        kl_weight: float = 1e-6,
        weight_decay: float = 0.0,
        n_samples: int = 1,
        max_batchsize: int = -1,
        mode: str = "encode_decode",
    ) -> None:
        """
        Initialize the Lightning wrapper for the multi-grid autoencoder.

        :param model: Autoencoder model instance.
        :param lr_groups: Optimizer parameter-group configuration.
        :param lambda_loss_dict: Loss weighting dictionary.
        :param kl_weight: KL divergence weight for probabilistic losses.
        :param weight_decay: Weight decay applied in the optimizer.
        :param n_samples: Number of posterior samples for probabilistic inference.
        :param max_batchsize: Optional cap on batch size during prediction.
        :param mode: Inference mode ("encode_decode", "encode", "decode").
        :return: None.
        """
        super().__init__(
            model,  # Main VAE model
            lr_groups,
            lambda_loss_dict=lambda_loss_dict,
            data_variables=data_variables,
            weight_decay=weight_decay
        )

        self.kl_weight: float = kl_weight
        self.n_samples: int = n_samples
        self.max_batchsize: int = max_batchsize
        self.mode: str = mode

    
    def predict_step(self, batch, batch_idx: int):
        return LightningProbabilisticModel.predict_step(self, batch, batch_idx)

    def _predict_step(self, source, target, patches, masks, emb):
        dataset = self.trainer.predict_dataloaders.dataset
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        zoom = max(target or self.model.in_zooms)
        if self.mode == "encode_decode":
            return self(source, sample_configs=configs, mask_zooms=masks, emb=emb, out_zoom=zoom)
        if self.mode == "encode":
            from ..mg_transformer.mg_base_model import create_missing_zooms
            fields, masks, emb, configs = create_missing_zooms(source, self.model.in_zooms, masks, emb, configs)
            return self.model.ae_encode(fields, sample_configs=configs, mask_zooms=masks, emb=emb)
        if self.mode == "decode":
            return self.model.ae_decode(source, sample_configs=configs, mask_zooms=masks, emb=emb, out_zoom=zoom)
        raise ValueError(f"Unknown prediction mode {self.mode!r}")
