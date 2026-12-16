import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, List

import lightning.pytorch as pl
import torch
import torch.nn as nn
from lightning.pytorch.utilities import rank_zero_only
from ...modules.grids.grid_utils import decode_zooms
from ...utils.losses import MGMultiLoss, ReluPressureLevelScaler
from ...utils.schedulers import CosineWarmupScheduler
from ...utils.helpers import merge_sampling_dicts


class LightningMGModel(pl.LightningModule):
    def __init__(
        self,
        model: Any,
        lr_groups: Mapping[str, Mapping[str, Any]],
        lambda_loss_dict: Mapping[str, Any],
        data_variables: Optional[Mapping[str, Any]] = None,
        weight_decay: float = 0.0,
    ) -> None:
        """
        Initialize the Lightning wrapper for multi-grid transformer models.

        :param model: Multi-grid model instance.
        :param lr_groups: Optimizer parameter-group configuration, including optional
            per-group optimizer settings such as ``weight_decay`` and match rules
            for module classes or module names.
        :param lambda_loss_dict: Loss weighting dictionary. Set ``masked_loss`` to
            compute non-neighborhood losses only at masked datapoints.
        :param weight_decay: Fallback weight decay for groups that do not define one.
        :return: None.
        """
        
        super().__init__()

        self.model: Any = model
        self.lr_groups: Mapping[str, Mapping[str, Any]] = lr_groups  
        self.weight_decay: float = weight_decay
        self.loss_aggregation: str = str(lambda_loss_dict.get("aggregation", "mean")).lower()
        self.normalize_lambdas: bool = bool(lambda_loss_dict.get("normalize_lambdas", False))
        self.masked_loss: bool = bool(lambda_loss_dict.get("masked_loss", False))
        if self.loss_aggregation not in {"mean", "sum"}:
            raise ValueError(f"Unsupported loss aggregation '{self.loss_aggregation}'. Use 'mean' or 'sum'.")
        depth_loss_scaler_cfg = self._extract_depth_loss_scaler_config(lambda_loss_dict)
        self.depth_loss_scaler = ReluPressureLevelScaler(**depth_loss_scaler_cfg)
        fields = (data_variables or {}).get("fields", {})
        self.variable_weights = {
            name: float(config.get("loss_lambda", 1.0))
            for name, config in fields.items()
            if isinstance(config, Mapping)
        } if isinstance(fields, Mapping) else {}
        
        self.save_hyperparameters(ignore=['model', 'deterministic_model'])

        zooms_loss_dict = lambda_loss_dict.get("zooms",{})
        self.loss_zooms: MGMultiLoss = MGMultiLoss(
            zooms_loss_dict,
            grid_layers=model.grid_layers,
            normalize_lambdas=self.normalize_lambdas,
            masked_loss=self.masked_loss,
        )

        comp_loss_dict = lambda_loss_dict.get("composed",{})
        self.loss_composed: MGMultiLoss = MGMultiLoss(
            comp_loss_dict,
            grid_layers=model.grid_layers,
            normalize_lambdas=self.normalize_lambdas,
            masked_loss=self.masked_loss,
        )

    @staticmethod
    def _dataset_applies_diff(dataset: Any) -> bool:
        """Return whether a dataset encodes finer zooms as residuals."""
        seen = set()
        while dataset is not None and id(dataset) not in seen:
            seen.add(id(dataset))
            if hasattr(dataset, "apply_diff"):
                return bool(dataset.apply_diff)
            dataset = getattr(dataset, "dataset", None)
        return True

    @staticmethod
    def _extract_depth_loss_scaler_config(
        lambda_loss_dict: Mapping[str, Any],
    ) -> Dict[str, float]:
        depth_loss_scaler = lambda_loss_dict.get("depth_loss_scaler", {})
        if not depth_loss_scaler:
            return {"minimum": 0.2, "slope": 0.001}

        if not isinstance(depth_loss_scaler, Mapping):
            raise ValueError(
                "`lambda_loss_dict.depth_loss_scaler` must be a mapping when provided."
            )

        minimum = float(depth_loss_scaler.get("minimum", 0.2))
        slope = float(depth_loss_scaler.get("slope", 0.001))
        return {"minimum": minimum, "slope": slope}

    def _variable_weights(self, reference: torch.Tensor, emb: Mapping[str, Any]) -> torch.Tensor:
        names = emb.get("variable_names_sampled")
        levels = emb.get("pressure_levels")
        if not names or len(names) != reference.shape[1]:
            return reference.new_ones(reference.shape[1])

        if isinstance(names[0], str):
            weights = reference.new_tensor([self.variable_weights.get(name, 1.0) for name in names])
        else:
            weights = reference.new_tensor([
                [self.variable_weights.get(name, 1.0) for name in channel_names]
                for channel_names in names
            ]).transpose(0, 1)
        if levels is not None:
            levels = levels.to(reference)
            weights = weights * torch.where(
                levels.isfinite(), self.depth_loss_scaler(levels), 1.0
            )
        return weights

    def forward(
        self,
        x_zooms: Dict[int, torch.Tensor],
        mask_zooms: Optional[Dict[int, torch.Tensor]] = None,
        emb: Optional[Dict[str, Any]] = None,
        sample_configs: Optional[Mapping[int, Dict[str, Any]]] = None,
        out_zoom: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[int, torch.Tensor]:
        return self.model(
            x_zooms, mask_zooms=mask_zooms, emb=emb, sample_configs=sample_configs,
            out_zoom=out_zoom, **kwargs,
        )

    def get_losses(
        self,
        source: Dict[int, torch.Tensor],
        target: Dict[int, torch.Tensor],
        sample_configs: Mapping[int, Dict[str, Any]],
        sample_configs_target: Optional[Mapping[int, Dict[str, Any]]] = None,
        mask_zooms: Optional[Dict[int, torch.Tensor]] = None,
        emb: Optional[Dict[str, Any]] = None,
        prefix: str = "",
    ):
        output = self(source, mask_zooms=mask_zooms, emb=emb, sample_configs=sample_configs)
        return self._compute_losses_from_output(
            output, target, sample_configs_target or sample_configs, mask_zooms, emb, prefix,
        )

    def _compute_losses_from_output(
        self,
        output: Dict[int, torch.Tensor],
        target: Dict[int, torch.Tensor],
        sample_configs: Mapping[int, Dict[str, Any]],
        mask_zooms: Optional[Dict[int, torch.Tensor]],
        emb: Optional[Dict[str, Any]],
        prefix: str,
    ):
        reference = next(iter(target.values()))
        emb = emb or {}
        weight_map = self._variable_weights(reference, emb)
        normalizer = reference.shape[1] if self.loss_aggregation == "mean" else 1
        loss, metrics = self.loss_zooms(
            output, target, mask=mask_zooms, sample_configs=sample_configs,
            prefix=f"{prefix}/", emb=emb, variable_weight_map=weight_map, normalizer=normalizer,
        )
        if self.loss_composed.has_elements:
            max_zoom = max(target)
            composed_loss, composed_metrics = self.loss_composed(
                decode_zooms(output, sample_configs, max_zoom),
                decode_zooms(target, sample_configs, max_zoom),
                mask=decode_zooms(mask_zooms, sample_configs, max_zoom) if mask_zooms else None,
                sample_configs=sample_configs, prefix=f"{prefix}/composed_", emb=emb,
                variable_weight_map=weight_map, normalizer=normalizer,
            )
            loss = loss + composed_loss
            metrics.update(composed_metrics)
        return loss, metrics, output

    def _step(self, batch, batch_idx: int, stage: str) -> torch.Tensor:
        dataset = getattr(self.trainer.datamodule, f"dataset_{stage}")
        source, target, masks, emb, patches = batch
        source_cfg = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        target_cfg = merge_sampling_dicts(dataset.sampling_zooms_target, patches)
        loss, metrics, output = self.get_losses(
            source, target, source_cfg, target_cfg, mask_zooms=masks, emb=emb, prefix=stage,
        )
        self.log_dict({f"{'validate' if stage == 'val' else stage}/total_loss": loss.item()}, prog_bar=True)
        self.log_dict(metrics, logger=True)
        if stage == "val" and batch_idx == 0 and rank_zero_only.rank == 0 and output:
            self.logger.log_tensor_plot(
                plot_types=["healpix_plot_zooms_var"], input=source, output=output, gt=target,
                mask=masks, sample_configs=source_cfg, emb=emb, plot_name=f"epoch_{self.current_epoch}",
            )
            if self._dataset_applies_diff(dataset):
                zoom = max(target)
                self.logger.log_tensor_plot(
                    plot_types=["healpix_plot_zooms_var"],
                    input=decode_zooms(source, source_cfg, zoom),
                    output=decode_zooms(output, target_cfg, zoom),
                    gt=decode_zooms(target, target_cfg, zoom),
                    mask={zoom: masks[zoom]} if zoom in masks else None,
                    sample_configs=source_cfg, emb=emb, plot_name=f"epoch_{self.current_epoch}_combined",
                )
        return loss

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, batch_idx, "val")

    def predict_step(self, batch, batch_idx: int) -> Dict[str, Any]:
        dataset = self.trainer.predict_dataloaders.dataset
        source, target, masks, emb, patches = batch
        configs = merge_sampling_dicts(dataset.sampling_zooms_collate or dataset.sampling_zooms, patches)
        output = self(source, mask_zooms=masks, emb=emb, sample_configs=configs, out_zoom=max(target))
        return {"output": output, "mask": masks}

    def prepare_missing_zooms(
        self,
        x_zooms: Dict[int, torch.Tensor],
        sample_configs: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[str, Any]]]:
        from .mg_base_model import create_missing_zooms

        fields, _, _, configs = create_missing_zooms(
            x_zooms, self.model.in_zooms, sample_configs=sample_configs,
        )
        return fields, configs

    def configure_optimizers(self):
        """
        Build optimizer and cosine warmup scheduler.

        :return: Optimizer and scheduler configuration for Lightning.
        """
        if "default" not in self.lr_groups:
            raise ValueError("`lr_groups` must define a `default` group for unmatched parameters.")

        grouped_params = {group_name: [] for group_name in self.lr_groups}

        modules_by_path = dict(self.named_modules())

        def _normalize_match_keys(match_keys: Any) -> List[str]:
            if match_keys is None:
                return []
            if isinstance(match_keys, str):
                return [match_keys]
            return [str(match_key) for match_key in match_keys]

        def matches_group(
            module: nn.Module,
            module_path: str,
            parameter_name: str,
            group_name: str,
            group_cfg: Mapping[str, Any],
        ) -> bool:
            class_match_keys = _normalize_match_keys(group_cfg.get("matches", [group_name]))
            module_name_match_keys = _normalize_match_keys(group_cfg.get("module_name_matches"))
            parameter_name_match_keys = _normalize_match_keys(group_cfg.get("parameter_name_matches"))

            module_class_name = module.__class__.__name__
            class_match = any(match_key in module_class_name for match_key in class_match_keys)
            module_name_match = any(
                match_key == module_path.split(".")[-1] or match_key in module_path
                for match_key in module_name_match_keys
            )
            parameter_name_match = any(
                match_key == parameter_name.split(".")[-1] or match_key in parameter_name
                for match_key in parameter_name_match_keys
            )

            return class_match or module_name_match or parameter_name_match

        def get_group_name(parameter_name: str) -> str:
            module_path = parameter_name.rsplit(".", 1)[0] if "." in parameter_name else ""
            candidate_paths = [module_path]

            while candidate_paths[-1]:
                parent_path = candidate_paths[-1].rsplit(".", 1)[0] if "." in candidate_paths[-1] else ""
                candidate_paths.append(parent_path)

            for candidate_path in candidate_paths:
                module = modules_by_path[candidate_path]
                for group_name, group_cfg in self.lr_groups.items():
                    if matches_group(module, candidate_path, parameter_name, group_name, group_cfg):
                        return group_name

            return "default"

        for parameter_name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            grouped_params[get_group_name(parameter_name)].append(parameter)

        param_groups = []
        for group_name, group_cfg in self.lr_groups.items():
            group_options = {
                k: v
                for k, v in group_cfg.items()
                if k not in {"matches", "module_name_matches", "parameter_name_matches", "lr"}
            }
            group_options.setdefault("weight_decay", self.weight_decay)
            param_groups.append({
                "params": grouped_params[group_name],
                "lr": group_cfg["lr"],
                "name": group_name,
                **group_options,
            })

        optimizer = torch.optim.AdamW(param_groups)

        scheduler = CosineWarmupScheduler(
            optimizer=optimizer,
            max_iters=self.trainer.max_steps,
            iter_start=0
        )
        
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]
    
    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Hook executed before optimizer step (kept for debugging).

        :param optimizer: Optimizer instance about to step.
        :return: None.
        """
        #for debug only
        pass
        # Check for parameters with no gradients before optimizer.step()
       # print("Checking for parameters with None gradients before optimizer step:")
   #     for name, param in self.named_parameters():
   #         if param.grad is None:
   #             print(f"Parameter with no gradient: {name}")
