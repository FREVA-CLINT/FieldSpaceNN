from typing import Any, Dict, Tuple

import torch

import lightning.pytorch as pl


class LightningProbabilisticModel(pl.LightningModule):
    """
    LightningModule mixin that expands batches for probabilistic sampling.
    """

    def __init__(self, n_samples: int = 1, max_batchsize: int = -1) -> None:
        """
        Initialize the probabilistic wrapper.

        :param n_samples: Number of samples per input in prediction.
        :param max_batchsize: Maximum expanded batch size per chunk (-1 for no limit).
        :return: None.
        """
        super().__init__()
        self.n_samples: int = n_samples
        self.max_batchsize: int = max_batchsize

    def predict_step(
        self,
        batch: Tuple[Any, Any, Any, Any, Dict[int, torch.Tensor]],
        batch_index: int,
    ) -> Dict[str, Any]:
        """
        Expand the batch for probabilistic sampling and call the model-specific prediction.

        :param batch: Tuple ``(source, target, masks, emb, patch_index_zooms)``
            with tensors shaped ``(b, v, t, n, f)`` per zoom.
        :param batch_index: Index of the current batch.
        :return: Dictionary with output groups and masks.
        """
        source, target, masks, emb, patches = batch
        if not target:
            return {"output": target, "mask": masks}
        batch_size = next(iter(target.values())).shape[0]
        total_samples = batch_size * self.n_samples

        def repeat_fields(fields):
            return {zoom: value.repeat_interleave(self.n_samples, dim=0) for zoom, value in fields.items()}

        source_rep, target_rep = repeat_fields(source), repeat_fields(target)
        masks_rep, patches_rep = repeat_fields(masks or {}), repeat_fields(patches)

        def _normalize_emb_key(key: Any) -> Any:
            try:
                return int(key)
            except (TypeError, ValueError):
                return key

        def _map_variable_name_columns(
            value: Any,
            *,
            expected_length: int,
            transform: Any,
        ) -> Any:
            """Transform batch-aligned, variable-major collated name columns."""
            if not isinstance(value, (list, tuple)):
                return value

            transformed_columns = []
            for names in value:
                # A string denotes one shared variable name, not a batch axis.
                if isinstance(names, str):
                    transformed_columns.append(names)
                    continue
                if not isinstance(names, (list, tuple)):
                    transformed_columns.append(names)
                    continue
                if len(names) != expected_length:
                    raise ValueError(
                        "Collated variable_names_sampled columns must match the "
                        f"prediction batch size. Expected {expected_length}, "
                        f"got {len(names)}."
                    )
                transformed_names = transform(names)
                transformed_columns.append(
                    tuple(transformed_names)
                    if isinstance(names, tuple)
                    else list(transformed_names)
                )

            return (
                tuple(transformed_columns)
                if isinstance(value, tuple)
                else transformed_columns
            )

        def _repeat_variable_names(value: Any) -> Any:
            return _map_variable_name_columns(
                value,
                expected_length=batch_size,
                transform=lambda names: [
                    name
                    for name in names
                    for _ in range(self.n_samples)
                ],
            )

        def _slice_variable_names(value: Any, start: int, end: int) -> Any:
            return _map_variable_name_columns(
                value,
                expected_length=total_samples,
                transform=lambda names: names[start:end],
            )

        def _repeat_emb_value(value: Any, key: Any = None) -> Any:
            if key == "variable_names_sampled":
                return _repeat_variable_names(value)
            if isinstance(value, torch.Tensor):
                if value.ndim > 0 and value.shape[0] == batch_size:
                    return value.repeat_interleave(self.n_samples, dim=0)
                return value
            if isinstance(value, dict):
                return {
                    _normalize_emb_key(k): _repeat_emb_value(v, key=k)
                    for k, v in value.items()
                }
            return value

        def _slice_emb_value(
            value: Any,
            start: int,
            end: int,
            key: Any = None,
        ) -> Any:
            if key == "variable_names_sampled":
                return _slice_variable_names(value, start, end)
            if isinstance(value, torch.Tensor):
                if value.ndim > 0 and value.shape[0] == total_samples:
                    return value[start:end]
                return value
            if isinstance(value, dict):
                return {
                    _normalize_emb_key(k): _slice_emb_value(
                        v, start, end, key=k
                    )
                    for k, v in value.items()
                }
            return value

        emb_rep = {key: _repeat_emb_value(value, key=key) for key, value in (emb or {}).items()}

        chunks = []
        chunk_size = total_samples if self.max_batchsize == -1 else self.max_batchsize
        for start in range(0, total_samples, chunk_size):
            end = min(start + chunk_size, total_samples)
            def fields_slice(fields):
                return {zoom: value[start:end] for zoom, value in fields.items()}
            emb_chunk = {key: _slice_emb_value(value, start, end, key=key) for key, value in emb_rep.items()}
            chunks.append(self._predict_step(
                fields_slice(source_rep), fields_slice(target_rep),
                fields_slice(patches_rep), fields_slice(masks_rep), emb_chunk,
            ))

        output = {
            zoom: torch.cat([chunk[zoom] for chunk in chunks], dim=0).unflatten(
                0, (batch_size, self.n_samples)
            )
            for zoom in chunks[0]
        }
        return {"output": output, "mask": masks}
