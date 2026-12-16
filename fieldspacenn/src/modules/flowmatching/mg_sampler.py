from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

from .mg_flow_matching import MGFlowMatching


class EulerFlowSampler:
    """
    Deterministic Euler sampler for continuous flow-matching models.
    """

    def __init__(self, flow_matching: MGFlowMatching) -> None:
        """
        Initialize the sampler.

        :param flow_matching: Flow-matching process helper.
        :return: None.
        """
        self.flow_matching: MGFlowMatching = flow_matching

    @staticmethod
    def _known_mask(mask: torch.Tensor) -> torch.Tensor:
        if mask.dtype == torch.bool:
            return ~mask
        return mask <= 0

    def _apply_known_values(self, sample, fields, masks):
        return {
            zoom: torch.where(self._known_mask(masks[zoom]), fields[zoom], value)
            if masks and zoom in masks and zoom in fields else value
            for zoom, value in sample.items()
        }

    def sample_loop(self, model, fields, state=None, **kwargs):
        sampled = state if state is not None else {}
        for event in self.sample_loop_progressive(model, fields, state=state, **kwargs):
            sampled = event["sample"]
        return sampled

    def sample_loop_progressive(
        self, model, fields, state=None, mask_zooms=None, emb=None, sample_configs=None,
        time_range=(0.0, 1.0), n_steps=50, progress=False, conditioning=None, **model_kwargs,
    ):
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        start, end = map(float, time_range)
        if not 0 <= start <= end <= 1:
            raise ValueError("time_range must satisfy 0 <= start <= end <= 1")
        if not fields:
            return
        if state is None:
            state = (
                self.flow_matching.generate_field_noise(fields, emb)
                if conditioning is None else
                self.flow_matching.generate_field_noise(fields, emb, spatial_scales=conditioning.get("s"))
            )
        state = self.flow_matching.project_residuals(self._apply_known_values(state, fields, mask_zooms))
        reference = next(iter(state.values()))
        times = torch.linspace(start, end, n_steps + 1, device=reference.device)
        indices = range(n_steps)
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)
        for index in indices:
            time = times[index].to(reference).expand(reference.shape[0])
            dt = times[index + 1] - times[index]
            with torch.no_grad():
                velocity = self.flow_matching.model_velocity(
                    model, state, time, mask_zooms=mask_zooms, emb=emb, conditioning=conditioning,
                    sample_configs=sample_configs, **model_kwargs,
                )
                sampled = {zoom: value + dt.to(value) * velocity[zoom] for zoom, value in state.items()}
                state = self.flow_matching.project_residuals(
                    self._apply_known_values(sampled, fields, mask_zooms)
                )
            yield {"sample": state, "velocity": velocity, "time": time}
