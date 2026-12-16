import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


class LogVarianceTransform(nn.Module):
    """Transform the variance channel with one pair of bounds shared across the output."""

    def __init__(
        self,
        mode: str,
        min_log_variance: float | None = None,
        max_log_variance: float | None = None,
    ) -> None:
        super().__init__()
        defaults = {"clamp": (-30.0, 20.0), "softplus": (-10.0, 0.5)}
        if mode not in defaults:
            raise ValueError(f"Unknown log-variance transform {mode!r}. Expected 'clamp' or 'softplus'.")
        self.mode = mode
        default_min, default_max = defaults[mode]
        lower = default_min if min_log_variance is None else float(min_log_variance)
        upper = default_max if max_log_variance is None else float(max_log_variance)
        width = upper - lower
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Log-variance bounds must be finite and strictly increasing.")

        if mode == "clamp":
            self.min_log_variance = lower
            self.max_log_variance = upper
        else:
            self.min_log_variance = nn.Parameter(torch.tensor(lower))
            # Initialize the unconstrained width so Softplus recovers the requested gap.
            raw_width = width + math.log(-math.expm1(-width))
            self.raw_width = nn.Parameter(torch.tensor(raw_width))

    def forward(self, prediction: torch.Tensor) -> torch.Tensor:
        mean, log_variance = split_mean_and_log_variance(prediction)
        if self.mode == "clamp":
            log_variance = log_variance.clamp(self.min_log_variance, self.max_log_variance)
        else:
            lower = self.min_log_variance
            upper = lower + F.softplus(self.raw_width)
            log_variance = upper - F.softplus(upper - log_variance)
            log_variance = lower + F.softplus(log_variance - lower)
        return torch.stack((mean, log_variance), dim=-1)


def split_mean_and_log_variance(
    prediction: torch.Tensor,
    channel_dim: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return mean and log variance from a two-channel prediction."""
    if prediction.shape[channel_dim] != 2:
        raise ValueError(
            "A mean/log-variance prediction must have exactly two channels, "
            f"got shape {tuple(prediction.shape)} at dimension {channel_dim}."
        )
    return prediction.unbind(dim=channel_dim)


def split_mean_and_error_scale(
    prediction: torch.Tensor,
    channel_dim: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return mean and standard deviation while retaining the channel axis."""
    mean, log_variance = split_mean_and_log_variance(prediction, channel_dim)
    sigma = torch.exp(0.5 * log_variance)
    return mean.unsqueeze(channel_dim), sigma.unsqueeze(channel_dim)
