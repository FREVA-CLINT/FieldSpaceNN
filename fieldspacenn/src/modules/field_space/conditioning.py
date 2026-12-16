"""Learned conditioning terms for field-space attention."""

import torch
import torch.nn as nn


class VariableRelativeBias(nn.Module):
    """Per-head attention bias for ordered query/key variable pairs."""

    def __init__(self, n_variables: int, n_heads: int) -> None:
        super().__init__()
        if n_variables <= 0:
            raise ValueError("n_variables must be positive")
        if n_heads <= 0:
            raise ValueError("n_heads must be positive")

        self.n_variables = int(n_variables)
        self.n_heads = int(n_heads)
        self.lookup = nn.Embedding.from_pretrained(
            torch.zeros(self.n_variables**2, self.n_heads),
            freeze=False,
        )

    def forward(
        self,
        query_variable_ids: torch.Tensor,
        key_variable_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-head biases for shared or batch-specific variable IDs."""
        pair_ids = (
            query_variable_ids.unsqueeze(-1) * self.n_variables
            + key_variable_ids.unsqueeze(-2)
        )
        return self.lookup(pair_ids).movedim(-1, -3)
