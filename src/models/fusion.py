"""
Fusion head (Equation 9).

With one branch: identity passthrough (no parameters).
With two branches: MLP that combines concatenated embeddings.
"""

import torch
import torch.nn as nn


class IdentityFusion(nn.Module):
    """Passthrough for single-branch setup."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class MLPFusion(nn.Module):
    """MLP fusion for multi-branch setup (Eq 9: z = φ(z_c, z_t)).

    Takes concatenated branch embeddings and projects to a shared dimension.
    """

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_fusion(embed_dims: list[int], dropout: float = 0.3) -> tuple[nn.Module, int]:
    """Factory: returns (fusion_module, output_dim).

    Single branch → IdentityFusion, dim unchanged.
    Multiple branches → MLPFusion, projects concatenated dims.
    """
    total_dim = sum(embed_dims)
    if len(embed_dims) == 1:
        return IdentityFusion(), total_dim
    # Output dim = largest single branch dim (keeps things proportional)
    output_dim = max(embed_dims)
    return MLPFusion(total_dim, output_dim, dropout=dropout), output_dim
