"""
BirdModel — top-level model wiring (Equations 2-3, 9-10).

Accepts a list of branches. Works with 1 branch today, N branches tomorrow.
"""

import torch
import torch.nn as nn

from src.config import CFG
from src.models.fusion import build_fusion
from src.models.classifier import ClassifierHead


class BirdModel(nn.Module):
    def __init__(self, branches: list[nn.Module], cfg: CFG):
        super().__init__()
        self.branches = nn.ModuleList(branches)

        embed_dims = [b.embed_dim for b in branches]
        self.fusion, fused_dim = build_fusion(
            embed_dims, dropout=cfg.model.head_dropout
        )
        self.head = ClassifierHead(
            input_dim=fused_dim,
            num_classes=cfg.label.K,
            hidden_dim=cfg.model.head_hidden,
            dropout=cfg.model.head_dropout,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, num_samples) raw audio

        Returns:
            logits: (B, K) raw scores, pre-sigmoid
        """
        embeddings = [branch(waveform) for branch in self.branches]
        z = torch.cat(embeddings, dim=-1)  # (B, sum(embed_dims))
        z = self.fusion(z)                  # (B, fused_dim)
        return self.head(z)                 # (B, K)

    def predict(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convenience: returns probabilities (sigmoid applied)."""
        return torch.sigmoid(self.forward(waveform))
