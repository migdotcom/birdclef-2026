"""
Classification head (Equation 10).

g(z) → s ∈ ℝ^K

Maps fused embedding to K logits. No sigmoid here — the loss functions
handle the sigmoid via binary_cross_entropy_with_logits for numerical stability.
"""

import torch.nn as nn


class ClassifierHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z):
        return self.head(z)  # raw logits
