"""
Masked weighted clip BCE loss (Equation 16).

L_i^clip = -Σ_j  m_ij * a_ij * [t_ij log(ŷ_ij) + (1-t_ij) log(1-ŷ_ij)]

Only known-positive and confirmed-negative entries contribute.
Soundscape-only taxa and unlabeled classes are masked out.
"""

import torch
import torch.nn.functional as F


def clip_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute masked weighted BCE for a batch of clips.

    Args:
        logits: (B, K) raw model output, pre-sigmoid
        target: (B, K) binary targets
        mask:   (B, K) binary mask (1 = contributes to loss)
        weight: (B, K) reliability weights

    Returns:
        Scalar mean loss over the batch.
    """
    # BCE with logits is numerically stable
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )  # (B, K)

    # Apply mask and reliability weight
    weighted = bce * mask * weight  # (B, K)

    # Mean over active entries per example, then mean over batch
    # Avoid division by zero for examples with no active entries
    active_count = (mask * weight).sum(dim=1).clamp(min=1.0)  # (B,)
    per_example = weighted.sum(dim=1) / active_count  # (B,)

    return per_example.mean()
