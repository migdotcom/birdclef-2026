"""
Weighted soundscape BCE loss (Equation 20).

L_t^scape = -Σ_j  w_j * [Y_tj log(Ŷ_tj) + (1-Y_tj) log(1-Ŷ_tj)]

Dense loss over all K classes with class-frequency weighting.
"""

import torch
import torch.nn.functional as F


def scape_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute class-weighted BCE for a batch of soundscape windows.

    Args:
        logits:        (B, K) raw model output, pre-sigmoid
        target:        (B, K) dense binary targets Y_t
        class_weights: (K,) per-class weights from Eq 19

    Returns:
        Scalar mean loss over the batch.
    """
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )  # (B, K)

    # Broadcast class weights across batch
    w = class_weights.to(logits.device).unsqueeze(0)  # (1, K)
    weighted = bce * w  # (B, K)

    # Mean over classes, then mean over batch
    return weighted.mean()
