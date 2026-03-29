"""
Combined batch training objective (Equation 21).

L_batch = λ_clip * mean(L_clip) + λ_scape * mean(L_scape)

Routes clip and soundscape examples to their respective losses
using the is_clip flag from the mixed batch.
"""

import torch

from src.config import CFG
from src.losses.clip_bce import clip_bce_loss
from src.losses.scape_bce import scape_bce_loss


def batch_objective(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    is_clip: torch.Tensor,
    class_weights: torch.Tensor,
    cfg: CFG,
) -> tuple[torch.Tensor, dict]:
    """Compute the combined training loss for a mixed batch.

    Args:
        logits:        (B, K) raw model output
        target:        (B, K) binary targets
        mask:          (B, K) clip masks (ignored for soundscape)
        weight:        (B, K) clip reliability weights (ignored for soundscape)
        is_clip:       (B,) 1.0 for clip examples, 0.0 for soundscape
        class_weights: (K,) per-class weights for soundscape loss
        cfg:           Config with lambda values

    Returns:
        loss: scalar combined loss
        info: dict with individual loss components for logging
    """
    clip_mask_batch = is_clip.bool()          # (B,)
    scape_mask_batch = ~clip_mask_batch       # (B,)

    loss = torch.tensor(0.0, device=logits.device)
    info = {"loss_clip": 0.0, "loss_scape": 0.0, "n_clip": 0, "n_scape": 0}

    # Clip loss
    if clip_mask_batch.any():
        clip_logits = logits[clip_mask_batch]
        clip_target = target[clip_mask_batch]
        clip_m = mask[clip_mask_batch]
        clip_w = weight[clip_mask_batch]

        l_clip = clip_bce_loss(clip_logits, clip_target, clip_m, clip_w)
        loss = loss + cfg.label.lambda_clip * l_clip
        info["loss_clip"] = l_clip.item()
        info["n_clip"] = clip_mask_batch.sum().item()

    # Soundscape loss
    if scape_mask_batch.any():
        scape_logits = logits[scape_mask_batch]
        scape_target = target[scape_mask_batch]

        l_scape = scape_bce_loss(scape_logits, scape_target, class_weights)
        loss = loss + cfg.label.lambda_scape * l_scape
        info["loss_scape"] = l_scape.item()
        info["n_scape"] = scape_mask_batch.sum().item()

    info["loss_total"] = loss.item()
    return loss, info
