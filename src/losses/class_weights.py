"""
Class weighting (Equations 18-19).

Effective count blends soundscape, primary-clip, and secondary-clip counts.
Tempered inverse weighting prevents rare classes from dominating.
"""

import torch
import pandas as pd
import numpy as np

from src.config import CFG
from src.data.clip_dataset import _parse_secondary


def compute_class_weights(
    train_df: pd.DataFrame,
    scape_df: pd.DataFrame,
    cfg: CFG,
) -> torch.Tensor:
    """Compute per-class weights w_j for the soundscape loss (Eq 19).

    Returns:
        weights: (K,) tensor, normalized so they sum to K.
    """
    K = cfg.label.K
    n_scape = np.zeros(K, dtype=np.float64)
    n_clip_prim = np.zeros(K, dtype=np.float64)
    n_clip_sec = np.zeros(K, dtype=np.float64)

    # Count soundscape positives per class
    for _, row in scape_df.iterrows():
        labels = str(row["primary_label"]).split(";")
        for label in labels:
            label = label.strip()
            if label in cfg.label2idx:
                n_scape[cfg.label2idx[label]] += 1

    # Count clip positives per class
    for _, row in train_df.iterrows():
        primary = str(row["primary_label"]).strip()
        if primary in cfg.label2idx:
            n_clip_prim[cfg.label2idx[primary]] += 1

        for sec in _parse_secondary(row["secondary_labels"]):
            if sec in cfg.label2idx:
                n_clip_sec[cfg.label2idx[sec]] += 1

    # Eq 18: effective count
    n_eff = (
        n_scape
        + cfg.label.eta_p * n_clip_prim
        + cfg.label.eta_s * n_clip_sec
    )

    # Eq 19: tempered inverse weighting
    raw_w = (n_eff + cfg.label.epsilon) ** (-cfg.label.gamma)

    # Normalize so weights sum to K (keeps loss scale stable)
    raw_w = raw_w * (K / raw_w.sum())

    return torch.tensor(raw_w, dtype=torch.float32)
