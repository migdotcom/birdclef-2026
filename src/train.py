"""
Training loop for BirdCLEF+ 2026 baseline.

Designed to run on Colab GPU. Will be flattened into a notebook for execution.
"""

import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from torch.amp import GradScaler
from tqdm.auto import tqdm

from src.config import CFG, AudioConfig, LabelConfig, ModelConfig, TrainConfig, PathConfig
from src.data.clip_dataset import ClipDataset
from src.data.scape_dataset import ScapeDataset
from src.data.sampler import build_mixed_loader
from src.losses.class_weights import compute_class_weights
from src.losses.objective import batch_objective
from src.models.branches import MelCNNBranch
from src.models.model import BirdModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_cfg(data_dir: str, output_dir: str, fold: int = 0) -> CFG:
    """Initialize config and compute label mappings from the data."""
    cfg = CFG(
        paths=PathConfig(data_dir=data_dir, output_dir=output_dir),
        train=TrainConfig(fold=fold),
    )

    # Read taxonomy → all 234 labels
    taxonomy = pd.read_csv(Path(data_dir) / cfg.paths.taxonomy_csv)
    taxonomy_labels = taxonomy["primary_label"].astype(str).tolist()

    # Read train_audio dir listing → labels with clip supervision
    audio_dir = Path(data_dir) / cfg.paths.train_audio_dir
    clip_labels = set(d.name for d in audio_dir.iterdir() if d.is_dir())

    cfg.setup_labels(taxonomy_labels, clip_labels)
    print(f"Labels: {len(cfg.all_labels)} total, {len(cfg.soundscape_only_taxa)} soundscape-only")
    return cfg


def train_one_epoch(model, loader, class_weights, cfg, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    all_preds, all_targets, all_is_clip = [], [], []
    n_batches = 0

    pbar = tqdm(loader, desc="Train")
    for waveform, target, mask, weight, is_clip in pbar:
        waveform = waveform.to(device)
        target = target.to(device)
        mask = mask.to(device)
        weight = weight.to(device)
        is_clip = is_clip.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            logits = model(waveform)
            loss, info = batch_objective(
                logits, target, mask, weight, is_clip, class_weights, cfg
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            clip=info["loss_clip"],
            scape=info["loss_scape"],
        )

        # Collect predictions for metrics
        with torch.no_grad():
            preds = torch.sigmoid(logits).cpu()
            all_preds.append(preds)
            all_targets.append(target.cpu())

    avg_loss = total_loss / max(n_batches, 1)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    # Macro F1 with threshold 0.5
    pred_binary = (all_preds > 0.5).int().numpy()
    target_binary = all_targets.int().numpy()
    f1 = f1_score(target_binary, pred_binary, average="macro", zero_division=0)

    return avg_loss, f1


@torch.no_grad()
def validate(model, loader, class_weights, cfg, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    n_batches = 0

    for waveform, target, mask, weight, is_clip in tqdm(loader, desc="Valid"):
        waveform = waveform.to(device)
        target = target.to(device)
        mask = mask.to(device)
        weight = weight.to(device)
        is_clip = is_clip.to(device)

        with torch.amp.autocast("cuda"):
            logits = model(waveform)
            loss, _ = batch_objective(
                logits, target, mask, weight, is_clip, class_weights, cfg
            )

        total_loss += loss.item()
        n_batches += 1

        preds = torch.sigmoid(logits).cpu()
        all_preds.append(preds)
        all_targets.append(target.cpu())

    avg_loss = total_loss / max(n_batches, 1)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    pred_binary = (all_preds > 0.5).int().numpy()
    target_binary = all_targets.int().numpy()
    f1 = f1_score(target_binary, pred_binary, average="macro", zero_division=0)

    return avg_loss, f1


def run_fold(cfg: CFG):
    """Train one fold end to end."""
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = Path(cfg.paths.data_dir)
    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    train_df = pd.read_csv(data_dir / cfg.paths.train_csv)
    train_df["primary_label"] = train_df["primary_label"].astype(str)
    scape_df = pd.read_csv(data_dir / cfg.paths.soundscape_labels_csv)

    # --- Stratified K-Fold on clips ---
    train_df["label_idx"] = train_df["primary_label"].map(cfg.label2idx)
    skf = StratifiedKFold(
        n_splits=cfg.train.n_folds, shuffle=True, random_state=cfg.train.seed
    )
    train_df["fold"] = -1
    for fold_num, (_, val_idx) in enumerate(skf.split(train_df, train_df["label_idx"])):
        train_df.loc[val_idx, "fold"] = fold_num

    clip_train = train_df[train_df["fold"] != cfg.train.fold]
    clip_val = train_df[train_df["fold"] == cfg.train.fold]
    print(f"Fold {cfg.train.fold}: {len(clip_train)} train clips, {len(clip_val)} val clips")

    # --- Datasets ---
    train_clip_ds = ClipDataset(clip_train, cfg, augment=True)
    val_clip_ds = ClipDataset(clip_val, cfg, augment=False)
    scape_ds = ScapeDataset(scape_df, cfg)
    print(f"Soundscape windows: {len(scape_ds)}")

    # --- Class weights (Eq 18-19) ---
    class_weights = compute_class_weights(train_df, scape_df, cfg).to(device)

    # --- DataLoaders ---
    train_loader = build_mixed_loader(train_clip_ds, scape_ds, cfg)
    # Validation: clips only (soundscape windows are too few to split)
    from torch.utils.data import DataLoader
    from src.data.sampler import MixedBirdDataset

    val_mixed = MixedBirdDataset(val_clip_ds, scape_ds, cfg)
    val_loader = DataLoader(
        val_mixed,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
    )

    # --- Model ---
    branch = MelCNNBranch(
        backbone_name=cfg.model.backbone,
        pretrained=cfg.model.pretrained,
        audio_cfg=cfg.audio,
    )
    model = BirdModel([branch], cfg).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # --- Optimizer & scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.train.epochs, eta_min=1e-6
    )
    scaler = GradScaler()

    # --- Checkpoint resume ---
    checkpoint_path = output_dir / f"checkpoint_fold{cfg.train.fold}.pth"
    best_model_path = output_dir / f"best_model_fold{cfg.train.fold}.pth"
    history_path = output_dir / f"history_fold{cfg.train.fold}.csv"

    start_epoch = 0
    best_f1 = 0.0
    history = []

    if checkpoint_path.exists():
        print(f"Resuming from checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        best_f1 = ckpt["best_f1"]
        history = ckpt["history"]
        print(f"  Resumed at epoch {start_epoch + 1}, best F1 so far: {best_f1:.4f}")

    # --- Training ---
    for epoch in range(start_epoch, cfg.train.epochs):
        lr = optimizer.param_groups[0]["lr"]
        print(f"\n--- Epoch {epoch + 1}/{cfg.train.epochs} (lr={lr:.2e}) ---")

        train_loss, train_f1 = train_one_epoch(
            model, train_loader, class_weights, cfg, optimizer, scaler, device
        )
        val_loss, val_f1 = validate(model, val_loader, class_weights, cfg, device)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   F1: {val_f1:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_f1": train_f1,
            "val_f1": val_f1,
            "lr": lr,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Saved best model (F1={best_f1:.4f})")

        # Save checkpoint every epoch
        torch.save({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_f1": best_f1,
            "history": history,
        }, checkpoint_path)
        pd.DataFrame(history).to_csv(history_path, index=False)

    print(f"\nBest Val F1: {best_f1:.4f}")

    # --- Save artifacts ---
    with open(output_dir / "label2idx.json", "w") as f:
        json.dump(cfg.label2idx, f)
    with open(output_dir / "config.json", "w") as f:
        json.dump({
            "backbone": cfg.model.backbone,
            "K": cfg.label.K,
            "sr": cfg.audio.sr,
            "duration": cfg.audio.duration,
            "n_mels": cfg.audio.n_mels,
            "n_fft": cfg.audio.n_fft,
            "hop_length": cfg.audio.hop_length,
            "fmin": cfg.audio.fmin,
            "fmax": cfg.audio.fmax,
            "head_hidden": cfg.model.head_hidden,
            "head_dropout": cfg.model.head_dropout,
        }, f, indent=2)

    return best_f1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    cfg = setup_cfg(args.data_dir, args.output_dir, fold=args.fold)
    run_fold(cfg)
