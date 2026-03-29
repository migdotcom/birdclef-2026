"""
Validate that trained outputs are inference-ready before uploading to Kaggle.

Checks:
    1. Required files exist (config.json, label2idx.json, best_model_fold*.pth)
    2. config.json has all required keys
    3. label2idx.json has K entries matching config
    4. Checkpoint loads on CPU and state_dict matches model architecture
    5. Forward pass produces correct output shape

Usage:
    python scripts/validate_checkpoint.py outputs/cnn_baseline
    python scripts/validate_checkpoint.py outputs/cnn_baseline --fold 0
"""

import argparse
import json
import sys
from pathlib import Path

OK = "\u2713"
FAIL = "\u2717"


def check(condition: bool, msg: str) -> bool:
    print(f"  {'[' + OK + ']' if condition else '[' + FAIL + ']'} {msg}")
    return condition


def validate(output_dir: str, fold: int) -> bool:
    d = Path(output_dir)
    passed = True

    print(f"Validating: {d} (fold {fold})")
    print()

    # --- File existence ---
    print("Files:")
    config_path = d / "config.json"
    label2idx_path = d / "label2idx.json"
    checkpoint_path = d / f"best_model_fold{fold}.pth"

    passed &= check(config_path.exists(), f"config.json")
    passed &= check(label2idx_path.exists(), f"label2idx.json")
    passed &= check(checkpoint_path.exists(), f"best_model_fold{fold}.pth")

    if not passed:
        print(f"\nMissing files. Cannot continue.")
        return False

    # --- Config validation ---
    print("\nConfig:")
    with open(config_path) as f:
        config = json.load(f)
    required_keys = ["sr", "duration", "n_mels", "n_fft", "hop_length",
                     "fmin", "fmax", "backbone", "head_hidden", "head_dropout", "K"]
    for key in required_keys:
        passed &= check(key in config, f"config has '{key}': {config.get(key, 'MISSING')}")

    # --- Label2idx validation ---
    print("\nLabels:")
    with open(label2idx_path) as f:
        label2idx = json.load(f)
    K = config.get("K", 0)
    passed &= check(len(label2idx) == K,
                     f"label2idx has {len(label2idx)} entries (expected K={K})")
    idx_values = set(label2idx.values())
    passed &= check(idx_values == set(range(K)),
                     f"label indices are contiguous 0..{K-1}")

    # --- Model load test (CPU) ---
    print("\nModel (CPU load):")
    try:
        import torch
        from src.config import CFG, AudioConfig, ModelConfig, LabelConfig
        from src.models.branches import MelCNNBranch
        from src.models.model import BirdModel

        cfg = CFG(
            audio=AudioConfig(
                sr=config["sr"], duration=config["duration"],
                n_mels=config["n_mels"], n_fft=config["n_fft"],
                hop_length=config["hop_length"],
                fmin=config["fmin"], fmax=config["fmax"],
            ),
            model=ModelConfig(
                backbone=config["backbone"],
                head_hidden=config["head_hidden"],
                head_dropout=config["head_dropout"],
            ),
            label=LabelConfig(K=K),
        )
        cfg.label2idx = label2idx

        branch = MelCNNBranch(
            backbone_name=cfg.model.backbone,
            pretrained=False,
            audio_cfg=cfg.audio,
        )
        model = BirdModel([branch], cfg)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        passed &= check(True, "Checkpoint loaded successfully")

        # Forward pass sanity check
        dummy = torch.randn(1, cfg.audio.target_samples)
        with torch.no_grad():
            logits = model(dummy)
        passed &= check(logits.shape == (1, K),
                         f"Output shape: {tuple(logits.shape)} (expected (1, {K}))")
        probs = torch.sigmoid(logits)
        passed &= check((probs >= 0).all() and (probs <= 1).all(),
                         "Probabilities in [0, 1]")

        # Checkpoint file size
        size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
        passed &= check(True, f"Checkpoint size: {size_mb:.1f} MB")

    except Exception as e:
        passed &= check(False, f"Model load failed: {e}")

    print()
    if passed:
        print("All checks passed. Ready for Kaggle upload.")
    else:
        print("Some checks FAILED. Fix before uploading to Kaggle.")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", help="Path to training outputs directory")
    parser.add_argument("--fold", type=int, default=0, help="Fold to validate (default: 0)")
    args = parser.parse_args()

    ok = validate(args.output_dir, args.fold)
    sys.exit(0 if ok else 1)
