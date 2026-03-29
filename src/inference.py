"""
Inference for Kaggle CPU submission.

Constraints:
    - CPU only, 90 minute limit
    - No internet access
    - Pre-trained weights bundled as a Kaggle dataset
    - Output: submission.csv matching sample_submission format

This file is designed to be flattened into a Kaggle notebook.
"""

import json
import os
import numpy as np
import pandas as pd
import torch
import torchaudio
from pathlib import Path
from tqdm.auto import tqdm

from src.config import CFG, AudioConfig, PathConfig, ModelConfig, LabelConfig
from src.data.audio import pad_or_crop
from src.models.branches import MelCNNBranch
from src.models.model import BirdModel


def load_trained_model(
    checkpoint_path: str,
    config_path: str,
    label2idx_path: str,
) -> tuple[BirdModel, CFG]:
    """Load a trained model from saved artifacts."""
    # Load config
    with open(config_path) as f:
        saved = json.load(f)
    with open(label2idx_path) as f:
        label2idx = json.load(f)

    cfg = CFG(
        audio=AudioConfig(
            sr=saved["sr"],
            duration=saved["duration"],
            n_mels=saved["n_mels"],
            n_fft=saved["n_fft"],
            hop_length=saved["hop_length"],
            fmin=saved["fmin"],
            fmax=saved["fmax"],
        ),
        model=ModelConfig(
            backbone=saved["backbone"],
            head_hidden=saved["head_hidden"],
            head_dropout=saved["head_dropout"],
        ),
        label=LabelConfig(K=saved["K"]),
    )
    cfg.label2idx = label2idx
    cfg.idx2label = {int(v): k for k, v in label2idx.items()}
    cfg.all_labels = [cfg.idx2label[i] for i in range(cfg.label.K)]

    # Build model
    branch = MelCNNBranch(
        backbone_name=cfg.model.backbone,
        pretrained=False,  # weights come from checkpoint, not ImageNet
        audio_cfg=cfg.audio,
    )
    model = BirdModel([branch], cfg)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    return model, cfg


def process_soundscape(
    model: BirdModel,
    audio_path: Path,
    cfg: CFG,
    window_sec: int = 5,
) -> list[tuple[str, np.ndarray]]:
    """Process one soundscape file into per-window predictions.

    Returns list of (row_id, probabilities) tuples.
    """
    waveform, sr = torchaudio.load(str(audio_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != cfg.audio.sr:
        waveform = torchaudio.functional.resample(waveform, sr, cfg.audio.sr)
    waveform = waveform.squeeze(0)  # (total_samples,)

    total_samples = waveform.shape[0]
    window_samples = cfg.audio.sr * window_sec
    filename_stem = audio_path.stem  # e.g., BC2026_Test_0001_S05_20250227_010002

    results = []
    # Process end-second aligned windows: 5, 10, 15, ...
    for end_sec in range(window_sec, (total_samples // cfg.audio.sr) + 1, window_sec):
        start_sample = (end_sec - window_sec) * cfg.audio.sr
        end_sample = end_sec * cfg.audio.sr
        chunk = waveform[start_sample:end_sample]
        chunk = pad_or_crop(chunk, window_samples, augment=False)

        with torch.no_grad():
            logits = model(chunk.unsqueeze(0))  # (1, K)
            probs = torch.sigmoid(logits).squeeze(0).numpy()

        row_id = f"{filename_stem}_{end_sec}"
        results.append((row_id, probs))

    return results


def run_inference(
    model_dir: str,
    test_soundscapes_dir: str,
    sample_submission_path: str,
    output_path: str = "submission.csv",
    fold: int = 0,
):
    """Full inference pipeline for Kaggle submission."""
    model_dir = Path(model_dir)

    # Load model
    model, cfg = load_trained_model(
        checkpoint_path=str(model_dir / f"best_model_fold{fold}.pth"),
        config_path=str(model_dir / "config.json"),
        label2idx_path=str(model_dir / "label2idx.json"),
    )
    print(f"Loaded model: {cfg.model.backbone}, K={cfg.label.K}")

    # Read sample submission to get expected columns and row_ids
    sample_sub = pd.read_csv(sample_submission_path)
    species_cols = [c for c in sample_sub.columns if c != "row_id"]
    expected_row_ids = set(sample_sub["row_id"].tolist())

    # Process all test soundscapes
    test_dir = Path(test_soundscapes_dir)
    audio_files = sorted(test_dir.glob("*.ogg"))
    print(f"Found {len(audio_files)} test soundscapes")

    all_predictions = {}
    for audio_path in tqdm(audio_files, desc="Inference"):
        results = process_soundscape(model, audio_path, cfg)
        for row_id, probs in results:
            all_predictions[row_id] = probs

    # Build submission DataFrame
    rows = []
    for row_id in sample_sub["row_id"]:
        if row_id in all_predictions:
            probs = all_predictions[row_id]
        else:
            # Fallback: uniform 1/K
            probs = np.full(cfg.label.K, 1.0 / cfg.label.K)

        row = {"row_id": row_id}
        for i, col in enumerate(species_cols):
            # Map by label name — species_cols from sample_sub are the label names
            if col in cfg.label2idx:
                row[col] = float(probs[cfg.label2idx[col]])
            else:
                row[col] = 1.0 / cfg.label.K
        rows.append(row)

    submission = pd.DataFrame(rows)
    submission.to_csv(output_path, index=False)
    print(f"Saved {output_path}: {submission.shape}")

    return submission


if __name__ == "__main__":
    # Kaggle notebook paths (adjust per your dataset setup)
    MODEL_DIR = "/kaggle/input/birdclef2026-model/outputs/cnn_baseline"
    TEST_DIR = "/kaggle/input/birdclef-2026/test_soundscapes"
    SAMPLE_SUB = "/kaggle/input/birdclef-2026/sample_submission.csv"

    run_inference(
        model_dir=MODEL_DIR,
        test_soundscapes_dir=TEST_DIR,
        sample_submission_path=SAMPLE_SUB,
        output_path="submission.csv",
    )
