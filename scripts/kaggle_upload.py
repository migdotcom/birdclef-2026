"""
Upload validated model outputs as a Kaggle dataset.

Usage:
    python scripts/kaggle_upload.py outputs/cnn_baseline --slug username/birdclef2026-model

Requires:
    pip install kaggle
    KAGGLE_USERNAME and KAGGLE_KEY env vars (or ~/.kaggle/kaggle.json)

First run creates the dataset. Subsequent runs create new versions.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def upload(output_dir: str, slug: str, message: str):
    d = Path(output_dir)
    if not d.exists():
        print(f"ERROR: {d} does not exist.")
        sys.exit(1)

    # Check for required files
    required = ["config.json", "label2idx.json"]
    for f in required:
        if not (d / f).exists():
            print(f"ERROR: Missing {f} in {d}")
            sys.exit(1)

    checkpoints = list(d.glob("best_model_fold*.pth"))
    if not checkpoints:
        print(f"ERROR: No best_model_fold*.pth files in {d}")
        sys.exit(1)
    print(f"Found {len(checkpoints)} checkpoint(s)")

    # Write dataset metadata
    metadata = {
        "title": slug.split("/")[-1].replace("-", " ").title(),
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    metadata_path = d / "dataset-metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote {metadata_path}")

    # Try version update first (existing dataset), fall back to create
    print(f"\nUploading to Kaggle: {slug}")
    result = subprocess.run(
        ["kaggle", "datasets", "version", "-p", str(d), "-m", message, "--dir-mode", "zip"],
        capture_output=True, text=True,
    )

    if result.returncode != 0:
        if "404" in result.stderr or "Not Found" in result.stderr:
            print("Dataset does not exist yet. Creating...")
            result = subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(d), "--dir-mode", "zip"],
                capture_output=True, text=True,
            )

    if result.returncode == 0:
        print(result.stdout)
        print(f"\nDone. View at: https://www.kaggle.com/datasets/{slug}")
    else:
        print(f"ERROR: {result.stderr}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", help="Path to training outputs")
    parser.add_argument("--slug", required=True, help="Kaggle dataset slug (username/dataset-name)")
    parser.add_argument("--message", default="Model update", help="Version message")
    args = parser.parse_args()

    upload(args.output_dir, args.slug, args.message)
