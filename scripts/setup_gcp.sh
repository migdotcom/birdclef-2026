#!/bin/bash
# GCP VM setup for BirdCLEF+ 2026 training
#
# Assumes: Ubuntu/Debian VM with NVIDIA GPU, CUDA drivers installed
# Run: bash scripts/setup_gcp.sh

set -e

echo "=== BirdCLEF+ 2026 GCP Setup ==="

# Install system deps
sudo apt-get update -qq
sudo apt-get install -y -qq libsndfile1 ffmpeg

# Create venv
python3 -m venv .venv
source .venv/bin/activate

# Install Python deps
pip install --upgrade pip
pip install -r requirements.txt

# Verify GPU
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python3 -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')" 2>/dev/null || echo "No GPU detected"

echo ""
echo "=== Setup complete ==="
echo ""
echo "To train:"
echo "  source .venv/bin/activate"
echo "  python -m src.train --data_dir /path/to/birdclef-2026 --output_dir outputs/cnn_baseline --fold 0"
