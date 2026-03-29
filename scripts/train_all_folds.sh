#!/bin/bash
# Train all 5 folds sequentially
#
# Usage: bash scripts/train_all_folds.sh /path/to/birdclef-2026 outputs/cnn_baseline

set -e

DATA_DIR=${1:?Usage: train_all_folds.sh DATA_DIR OUTPUT_DIR}
OUTPUT_DIR=${2:?Usage: train_all_folds.sh DATA_DIR OUTPUT_DIR}

source .venv/bin/activate

for FOLD in 0 1 2 3 4; do
    echo ""
    echo "=========================================="
    echo "  Training fold ${FOLD}/4"
    echo "=========================================="
    echo ""
    python -m src.train --data_dir "$DATA_DIR" --output_dir "$OUTPUT_DIR" --fold "$FOLD"
done

echo ""
echo "All folds complete. Outputs in: $OUTPUT_DIR"
