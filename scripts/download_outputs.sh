#!/bin/bash
# Download trained model outputs from GCS to local for Kaggle dataset upload.
#
# Usage:
#   bash scripts/download_outputs.sh BUCKET [OUTPUT_DIR]
#
# Downloads:
#   gs://BUCKET/outputs/cnn_baseline/ -> OUTPUT_DIR/
#   (best_model_fold*.pth, config.json, label2idx.json, history_fold*.csv)
#
# After download, validate with:
#   python scripts/validate_checkpoint.py OUTPUT_DIR --fold 0

set -e

BUCKET=${1:?Usage: download_outputs.sh BUCKET [OUTPUT_DIR]}
OUTPUT_DIR=${2:-outputs/cnn_baseline}
GCS_PATH="gs://${BUCKET}/outputs/cnn_baseline"

echo "=== Download trained outputs ==="
echo "From: ${GCS_PATH}"
echo "To:   ${OUTPUT_DIR}"
echo ""

# Check source exists
if ! gsutil ls "${GCS_PATH}/" > /dev/null 2>&1; then
    echo "ERROR: No outputs found at ${GCS_PATH}/"
    echo "  Has training completed? Check Vertex AI console."
    exit 1
fi

# List what's there
echo "Available files:"
gsutil ls -l "${GCS_PATH}/"
echo ""

# Download
mkdir -p "${OUTPUT_DIR}"
gsutil -m cp "${GCS_PATH}/config.json" "${OUTPUT_DIR}/" 2>/dev/null || true
gsutil -m cp "${GCS_PATH}/label2idx.json" "${OUTPUT_DIR}/" 2>/dev/null || true
gsutil -m cp "${GCS_PATH}/best_model_fold*.pth" "${OUTPUT_DIR}/" 2>/dev/null || true
gsutil -m cp "${GCS_PATH}/history_fold*.csv" "${OUTPUT_DIR}/" 2>/dev/null || true

echo ""
echo "=== Downloaded ==="
ls -lh "${OUTPUT_DIR}"
echo ""
echo "Next: validate before Kaggle upload:"
echo "  python scripts/validate_checkpoint.py ${OUTPUT_DIR} --fold 0"
