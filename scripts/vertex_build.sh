#!/bin/bash
# Build and push the training container via Cloud Build (remote).
#
# The PyTorch+CUDA base image is too large to build locally.
# Cloud Build runs the Docker build on GCP infrastructure and pushes
# the result straight to Artifact Registry.
#
# Usage: bash scripts/vertex_build.sh PROJECT_ID [REGION]
#
# First time only: creates the Artifact Registry repo.
# Subsequent runs: just rebuilds and pushes.

set -e

PROJECT=${1:?Usage: vertex_build.sh PROJECT_ID [REGION]}
REGION=${2:-us-central1}
REPO="birdclef"
IMAGE="trainer"
TAG="latest"
FULL_IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${IMAGE}:${TAG}"

echo "=== Building training container (Cloud Build) ==="
echo "Image: ${FULL_IMAGE}"
echo ""

# Create Artifact Registry repo (no-op if exists)
gcloud artifacts repositories create "$REPO" \
    --repository-format=docker \
    --location="$REGION" \
    --project="$PROJECT" \
    2>/dev/null || true

# Build remotely via Cloud Build and push to Artifact Registry.
# Uses .gcloudignore to exclude notebooks, docs, data, outputs, etc.
# 30-min timeout — the pytorch/cuda base image is large on first pull.
gcloud builds submit \
    --tag "$FULL_IMAGE" \
    --project "$PROJECT" \
    --timeout=1800 \
    --quiet

echo ""
echo "=== Done ==="
echo "Image: ${FULL_IMAGE}"
echo ""
echo "Next: submit a training job with:"
echo "  python scripts/vertex_submit.py --project $PROJECT --bucket YOUR_BUCKET --fold 0"
