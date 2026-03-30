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
# --async: submit and poll status instead of streaming logs (avoids needing Viewer role).
BUILD_ID=$(gcloud builds submit \
    --tag "$FULL_IMAGE" \
    --project "$PROJECT" \
    --timeout=1800 \
    --async \
    --format="value(id)" \
    --quiet)

echo "Build submitted: ${BUILD_ID}"
echo "Logs: https://console.cloud.google.com/cloud-build/builds/${BUILD_ID}?project=${PROJECT}"
echo ""
echo "Waiting for build to complete..."

# Poll until done (avoids log-streaming permission issues in CI)
while true; do
    STATUS=$(gcloud builds describe "$BUILD_ID" --project="$PROJECT" --format="value(status)" 2>/dev/null)
    case "$STATUS" in
        SUCCESS)
            echo "Build succeeded."
            break
            ;;
        FAILURE|INTERNAL_ERROR|TIMEOUT|CANCELLED|EXPIRED)
            echo "Build failed with status: ${STATUS}"
            exit 1
            ;;
        *)
            sleep 15
            ;;
    esac
done

echo ""
echo "=== Done ==="
echo "Image: ${FULL_IMAGE}"
echo ""
echo "Next: submit a training job with:"
echo "  python scripts/vertex_submit.py --project $PROJECT --bucket YOUR_BUCKET --fold 0"
