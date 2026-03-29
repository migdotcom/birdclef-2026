# BirdCLEF+ 2026 — Competition Workflow
#
# Configure these for your GCP setup:
PROJECT    ?= YOUR_PROJECT_ID
BUCKET     ?= YOUR_BUCKET_NAME
REGION     ?= us-central1
GPU        ?= t4
FOLD       ?= 0
DATA_DIR   ?= data/birdclef-2026
OUTPUT_DIR ?= outputs/cnn_baseline
PYTHON     ?= .venv/bin/python

# ──────────────────────────────────────
# Local Development
# ──────────────────────────────────────

.PHONY: setup train train-all validate validate-all

setup:  ## Create venv and install deps
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

train:  ## Train one fold locally (FOLD=0)
	$(PYTHON) -m src.train --data_dir $(DATA_DIR) --output_dir $(OUTPUT_DIR) --fold $(FOLD)

train-all:  ## Train all 5 folds locally (sequential)
	bash scripts/train_all_folds.sh $(DATA_DIR) $(OUTPUT_DIR)

validate:  ## Validate checkpoint is Kaggle-ready (FOLD=0)
	$(PYTHON) scripts/validate_checkpoint.py $(OUTPUT_DIR) --fold $(FOLD)

validate-all:  ## Validate all 5 fold checkpoints
	@for fold in 0 1 2 3 4; do $(PYTHON) scripts/validate_checkpoint.py $(OUTPUT_DIR) --fold $$fold; done

# ──────────────────────────────────────
# GCP / Vertex AI
# ──────────────────────────────────────

.PHONY: vertex-build vertex-submit vertex-submit-all download

vertex-build:  ## Build and push training container to Artifact Registry
	bash scripts/vertex_build.sh $(PROJECT) $(REGION)

vertex-submit:  ## Submit one fold to Vertex AI (FOLD=0, GPU=t4)
	$(PYTHON) scripts/vertex_submit.py \
		--project $(PROJECT) --bucket $(BUCKET) \
		--region $(REGION) --fold $(FOLD) --gpu $(GPU)

vertex-submit-all:  ## Submit all 5 folds to Vertex AI (GPU=t4)
	$(PYTHON) scripts/vertex_submit.py \
		--project $(PROJECT) --bucket $(BUCKET) \
		--region $(REGION) --fold -1 --gpu $(GPU)

download:  ## Download trained outputs from GCS
	bash scripts/download_outputs.sh $(BUCKET) $(OUTPUT_DIR)

# ──────────────────────────────────────
# Data (downloaded via Google Drive, uploaded to GCS from Colab)
# ──────────────────────────────────────

.PHONY: check-data

check-data:  ## Verify training data exists in GCS
	@echo "Checking gs://$(BUCKET)/data/birdclef-2026/ ..."
	@gsutil ls gs://$(BUCKET)/data/birdclef-2026/ > /dev/null 2>&1 \
		&& echo "  Data found." \
		|| (echo "  NOT FOUND. Upload from Colab:" && \
		    echo "    !python scripts/colab_drive_to_gcs.py $(BUCKET)" && exit 1)

# ──────────────────────────────────────
# End-to-end
# ──────────────────────────────────────

.PHONY: pipeline

pipeline: check-data vertex-build vertex-submit-all  ## Check data, build container, submit all folds
	@echo ""
	@echo "All folds submitted. Monitor at:"
	@echo "  https://console.cloud.google.com/vertex-ai/training/custom-jobs?project=$(PROJECT)"
	@echo ""
	@echo "When done, run:  make download && make validate"

# ──────────────────────────────────────
# Help
# ──────────────────────────────────────

.PHONY: help
help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help
