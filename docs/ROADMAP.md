# BirdCLEF+ 2026 — Project Roadmap

## Priority Order

| # | Task | Impact | Status |
|---|------|--------|--------|
| 0 | Baseline training (EfficientNet-B0 + spec losses) | Foundation | In Progress |
| 1 | Split soundscapes by recording for proper validation | Correctness | Pending |
| 2 | Kaggle inference submission notebook (CPU, 90 min) | Required to submit | Pending |
| 3 | Pseudo-labeling unlabeled soundscapes (~10k files) | **High** (+2-5% AUC) | Pending |
| 4 | Audio augmentations (SpecAugment, mixup, noise) | Medium | Pending |
| 5 | Multi-fold ensemble (5 folds, averaged predictions) | Medium | Pending |
| 6 | SoftAUCLoss (directly optimize eval metric) | Medium | Pending |
| 7 | Phase 2: SSL branch (BEATs/HuBERT) | Medium-Low | Pending |
| 8 | Confidence-gated kNN refinement (Eq 22-23) | Low | Pending |

---

## Details

### 0. Baseline Training
- Single-branch EfficientNet-B0-NS on mel-spectrograms
- Masked weighted clip BCE + weighted soundscape BCE (Eq 11-21)
- 5-fold stratified split on clips, mixed batching with soundscapes
- Training on Colab GPU (T4) or GCP

### 1. Soundscape Validation Split
- Currently 1,478 labeled soundscape windows appear in both train and val (mild data leak)
- Fix: split by recording filename so no windows from the same file appear in both sets
- Prevents adjacent 5-second windows (nearly identical audio) from leaking across splits

### 2. Kaggle Inference Notebook
- Flatten inference.py into a self-contained Kaggle notebook
- CPU-only, 90 minute limit, no internet
- Load pre-uploaded model weights from Kaggle dataset
- Process test soundscapes into 5s windows, write submission.csv
- EfficientNet-B0 on CPU: ~60ms per window, well within budget

### 3. Pseudo-Labeling
- ~10,000 unlabeled soundscape files in train_soundscapes/ (only 1,478 have labels)
- Use trained baseline model to generate soft labels on unlabeled files
- Add high-confidence pseudo-labeled windows to training data
- Retrain model on expanded dataset
- Biggest proven technique: every top BirdCLEF solution uses this (+2-5% AUC)

### 4. Audio Augmentations
- Currently: random crop only (during training)
- Add: mixup (alpha=0.15), time/frequency masking (SpecAugment), background noise injection
- Top-2% BirdCLEF 2025 writeup: augmentation balance is critical — too much hurts
- Test individually, measure impact on validation F1

### 5. Multi-Fold Ensemble
- Train all 5 folds (currently only fold 0)
- At inference: average predictions from 5 models
- Must fit within 90-min CPU budget (5x ~60ms = ~300ms per window, still feasible)

### 6. SoftAUCLoss
- BirdCLEF 2025 1st place used custom SoftAUCLoss (pairwise AUC optimization)
- Directly optimizes the competition evaluation metric
- Could replace or supplement BCE after baseline is validated
- Spec locks BCE for baseline (Eq 21), this is a post-baseline experiment

### 7. Phase 2: SSL Branch
- Add pretrained audio transformer (BEATs, HuBERT) as second branch
- Architecture is already plug-in ready (Branch protocol in branches.py)
- Train two-branch model jointly on GPU
- May need to distill back to single branch for CPU inference budget
- SSL-Net paper showed +7% F1 from fusion, but CPU constraint makes this risky

### 8. Confidence-Gated kNN Refinement (Eq 22-23)
- Post-training step, not part of main training loop
- Build embedding bank: run trained model on all training data, store (z, labels) pairs
- At inference: for low-confidence predictions (q(y) < threshold), retrieve k nearest neighbors, blend their labels
- Very cheap on CPU (vector distance computation, not neural network)
- Tune q(.), threshold, k, and blend strength beta after everything else works

---

## Key Deadlines

- **2026-05-27**: Entry and team merger deadline
- **2026-06-03**: Final submission deadline
- **2026-06-17**: Working note submissions due

## Key Constraints

- Inference: CPU only, 90 minutes, no internet, notebook submission
- Submission format: submission.csv with row_id + 234 species probability columns
- 234 target taxa, 28 soundscape-only (no clip supervision)
- Math spec: docs/BirdCLEF_Math_Formulation_Readable_v9.docx
