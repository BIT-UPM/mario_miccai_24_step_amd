# Classification and Prediction of Age-Related Macular Degeneration Progression Using OCT Images and Multiple Instance Learning

[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--031--86651--7__20-blue)](https://doi.org/10.1007/978-3-031-86651-7_20)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official repository for **Team STEP_AMD** in the **MARIO Challenge (MICCAI 2024)** — *Monitoring Age-related Macular Degeneration Progression in Optical Coherence Tomography*.

> **Paper Reference:**
> Beltrán-Carrero, A. J., Caballero-Sastre, Á., Torresano-Rodríguez, J., Santos-Vicente, E., Aparicio Hernández-Lastras, M. J., Ledesma Carbayo, M. J., & Gómez-Valverde, J. J. (2024). *Classification and Prediction of Age-Related Macular Degeneration Progression Using OCT Images and Multiple Instance Learning*. MICCAI 2024 MARIO Challenge. DOI: [https://doi.org/10.1007/978-3-031-86651-7_20](https://doi.org/10.1007/978-3-031-86651-7_20)

## Table of Contents

- [Overview & Proposed Architectures](#overview--proposed-architectures)
  - [Task 1 — Longitudinal Evolution Classification](#task-1--longitudinal-evolution-classification)
  - [Task 2 — 3-Month Progression Prediction](#task-2--3-month-progression-prediction)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Inference & Case-Level Evaluation](#inference--case-level-evaluation)
- [Probability, Calibration & TTA Uncertainty Analysis](#probability-calibration--tta-uncertainty-analysis)
- [Two-Level Interpretability (Level A & Level B)](#two-level-interpretability-level-a--level-b)
- [Training](#training)
- [Evaluation Metrics](#evaluation-metrics)
- [License](#license)

## Overview & Proposed Architectures

This project addresses automated monitoring of neovascular Age-related Macular Degeneration (AMD) under anti-VEGF therapy across the two MARIO challenge tasks using contextual 2D OCT B-scan sequences and a RETFound Vision Transformer backbone.

### Task 1 — Longitudinal Evolution Classification

Classifies disease activity change between pairs of consecutive 2D OCT B-scans (`t_i` and `t_{i+1}`) into 4 classes: `0` (*Reduced*), `1` (*Stable*), `2` (*Worsened*), and `3` (*Other*). `Task1BiCrossModel` processes consecutive windows of `N = 5` B-scans with a shared RETFound ViT-Large encoder followed by a **Bidirectional Cross-Attention** module and a per-slice linear classification head.

![Task 1 Architecture Diagram](assets/Task1Diagram.png)

### Task 2 — 3-Month Progression Prediction

Predicts future disease evolution within a 3-month window from a single OCT acquisition into 3 classes: `0` (*Reduced*), `1` (*Stable*), and `2` (*Increased*). Each volume is standardized to `25` center-aligned B-scans (padding extreme slices or center-cropping), encoded slice-by-slice with RETFound ViT-Large, and aggregated by `Task2MILModel` via an **Attention-based Multiple Instance Learning (MIL)** head (`Linear -> Tanh -> Linear -> Softmax`). The volume-level prediction is then broadcast to all B-scans (`case` rows) belonging to that acquisition.

![Task 2 Architecture Diagram](assets/Task2Diagram.png)

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── assets/
│   ├── Task1Diagram.png             # Task 1 architecture diagram
│   └── Task2Diagram.png             # Task 2 architecture diagram
├── configs/
│   ├── task1_inference.yaml
│   ├── task1_interpretability.yaml
│   ├── task1_train.yaml
│   ├── task1_tta_analysis.yaml
│   ├── task2_inference.yaml
│   ├── task2_interpretability.yaml
│   ├── task2_train.yaml
│   └── task2_tta_analysis.yaml
├── scripts/
│   ├── analyze_interpretability.py  # Model-agnostic Level A & Level B tables + 300 DPI PNG figures
│   ├── analyze_models.py            # Model-agnostic probability, calibration, uncertainty & error analysis
│   ├── prepare_volumes.py           # Build 3D NIfTI volumes & volume CSVs from 2D B-scan PNGs
│   ├── run_inference.py             # Run Task 1 / Task 2 inference and compute case-level metrics
│   ├── run_interpretability.py      # Extract Level A (cross-attn/MIL) & Level B (ViT rollout) artifacts
│   ├── run_tta_inference.py         # Run clean + stochastic TTA inference and persist probabilities/attention
│   └── train.py                     # Unified training CLI (single-GPU or DDP via torchrun)
└── src/
    ├── analysis/
    │   ├── tta.py                   # GPU-resident stochastic TTA inference & MIL attention capture
    │   ├── calibration.py           # ECE, AdaECE, MCE, Classwise-ECE, Brier score, NLL, reliability bins
    │   ├── uncertainty.py           # Entropy decomposition (total/aleatoric/epistemic MI), error detection, risk-coverage
    │   ├── diagnostics.py           # Per-class AUC/F1, confusion profiles, prominent errors, metadata & clustering
    │   └── plots.py                 # Publication-ready PNG figure generation (300 DPI)
    ├── interpretability/
    │   ├── level_a.py               # Dataset-wide cross-attention (Task 1) & MIL weight (Task 2) analysis
    │   ├── rollout.py               # Gradient-weighted attention rollout over deepest ViT blocks (18–23)
    │   ├── case_selection.py        # Stratified curated case selection from calibration/uncertainty outputs
    │   ├── anatomical.py            # Otsu retinal-band mask & Retina-vs-Background concentration metrics
    │   └── plots.py                 # Level A & Level B PNG figures (300 DPI)
    ├── common/
    │   ├── config.py                # YAML config loader, deterministic seeding, device resolution
    │   ├── grad_scaler.py           # AMP GradScaler with gradient norm clipping
    │   ├── metrics.py               # MARIO official metrics (F1, Rk-corr/MCC, QW-Kappa, Specificity)
    │   └── volumes.py               # Non-destructive 3D OCT NIfTI volume builder
    ├── data/
    │   ├── transforms.py            # Shared MONAI OCT preprocessing and augmentation pipelines
    │   ├── task1_dataset.py
    │   └── task2_dataset.py
    ├── models/
    │   ├── vit.py                   # RETFound / MAE Vision Transformer backbone
    │   ├── attention.py             # Self-attention, cross-attention, and bidirectional cross-attention
    │   ├── task1_model.py           # Task1BiCrossModel
    │   ├── task2_model.py           # Task2MILModel
    │   └── factory.py               # Model builder
    └── engine/
        ├── task1_runner.py          # Task 1 training, validation, and N-slice inference
        └── task2_runner.py          # Task 2 training, validation, and volume-to-case inference
```

## Installation

Install dependencies in your Python 3.10+ environment (e.g., the project Conda environment):

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

## Data Preparation

Raw MARIO data consists of 2D B-scan PNGs and case-level metadata CSVs (`df_task1_{split}_challenge.csv` and `df_task2_{split}_challenge.csv`). If 3D NIfTI volumes have not already been built, run `prepare_volumes.py` without modifying the original raw data:

```bash
# Task 1 (preserves original number of B-scans per volume)
python scripts/prepare_volumes.py \
  --task 1 \
  --metadata-csv df_task1_test_challenge.csv \
  --images-dir task_1_test_images \
  --output-dir task1_volumes \
  --output-csv df_task1_test_3d.csv

# Task 2 (standardizes every volume to 25 slices via extreme-slice padding or center cropping)
python scripts/prepare_volumes.py \
  --task 2 \
  --metadata-csv df_task2_test_challenge.csv \
  --images-dir task_2_test_images \
  --output-dir task2_volumes \
  --output-csv df_task2_test_3d.csv \
  --target-slices 25
```

## Inference & Case-Level Evaluation

All inference and evaluation runs are configured via YAML (`task1_inference.yaml`, `task2_inference.yaml`) and can be overridden via CLI flags. On multi-GPU hosts, select an idle GPU using `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu_id>`.

### Task 1

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python scripts/run_inference.py \
  --config configs/task1_inference.yaml \
  --metadata-csv df_task1_test_challenge.csv \
  --volumes-csv df_task1_test_challenge_3d_full.csv \
  --volumes-dir task1_test_volumes \
  --checkpoint task1_best_model.pt \
  --output-dir results_task1
```

### Task 2

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python scripts/run_inference.py \
  --config configs/task2_inference.yaml \
  --metadata-csv df_task2_test_challenge.csv \
  --volumes-csv df_task2_test_challenge_3d_full.csv \
  --volumes-dir task2_test_volumes_25slices \
  --checkpoint task2_best_model.pt \
  --output-dir results_task2
```

If pre-built NIfTI volumes are not available, pass `--build-volumes --images-dir <png_dir> --scratch-dir <tmp_dir>` and `run_inference.py` will construct them automatically into the scratch directory before inference.

Each run produces:
- `task{1,2}_predictions.csv`: Case-level predictions (`case`, `prediction`) aligned 1-to-1 with every row of the input 2D metadata CSV.
- `task2_volume_predictions.csv` (Task 2 only): Volume-level predictions keyed by `LOCALIZER`.
- `task{1,2}_metrics.json`: Official case-level evaluation metrics and confusion matrix (when ground-truth `label` is present in the metadata CSV).

## Probability, Calibration & TTA Uncertainty Analysis

Because the trained ViT backbone has no active dropout layers (`p = 0.0` in all 24 blocks, and zero active dropout layers in `Task2MILModel`), uncertainty estimation uses training-matched stochastic **Test-Time Augmentation (TTA)** (`T = 16` passes: 1 clean pass + 15 stochastic passes with horizontal flip, intensity scaling, and Gaussian noise). Model execution and analysis are strictly decoupled:

```bash
# Step 1: Run clean + stochastic TTA inference (saves raw NPZ arrays + case-level CSV)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python scripts/run_tta_inference.py \
  --config configs/task1_tta_analysis.yaml \
  --metadata-csv df_task1_test_challenge.csv \
  --volumes-csv df_task1_test_challenge_3d_full.csv \
  --volumes-dir task1_test_volumes \
  --checkpoint task1_best_model.pt \
  --output-dir tta_outputs_task1

# Step 2: Run model-agnostic analysis (writes JSON/CSV tables + 300 DPI PNG figures)
python scripts/analyze_models.py \
  --config configs/task1_tta_analysis.yaml \
  --metadata-csv df_task1_test_challenge.csv \
  --images-dir task1_test_images \
  --tta-dir tta_outputs_task1 \
  --output-dir analysis_task1
```

## Two-Level Interpretability (Level A & Level B)

Interpretability combines dataset-wide **Level A** slice/cross-visit attention analysis (Task 1 bidirectional cross-attention matrices; Task 2 MIL slice weights) with **Level B** spatial **gradient-weighted attention rollout** over the deepest 6 ViT blocks (`blocks[18..23]`), using dual predicted/true-class backpropagation on misclassified curated cases and Retina-vs-Background anatomical concentration checks:

```bash
# Step 1: Extract Level A & Level B raw arrays (runs on GPU, temporarily disabling fused_attn on blocks 18–23)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python scripts/run_interpretability.py \
  --config configs/task1_interpretability.yaml \
  --metadata-csv df_task1_test_challenge.csv \
  --volumes-csv df_task1_test_challenge_3d_full.csv \
  --volumes-dir task1_test_volumes \
  --checkpoint task1_best_model.pt \
  --tta-dir tta_outputs_task1 \
  --output-dir interp_task1

# Step 2: Generate quantitative tables & 300 DPI PNG figures (CPU, model-agnostic)
python scripts/analyze_interpretability.py \
  --config configs/task1_interpretability.yaml \
  --metadata-csv df_task1_test_challenge.csv \
  --images-dir task1_test_images \
  --tta-dir tta_outputs_task1 \
  --output-dir interp_task1
```

## Training

Training uses YAML configurations (`task1_train.yaml`, `task2_train.yaml`) with AdamW (`lr=1e-4`, `weight_decay=0.05`, `betas=(0.9, 0.95)`), cosine learning-rate schedule with 10 warmup epochs, and MONAI 3D spatial/intensity augmentations:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python scripts/train.py \
  --config configs/task1_train.yaml \
  --pretrained-backbone RETFound_oct_weights.pth \
  --output-dir outputs_task1
```

For fast smoke tests (1–2 epochs, capped steps), pass `--epochs 1 --max-steps 2`.

## Evaluation Metrics

Metrics follow the official MARIO MICCAI 2024 evaluation protocol and are always computed at the **case (2D B-scan row)** level:

- **Task 1**: Micro F1-score, Rk-correlation (Matthews Correlation Coefficient), macro Specificity, and their arithmetic mean (`Mean_metric`).
- **Task 2**: Micro F1-score, Rk-correlation (MCC), Quadratic-weighted Cohen's Kappa, macro Specificity, and their arithmetic mean (`Mean_metric`).

## License

This project is released under the MIT License — see `LICENSE` for details.
