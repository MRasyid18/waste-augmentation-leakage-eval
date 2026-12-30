# Leakage-Aware Evaluation of Data Augmentation for Waste Image Classification

Official experimental code and reproducibility pipeline for the manuscript:

> **Cross-architecture evaluation of data leakage and geometric augmentation in multi-view waste image classification**  
> Muhammad Rasyid, Dimas Elang Satria, Awang Harsa Kridalaksana, Ummul Hairah\*, and Anindita Septiarini  
> *Department of Informatics, Faculty of Engineering, Universitas Mulawarman, Samarinda, Indonesia*

---

## Overview

Image-based waste classification benchmarks frequently contain multiple photographs of the exact same physical object captured across slightly varied angles. Random image-level splitting (`StratifiedKFold`) distributes identical physical items across both training and test sets, introducing severe **object-level data leakage** and inflating headline accuracy metrics.

This repository provides a **non-destructive, fully reproducible experimental framework** (no source dataset files are deleted, modified, or relabeled) to:

1. **Audit dataset integrity** via MD5 cryptographic hashing (detecting exact duplicates and cross-class label conflicts) and consolidate object folders sharing identical files via Union-Find (`148` object folders → `147` independent groups).
2. **Partition data under dual 4-fold × 3-seed protocols** (`image` via `StratifiedKFold` vs. leakage-free `group` via `StratifiedGroupKFold`, with matching inner 15% validation splits) verified by programmatic zero-leakage assertions.
3. **Evaluate data augmentation strategies across three CNN families** (`A0` unaugmented baseline, `A1` geometric, `A2` photometric, `A3` combined) using two-stage transfer learning on ImageNet-pretrained **EfficientNetB0** (`96` primary + `72` single-operation ablation + `24` border-padding mitigation [`A1_constant`, `A1_reflect`] + `48` extended 40-epoch convergence runs), **MobileNetV2** (`96` runs), and **ResNet50V2** (`48` runs) — **384 controlled runs total** — complemented by **Grad-CAM visual attribution** (`results_gradcam/`).
4. **Perform cluster-aware statistical inference** using paired **object-level cluster bootstrap** (B = 2,000 resamples at the physical object-group level), Holm step-down multiple-testing correction, and paired Wilcoxon signed-rank / Friedman tests.

---

## Repository Structure

```text
waste-augmentation-leakage-eval/
├── common.py                   # Shared constants, aspect-preserving letterbox (224x224), disk cache, metrics
├── make_manifest.py            # Step 1: MD5 audit, Union-Find object grouping, split manifests & leakage assertions
├── train.py                    # Step 2: Two-stage transfer learning (EfficientNetB0/MobileNetV2/ResNet50V2), augmentation & ablation
├── analyze.py                  # Step 3: Pooled Macro-F1, object-level cluster bootstrap (B=2000), plots & CSVs
├── gradcam_viz.py              # Step 4: Grad-CAM visual attribution across protocols & padding modes
├── augmentation_examples.py    # Visual comparison grid generator for augmentation strategies (A0–A3)
├── requirements.txt            # Python package dependencies
├── LICENSE                     # MIT License
├── README.md                   # Documentation and reproduction guide
├── manifests/                  # Pre-generated manifest.csv, splits.json, leakage_report.csv (from Step 1)
└── notebooks/                  # Kaggle dual-GPU (2x Tesla T4) execution notebooks
    ├── 01_main_experiment_part1.ipynb
    ├── 02_main_experiment_part2.ipynb
    ├── 03_ablation_study.ipynb
    ├── 04_sensitivity_40epochs.ipynb
    ├── 05_sensitivity_40epochs_complete.ipynb
    ├── 06_padding_mode_mitigation.ipynb
    ├── 07_cross_arch_mobilenetv2.ipynb
    └── 08_cross_arch_resnet50v2_and_gradcam.ipynb
```

| Script | Purpose | Requires TensorFlow / GPU |
| :--- | :--- | :---: |
| `common.py` | Dataset discovery, median-border letterbox padding (`224×224`), `.npy` cache, confusion-matrix metrics | No |
| `make_manifest.py` | Non-destructive MD5 audit, Union-Find group merging, 4-fold × 3-seed split generation, zero-leakage assertions | No |
| `train.py` | Two-stage transfer learning (`--backbone efficientnetb0 \| mobilenetv2 \| resnet50v2`), augmentation, padding mitigation (`A1_constant`, `A1_reflect`), ablation | Yes (except `--dry_run`) |
| `analyze.py` | Inter-run summaries, paired Wilcoxon/Friedman + Holm correction, object-level cluster bootstrap, figures | No |
| `gradcam_viz.py` | Leak-free Grad-CAM comparison across `Per-Image A0`, `Per-Object A0`, `A1 (nearest)`, and `A1_constant` | Yes |
| `augmentation_examples.py` | Generates a 300-DPI 4×4 visual comparison grid of strategies `A0`–`A3` (`Figure 2`) | Yes |

---

## Dataset

All experiments use the public Indonesian waste bank image repository hosted on Kaggle (**2,935 photographs** across **16 subcategories** and **148 physical object folders**, aggregated into four material classes: `kaca` / glass, `kertas` / paper, `logam` / metal, and `plastik` / plastic):

- **Kaggle Dataset:** [`muhammadshandyalll/dataset-sampah-penelitian`](https://www.kaggle.com/datasets/muhammadshandyalll/dataset-sampah-penelitian)

Download and extract the dataset locally (or attach it directly as an input dataset in Kaggle Notebooks). `make_manifest.py` automatically locates the folder containing the four class directories (`kaca`, `kertas`, `logam`, `plastik`) without modifying any original image files.

---

## Installation

Python 3.10+ (tested on Kaggle Notebooks with Python 3.13, TensorFlow/Keras 2.20.0, and 2 × NVIDIA Tesla T4 GPUs):

```bash
pip install -r requirements.txt
```

> **Note:** `make_manifest.py`, `analyze.py`, and `train.py --dry_run` run on CPU without TensorFlow installed.

---

## Reproducing the Experiments

Set the dataset path `DATA_DIR` and output working directory `WORK_DIR`:

```bash
DATA_DIR=/kaggle/input/dataset-sampah-penelitian
WORK_DIR=./work
```

### 1. Dataset Integrity Audit & Leakage-Free Split Generation

```bash
python make_manifest.py --data_dir "$DATA_DIR" --out_dir "$WORK_DIR" --k 4 --seeds 0 1 2 --val_frac 0.15
```

Generated artifacts in `$WORK_DIR` (deterministic given fixed seeds `0, 1, 2`):
- `manifest.csv` — Master table of all 2,935 images (`path`, `cls`, `sub`, `obj`, `md5`, `width`, `height`, merged `group`, duplicate/conflict flags, and fold assignments).
- `splits.json` — Exact `train`, `val`, and `test` index lists for every `(protocol, seed, fold)` combination.
- `leakage_report.csv` — Automated assertion summary verifying `0.0%` shared object groups and `0.0%` identical MD5 files across splits under the `group` protocol (versus `100.0%` object overlap under the `image` protocol).
- `duplicates.csv`, `audit_report.json`, `image_resolution_summary.csv`, `class_distribution.png`.

*(Optional pipeline smoke test without GPU/TensorFlow)*:
```bash
python train.py --work_dir "$WORK_DIR" --dry_run
python analyze.py --work_dir "$WORK_DIR" --results_name results_dry
```

### 2. Primary Full-Factorial Experiment (96 Runs)

Evaluates 2 splitting protocols (`image`, `group`) × 4 augmentation strategies (`A0`, `A1`, `A2`, `A3`) × 4 folds × 3 seeds = **96 runs**:

```bash
python train.py --work_dir "$WORK_DIR" --protocols image group --strategies A0 A1 A2 A3 --seeds 0 1 2
```

- **Resumable execution:** Completed runs in `$WORK_DIR/results/runs/*.json` are skipped automatically. Use `--max_runs N` to cap runs per session on time-limited cloud environments.
- **Parallel multi-GPU execution (e.g., 2 × T4 GPUs):** See `notebooks/01_main_experiment_part1.ipynb` and `notebooks/02_main_experiment_part2.ipynb`.

### 3. Per-Operation Geometric Ablation Study (72 Runs)

Isolates individual geometric transformations (`G_flip`, `G_rot15`, `G_rot90`, `G_rot360` [±180°], `G_zoom`, `G_trans`) under the leakage-free `group` protocol across 4 folds × 3 seeds = **72 runs**:

```bash
python train.py --work_dir "$WORK_DIR" \
  --protocols group \
  --strategies G_flip G_rot15 G_rot90 G_rot360 G_zoom G_trans \
  --seeds 0 1 2
```

### 4. Statistical Aggregation & Cluster Bootstrap Inference

Computes inter-run summaries, paired Wilcoxon signed-rank and Friedman tests with Holm adjustment, and pooled out-of-fold Macro-F1 with 95% confidence intervals via object-level cluster bootstrap (B = 2,000):

```bash
python analyze.py --work_dir "$WORK_DIR" --B 2000 --seed 12345
```

Generated outputs in `$WORK_DIR/analysis/`:
- `paper1_results_all_runs.csv` — Complete per-run metrics, epoch counts, and wall-clock runtime.
- `summary_by_protocol_strategy.csv` — Inter-run `Mean ± SD` (n = 12) and `sec_per_epoch`.
- `bootstrap_summary.csv` — Pooled Macro-F1 (95% CI), paired difference vs. `A0` (95% CI), `p_boot`, and Holm-adjusted `p_holm`.
- `leakage_gap.csv` — Score inflation (`Macro-F1_image − Macro-F1_group`) with 95% cluster bootstrap CIs.
- `interaction.csv` — Protocol × augmentation interaction estimates.
- `paired_tests.csv` — Paired Wilcoxon signed-rank and omnibus Friedman test results.
- `per_class_pooled.csv` — Pooled per-class F1-scores across material categories.
- Figures: `augmentation_performance_summary.png`, `best_group_confusion_matrix.png`, `best_run_learning_curves.png`.

### 5. Extended Fine-Tuning Sensitivity Analysis (40 Epochs, lr = 1e-4, 48 Runs)

```bash
mkdir -p ./work_long
cp "$WORK_DIR/manifest.csv" "$WORK_DIR/splits.json" "$WORK_DIR/config.json" ./work_long/

python train.py --work_dir ./work_long \
  --protocols image group \
  --strategies A0 A1 \
  --seeds 0 1 2 \
  --epochs_ft 40 \
  --lr_ft 1e-4

python analyze.py --work_dir ./work_long --B 2000 --seed 12345
```

### 6. Generating Augmentation Visual Examples (`Figure 2`)

```bash
python augmentation_examples.py --data_dir "$DATA_DIR" --cls plastik --out ./augmentation_strategy_examples.png --dpi 300
```

---

## Summary of Key Findings

| Strategy | Transformation Parameters | Per-Image Split Macro-F1 (95% CI) | Per-Object Split Macro-F1 (95% CI) | Leakage Gap (95% CI) |
| :--- | :--- | :---: | :---: | :---: |
| **A0** (Baseline) | None | **0.869** (0.839–0.893) | **0.665** (0.606–0.714) | **0.204** (0.167–0.245) |
| **A1** (Geometric) | Horizontal flip; rot ±15°; zoom ±15%; trans ±10% | 0.782 (0.737–0.819) | 0.620 (0.561–0.668) | 0.163 (0.132–0.197) |
| **A2** (Photometric) | Brightness ±20%; contrast ±20% | 0.863 (0.832–0.888) | **0.666** (0.609–0.714) | 0.197 (0.165–0.237) |
| **A3** (Combined) | All geometric + photometric operations (`A1 + A2`) | 0.784 (0.740–0.819) | 0.613 (0.555–0.661) | 0.171 (0.140–0.205) |

---

## License & Citation

This code is released for academic reproducibility under the [MIT License](LICENSE). If you use these split manifests, audit scripts, or findings in your research, please cite our article (citation details will be updated upon publication) and the original Kaggle dataset creator (`muhammadshandyalll/dataset-sampah-penelitian`).
