# Out-of-Distribution Generalization in Satellite Land Cover Classification

**Course:** CSCI 3052U: Machine Learning I  
**Team:** SixtyFive.AI  
**Milestone:** 6 — Final Project

[Presentation recording](https://youtu.be/aNuMVN6ef1k) | [Main results](#milestone-5-results-summary) | [Quick start](#quick-start)

## Quick Start

Regenerate the main tables and comparison figure from the committed experimental metrics. **No dataset download, GPU, PyTorch installation, or model retraining is required.**

Clone the repository:

```bash
git clone https://github.com/Rayan-RK/CSCI3052U-Project-TeamSixtyFive.git
cd CSCI3052U-Project-TeamSixtyFive
```

Use Python 3.11 and create an isolated environment. On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-reproduce.txt
.\.venv\Scripts\python.exe src/reproduce_results.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-reproduce.txt
.venv/bin/python src/reproduce_results.py
.venv/bin/python -m unittest discover -s tests -v
```

The single result-regeneration entry point, after activating the environment, is `python src/reproduce_results.py`.

> **Milestone 6 verification:** The main results table and comparison graph were successfully regenerated from a fresh clone using the pinned dependencies in `requirements-reproduce.txt`. All 12 aggregate metric summaries matched the historical results, and all six automated tests passed in an isolated Windows Python 3.11 environment.

## Project Overview

This project investigates how geographic domain shift affects satellite land-cover classification using the EuroSAT Sentinel-2 dataset. Models are trained on scenes assigned to Western and Central European development regions (`N = 17,580`) and evaluated on a country-separated geographic out-of-distribution (OOD) test set covering Southern and Eastern Europe (`N = 6,231`).

The primary evaluation metric is Macro-F1, which gives equal weight to each land-cover class despite regional class-frequency shifts.

Satellite land-cover classification has applications in environmental monitoring, agricultural planning, urban development, and natural resource management. However, models trained on imagery from one geographic region may struggle when deployed in regions with different climatic conditions, vegetation patterns, and land-use characteristics.

This project investigates the extent to which conventional machine learning and deep learning approaches can generalize under such geographic distribution shifts.

## Research Objectives

The primary objective of this project is to evaluate the
generalization capabilities of machine learning models under
geographic distribution shift.

Specifically, this project aims to:

- Quantify the performance degradation of classification models
  when evaluated on geographically unseen regions.
- Compare conventional machine learning approaches with
  transfer learning-based deep learning architectures.
- Investigate the contribution of spatial resolution, pretrained
  representations, data augmentation, and class-weighted loss
  to out-of-distribution generalization.
- Evaluate model sensitivity to image perturbations and
  geographic boundary proximity.
- Identify land-cover classes that are particularly susceptible
  to geographic distribution shift.

## Geographic Partitioning Methodology

Unlike conventional random dataset partitioning, this project
uses country-level geographic separation to evaluate model
generalization across distinct European regions.

Country assignments are derived from geographic metadata
associated with the EuroSAT multispectral imagery and Natural
Earth administrative boundaries. The corresponding RGB images
are then assigned to their respective geographic partitions
using their sample identifiers.

Western and Central European samples constitute the development
set, while Southern and Eastern European samples constitute the
geographic OOD test set.

The development set is further divided into training (80%) and
validation (20%) subsets using stratified random sampling to
preserve class proportions.

Hyperparameter selection is performed using development
validation performance, while the geographically separated
test set is used for OOD evaluation.

## Dataset

We use [EuroSAT v2](https://zenodo.org/records/7711810), containing 27,000 paired RGB and multispectral Sentinel-2 patches across 10 land-cover classes. The implemented models use the **RGB images only**. The saved geographic manifest excludes 3,189 patches from modelling: 2,074 outside the selected study regions and 1,115 with unresolved country or border/coast assignments.

- Expected RGB path: `data/EuroSAT_RGB/EuroSAT_RGB/`
- Saved geographic metadata: `outputs/geotiff_metadata.csv`
- Saved experiment manifest: `outputs/geographic_manifest_rebuilt.csv`

Raw imagery is excluded from Git. EuroSAT v2 on Zenodo is the dataset release used for project attribution and the historical RGB/multispectral EDA. For model reproduction, `src/run_milestone5.py` separately downloads the RGB archive from the DFKI distribution endpoint (`https://madm.dfki.de/files/sentinel/EuroSAT.zip`) and extracts it when the expected RGB directory is absent. Rebuilding the geographic manifest additionally requires [Natural Earth Admin 0 Countries, 1:10m](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/) at `data/natural_earth/ne_10m_admin_0_countries/`. The saved manifest is already committed, so this boundary dataset is not required merely to rerun the Milestone 5 model pipeline.

## Repository Structure

- `notebooks/`: exploratory data analysis, baseline reproduction, and visualizations.
- `src/`: geographic manifest construction, baselines, result aggregation, and the Milestone 5 pipeline.
- `outputs/`: committed metadata, manifests, raw metrics, experiment logs, and figures.
- `reports/`: milestone proposals, progress materials, and the Milestone 5 results report.
- `requirements.txt`: partially pinned dependencies for full training and data preparation.
- `requirements-reproduce.txt`: pinned direct dependencies for lightweight result regeneration and testing.
- `tests/`: automated checks for manifest integrity, experimental consistency, and result regeneration.

## Environment Setup

Python 3.11 is recommended, matching the historical Milestone 5 environment.

### Lightweight Result Regeneration (Recommended)

Follow the [Quick Start](#quick-start) to install the pinned direct dependencies in `requirements-reproduce.txt`. This environment was successfully tested on Windows using Python 3.11. Transitive dependencies are not fully locked. The macOS and Linux commands are provided for convenience and have not been independently verified.

### Full Experimental Environment (Optional)

For model training, data preparation, or exploratory analysis, create a separate Python 3.11 environment and activate it before installing:

```bash
python -m pip install -r requirements.txt
```

The historical run used Python 3.11.9 and PyTorch 2.6.0+cu124 on NVIDIA CUDA hardware. The current training dependency list is partially pinned using available installed versions; it does not reconstruct the complete historical environment. Users may need a platform-specific CPU or CUDA PyTorch build. Full dependency installation and fresh-clone retraining have not been verified.

To verify full-environment imports and record installed versions:

```bash
python -c "import numpy, pandas, scipy, sklearn, torch, torchvision, PIL, matplotlib, rasterio, albumentations, shapefile, shapely, pyproj; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m pip freeze
```

## Data Preparation (Optional for Full Training)

The saved metrics and manifest are sufficient for lightweight result regeneration. The following steps are only needed for dataset-dependent experiments or EDA.

1. For the model scripts, place the RGB class directories under `data/EuroSAT_RGB/EuroSAT_RGB/`, or allow `src/run_milestone5.py` to download its expected RGB archive from the DFKI endpoint on first run.
2. The EDA notebook uses different default roots: `data/EuroSAT_RGB/` for RGB and `data/EuroSAT_MS/` for multispectral data, with the class directories immediately inside each root. These defaults can be overridden with the `EUROSAT_RGB_DIR` and `EUROSAT_MS_DIR` environment variables. The current notebook writes generated files to `outputs/eda/`; it does not regenerate the historical root-level `outputs/` artifacts in place.
3. The EDA notebook's default boundary path is `data/naturalearth/ne_10m_admin_0_countries.shp` and can be overridden with `EUROSAT_COUNTRIES_SHP`.
4. To rebuild the committed geographic manifest, obtain Natural Earth Admin 0 Countries 1:10m and extract its shapefile components into `data/natural_earth/ne_10m_admin_0_countries/`, then run:

```powershell
python src/build_geographic_manifest.py
```

This writes `outputs/geographic_manifest_rebuilt.csv`. The committed manifest can be used directly for the recorded experiments.

## Models and Experimental Configuration

The committed experiment compares:

1. **Majority-Class Baseline:** `DummyClassifier(strategy="most_frequent")`.
2. **PCA + Random Forest:** RGB images resized to 16×16, flattened, reduced to 100 PCA components, and classified by a class-balanced Random Forest. The selected forest uses 400 trees, `max_depth=None`, and `max_features="sqrt"`.
3. **ResNet-18:** an ImageNet-pretrained torchvision ResNet-18 fine-tuned on 64×64 RGB inputs with random horizontal/vertical flips, ±15° rotation, ImageNet normalization, class-weighted cross-entropy, AdamW, and cosine learning-rate decay. The selected configuration uses learning rate `3e-4`, batch size 64, weight decay `1e-5`, and 15 final epochs.

The fixed development split seed is 42. Final training seeds are `42, 100, 2026, 777, 999`. Hyperparameters and run settings are recorded in `outputs/m5_tuning_records.csv` and `outputs/m5_experiment_log.csv`.

The ResNet code uses `torchvision.models.ResNet18_Weights.DEFAULT`. On first use, torchvision may download pretrained ImageNet weights unless they are already in the local PyTorch cache. Internet access is therefore required for both the automatic RGB download and uncached pretrained weights.

## Reproducing the Main Results

### Saved-Result Regeneration (Recommended)

After installing `requirements-reproduce.txt` and activating the environment, run from the repository root:

```bash
python src/reproduce_results.py
```

The script reads `outputs/m5_raw_per_seed.csv` and regenerates aggregate statistics, 95% confidence intervals, geographic performance declines, and the main comparison figure. It verifies all 12 aggregate metric summaries against the historical Milestone 5 table within the numerical tolerance of ±0.000051.

Generated files:

- `outputs/reproduced/main_results.csv`
- `outputs/reproduced/model_comparison_ci.png`

The original Milestone 5 metrics remain unchanged. Generated figure files may differ across environments.

### Automated Tests

```bash
python -m unittest discover -s tests -v
```

All six tests passed in the isolated Windows Python 3.11 environment using the pinned regeneration dependencies (2.172 seconds). The tests cover expected models and seed counts, manifest counts and unique identifiers, geographic separation, valid metric ranges, duplicate model-seed pairs, agreement with historical aggregate results, and generation of expected output files.

### Full Experimental Training (Optional)

The historical pipeline writes directly to `outputs/` and may overwrite committed Milestone 5 artifacts. Run it only in a separate clone with the full training environment installed:

```bash
python -u src/run_milestone5.py
```

This is the full training and evaluation command, not the lightweight result-regeneration command. It requires RGB imagery, compatible training dependencies, and suitable compute resources. It performs:

1. Twelve validation-only hyperparameter trials for PCA + Random Forest and twelve for ResNet-18 (`E001–E024`).
2. Five-seed evaluation of the majority baseline, tuned PCA + Random Forest, and tuned ResNet-18 (`E025–E039`).
3. Per-class error analysis, high-confidence error export, and confusion matrices.
4. Learning-rate and border-buffer sensitivity, perturbation robustness, and component ablations (`E040–E047`).

### Country-Grouped Validation (Optional)

In response to peer feedback, a five-fold country-grouped validation script was implemented for PCA + Random Forest. With the necessary training dependencies and RGB imagery, run:

```bash
python src/run_grouped_validation.py
```

All five folds were successfully generated. Fold 3 lacks HerbaceousVegetation validation samples, illustrating the class-distribution challenges of geographic grouping. The subsequent RGB download from the DFKI endpoint timed out, so full grouped training and its performance remain unverified. No new grouped-validation scores are claimed.

### Historical Experimental Artifacts

Expected primary outputs include:

- `outputs/m5_main_results.csv`: authoritative aggregate results table.
- `outputs/m5_fig1_model_comparison_ci.png`: authoritative primary comparison figure.
- `outputs/m5_raw_per_seed.csv`: per-seed metrics used in the aggregate table.
- `outputs/m5_tuning_records.csv` and `outputs/m5_experiment_log.csv`: tuning and run records.
- `outputs/m5_uncertainty_stats.json`: statistical comparisons and bootstrap interval.
- `outputs/m5_per_class_f1.csv`, `outputs/m5_error_analysis_samples.csv`, and `outputs/m5_confusion_matrices.png`: error analysis.
- `outputs/m5_robustness.csv`, `outputs/m5_border_buffer_sensitivity.csv`, and `outputs/m5_ablation.csv`: supporting analyses.
- `outputs/m5_environment_meta.json`: historical execution metadata.

Earlier baseline entry points remain available:

```powershell
python src/baseline.py
python src/run_rgb_baseline.py
python src/combine_results.py
```

## Milestone 5 Results Summary

All models used the same saved development/OOD sample memberships. Hyperparameter tuning used a stratified 80/20 development split (`n = 14,064/3,516`), and final OOD evaluation used 6,231 samples.

| Model | Dev Val Accuracy | Dev Val Macro-F1 | Geographic OOD Accuracy | Geographic OOD Macro-F1 |
|---|---:|---:|---:|---:|
| Majority-Class Baseline | 0.1359 ± 0.0000 | 0.0239 ± 0.0000 | 0.0913 ± 0.0000 | 0.0167 ± 0.0000 |
| PCA + Random Forest (400 trees) | 0.7157 ± 0.0028 | 0.6997 ± 0.0027 | 0.4481 ± 0.0022 | 0.4374 ± 0.0024 |
| **ResNet-18 (64×64)** | **0.9902 ± 0.0008** | **0.9903 ± 0.0008** | **0.8809 ± 0.0046** | **0.8561 ± 0.0054** |

Values are mean ± sample standard deviation across five fixed training seeds.

![Historical model comparison with confidence intervals](outputs/m5_fig1_model_comparison_ci.png)

Evidence-based interpretation:

- ResNet-18 has the highest saved geographic OOD Macro-F1: `0.8561 ± 0.0054`, compared with `0.4374 ± 0.0024` for PCA + Random Forest.
- In seed-42 ablations, reducing ResNet input resolution to 16×16 lowered OOD Macro-F1 by 0.2527, and removing ImageNet pretraining lowered it by 0.1479. These single-seed ablations are supporting evidence, not repeated causal estimates.
- The weakest seed-42 OOD class is `Pasture` (F1 0.5263, support 54). Border-distance filtering changed seed-42 OOD Macro-F1 only slightly over the tested 0–10 km thresholds, but this does not establish complete spatial independence.

Full tables and interpretation are in `reports/milestone5_results.md`.

## Reproducibility and Limitations

- The implemented models use RGB imagery, not the available 13-band multispectral representation.
- Development countries (Western/Central) and OOD countries (Southern/Eastern) are disjoint in the saved manifest. Within development, however, Milestone 5 used one stratified random 80/20 train/validation split instead of the originally proposed geographic-grouped validation. Complete prevention of spatial leakage has not been established.
- All model runs use fixed seeds (`SPLIT_SEED = 42`; final seeds `[42, 100, 2026, 777, 999]`). These repeated seeds measure training variability on one fixed split, not variation across independently sampled geographic domains.
- The OOD class distribution is uneven; for example, `Pasture` has only 54 OOD samples.
- Original M5 metadata records Git commit `0668fe9`, which predates the commit adding `src/run_milestone5.py`. The experiments were therefore run from an uncommitted or otherwise incompletely captured source state. The exact original uncommitted state cannot be fully established, and the historical metadata has not been altered.
- Raw datasets and model checkpoints are excluded from Git. The committed CSV and PNG artifacts preserve the submitted results, but a successful fresh-clone full training run has not been documented just yet.

- All six automated tests passed in an isolated Windows Python 3.11 environment. The main results table and comparison graph were successfully regenerated from a fresh clone using the pinned direct dependencies in `requirements-reproduce.txt`.
- Country-grouped validation was implemented and five folds were generated, but full grouped training was blocked by the dataset download timeout.
- The regeneration dependencies have pinned direct versions; full training dependencies remain partially pinned and their compatibility has not been fully verified.

## External Data, Models, and Software

- **EuroSAT:** Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*; project data are accessed through [EuroSAT v2 on Zenodo](https://zenodo.org/records/7711810). Consult the dataset record and Copernicus Sentinel data terms for attribution and reuse conditions.
- **Natural Earth:** [Admin 0 Countries, 1:10m cultural vectors](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/) are used to map saved patch coordinates to countries and study regions.
- **ResNet-18:** He, Zhang, Ren, and Sun, *Deep Residual Learning for Image Recognition* (CVPR 2016).
- **ImageNet weights and implementation:** the model uses PyTorch and torchvision's `resnet18` implementation with `ResNet18_Weights.DEFAULT`. See the [torchvision model documentation](https://pytorch.org/vision/stable/models.html) for weight metadata and preprocessing conventions.
- Repository code is released under the root `LICENSE`. External datasets, pretrained weights, and third-party packages retain their own terms.
