# Spatial statistics for lung cancer subtype prediction

This repository contains the code for predicting lung adenocarcinoma versus
squamous cell carcinoma from the spatial distribution of cancer and stromal
cells. We compare subtype prediction across the BOMI1 and BOMI2 cohorts and
across three sources of BOMI2 cell coordinates (Cellpose, CellProfiler and inForm).

The analysis computes spatial features for each tissue core and aggregates them
by patient for subtype prediction. Cell tables encode stroma as `0` and cancer
as `1`. Raw cell counts are used only for quality control.

## Data

The cell tables and patient metadata are supplied separately. The raw cell
tables used in the analysis are

- `data/raw/BOMI1_cells_all.csv`
- `data/raw/BOMI2_all_cells_TIL.csv`
- `data/raw/cellprofiler_extracted_cells.csv`
- `data/raw/cellpose_extracted_cells.csv`

Prepared tables go in `data/interim/` and reference labels in `data/reference/`.
Set the cohort paths in `InternalPaths` and `ExternalPaths` in
`spatial_data_pipeline.py`. Some sample metadata and fixed train/test splits
default to locations under `../multiplex_dataset/`.

## Running the analysis

From the repository root, activate your Python environment and run the subtype
prediction and cohort-mixing experiments with

```bash
python spatial_statistics5.py
```

| Setting | Default |
| --- | --- |
| Internal source | BOMI2 Cellpose |
| External coordinate scale | `2.0` |
| Minimum cells per core | 100 total, 30 cancer, 30 stroma |
| Feature selection | On |
| Hyperparameter tuning | On |
| Feature alignment | Off |
| Feature direction policy | `none` |
| Learning curves | Off |

The runner reuses cached core metrics when they contain the required features.
Common options include

```bash
# Recompute spatial features for both cohorts
python spatial_statistics5.py --recompute-internal-metrics --recompute-external-metrics

# Fit models with all features
python spatial_statistics5.py --no-feature-selection

# Run nested cross-validation on the internal training cohort
python spatial_statistics5.py --nested-cv-only

# Include learning curves
python spatial_statistics5.py --run-learning-curve
```

For the full set of options, run `python spatial_statistics5.py --help`.
To regenerate masked and filtered cell tables, configure the source paths in
`prepare_spatial_inputs.py` and run `python prepare_spatial_inputs.py`.

The [domain-shift analysis](docs/domain_shift_feature_panel.md) describes cell
thinning and feature-panel matching. When designing subtype-specific corrections,
use only the training patients’ labels.

## Code organization

| File | Purpose |
| --- | --- |
| `spatial_statistics5.py` | Experiment runner and model evaluation |
| `spatial_metrics.py` | Spatial feature implementations and active feature schema |
| `spatial_data_pipeline.py` | Input paths, metric caching, and patient tables |
| `spatial_utils.py` | Preprocessing, QC, aggregation, and feature selection helpers |
| `spatial_artifact_utils.py` | Predictions, summaries, and feature-importance artifacts |
| `spatial_learning_curves.py` | Subsampling, learning-curve evaluation, and plots |
| `prepare_spatial_inputs.py` | Cell-table preparation |
| `make_cellpose_matched_to_external_v2.py` | Cell thinning and cohort matching |
| `compare_pointclouds.py` | Pairwise segmentation point-cloud comparisons |
| `compare_cohort_metric_distributions.py` | Cohort feature-distribution comparisons |
| `tests/` | Automated helper and regression tests |

The `plot_*.py` and `make_*.py` scripts produce the analysis and paper figures.
Definitions of the spatial estimators are in the
[metric implementation notes](docs/spatial_metric_implementation_notes.md).

## Results

The runner writes core-level feature tables and evaluation summaries to
`outputs/metrics/`, including `cohort_mixing_summary.csv` and the nested
cross-validation results. Patient predictions go in `outputs/predictions/` and
feature importances in `outputs/feature_importance/`. Learning-curve tables and
plots are in `outputs/learning_curves/`. The comparison and plotting scripts
write to `outputs/comparisons/`, `outputs/figures/` and `outputs/qc/`.

## Tests

```bash
python -m pytest tests
```
