# Final LR/RF test evaluation and three-model plots

`run_baseline_evaluation.py` fits the locked logistic-regression (LR) and
random-forest (RF) baselines and evaluates them once on the held-out test set.
It reuses `read_features`, `load_lab`, and `FeaturePrep` from
`cbc_model/prediction/ngboost_model.py`, so the eligible `stable_{lab}` rows,
feature order, count handling, median imputation, and missingness indicators are
identical to the NGBoost pipeline.

## Fixed settings

LR settings are fixed directly in the script: HGB `C=0.1`, WBC `C=0.1`, and
PLT `C=1`. RF uses 100 trees, `max_features="sqrt"`, and `random_state=7400`.
The script does not read tuning CSVs or select parameters at runtime.

The reviewed RF choices are:

| Lab | max_depth | min_samples_leaf |
| --- | ---: | ---: |
| HGB | 20 | 20 |
| WBC | 20 | 10 |
| PLT | 20 | 20 |

## Training protocol

LR and RF fit `FeaturePrep` and the classifier on the official **train split
only**. Official validation is not added to training, and test is loaded only
for final prediction and metrics. This matches the NGBoost protocol at the
official-split level: `run_component_validation.py` uses only official train
for model development (inner-train fitting and inner-val early stopping), while
official validation is monitoring-only and official test is evaluation-only.
LR/RF have no early-stopping step, so they use all official train rows.

## Check and run

The quick configuration check does not read clinical data or fit a model:

```bash
python run_baseline_evaluation.py --check-config
```

Run the final evaluation from the repository root:

```bash
python run_baseline_evaluation.py /absolute/path/to/cbc \
  --out-dir baseline_evaluation
```

`/absolute/path/to/cbc` must contain `analysis_table.parquet` and
`feature_columns.json`, as produced by `run_preprocess.py`.

## Outputs

The output directory contains:

- `baseline_test_metrics.csv`: exactly six rows (LR/RF x HGB/WBC/PLT), with
  test AUROC, average precision (`ap`), and Brier score, plus sample and setting
  metadata.
- `baseline_test_predictions.csv`: snapshot keys, subject, lab, model, true
  `stable_{lab}` label, and predicted probability for every evaluated row.
- `baseline_test_roc.png`: test ROC curves.
- `baseline_test_pr.png`: test precision-recall curves.
- `baseline_test_calibration.png`: test calibration curves using ten
  equal-frequency bins.

The script deliberately has no option to tune on test or to choose parameters
from test metrics.

## Plot without training

`plot_model_comparison.py` is the independent plotting entry point. It reads
the cached LR/RF predictions and metrics plus aggregate NGBoost coordinates;
it does not load the analysis table, fit preprocessing, or train a model.

From the repository root:

```bash
python plot_model_comparison.py \
  --ngboost-curves ../副本ngboost_test_curves.xlsx \
  --out-dir baseline_evaluation
```

The default cached inputs are
`baseline_evaluation/baseline_test_predictions.csv` and
`baseline_evaluation/baseline_test_metrics.csv`. Override them with
`--predictions` and `--metrics`; use `--prefix` to change the new filenames.
The command creates `three_model_test_roc.png`, `three_model_test_pr.png`, and
`three_model_test_calibration.png`, leaving the original baseline figures
untouched.

The workbook must contain the `ngboost_test_curves` sheet with all nine
curve/lab groups (ROC, PR, calibration x HGB, WBC, PLT). Coordinates undergo
explicit numeric conversion and checks for missing values, bounds, point count,
and order. PR coordinates are plotted exactly as supplied: no endpoint is
invented, and AP is not recomputed from downsampled coordinates.

NGBoost legend values are the frozen final-test metrics recorded for this
benchmark: HGB AUROC/AP/Brier `0.8061/0.9609/0.0907`, WBC
`0.7579/0.9147/0.1409`, and PLT `0.8137/0.9661/0.0916`. LR/RF legend values are
read from the cached metric CSV only after they are recomputed from the cached
predictions and shown to match.

LR/RF calibration is recomputed with ten equal-frequency bins. The NGBoost
workbook contains aggregate calibration coordinates but does not establish its
binning strategy, so the combined calibration title intentionally makes no
claim that all three models use equal-frequency bins. The three labs use their
own eligible test-row sets; within each lab the LR and RF cached labels and
sample sizes match, while the aggregate NGBoost workbook cannot independently
prove row-level sample identity.
