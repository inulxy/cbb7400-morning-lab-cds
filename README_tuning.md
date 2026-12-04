# Train/validation tuning scripts

Both scripts use the project's `ngboost_model.py` data pipeline (`FeaturePrep`,
`load_lab`, and `read_features`) and request only `train` and `val`—never `test`.

Run the complete searches and automatically draw all figures:

```bash
python run_logistic_regression.py --tune --data-dir /absolute/path/to/cbc
python run_random_forest.py --tune --data-dir /absolute/path/to/cbc
```

Each fit immediately checkpoints AUROC, average precision (AP), and Brier score
to CSV at full Python float precision. Selection uses unrounded validation AUROC.
Continue an interrupted run (existing CSV rows are skipped) with:

```bash
python run_logistic_regression.py --tune --resume --data-dir /absolute/path/to/cbc
python run_random_forest.py --tune --resume --data-dir /absolute/path/to/cbc
```

Regenerate figures without training:

```bash
python run_logistic_regression.py --plot-only
python run_random_forest.py --plot-only
```

Add `--output-dir DIR` to change the default `tuning_results/` location. LR
evaluates `C = .01, .1, 1, 10`. RF evaluates the complete
`depth = 8, 12, 16, 20` by `leaf = 10, 20, 50` grid using 100 trees,
`max_features="sqrt"`, and `random_state=7400`.

Outputs are `lr_validation_search.csv`, `lr_c_vs_auroc.png`,
`rf_validation_search.csv`, `rf_depth_vs_auroc.png`, and
`rf_validation_heatmap.png`.
