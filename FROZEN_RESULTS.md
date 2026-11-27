# Frozen results: NGBoost component models (prediction layer)

The prediction-layer results in the report come from one set of trained models, frozen on
2026-11-26. This file records which models they are, their test results and where they came from.
It holds no data.

The frozen files themselves (models, predictions, metrics) are **not in this repository**. They are
derived from MIMIC-IV row-level data, so they stay on credentialed machines, outside git and outside
synced folders (iCloud, Dropbox, ...). On the machine that holds them they are in
`~/mimic_outputs/model_revision/`, read-only, with a full checksum list (`SHA256SUMS`, 53 files) and a
copy of this note (`FROZEN.md`). To check a copy:

    cd ~/mimic_outputs/model_revision
    shasum -a 256 -c SHA256SUMS

Do not retrain to replace these models. The final NLL models were trained before the tree seed was
fixed, so a retrain with the current code gives slightly different numbers. Teammates with MIMIC
access can regenerate a comparable set with the scripts in section 6 of the README.

## Final models

| Component | Distribution | Loss | Learning rate | Depth | Rounds | Test AUROC | Test AP | Test Brier | Test NLL |
|---|---|---|---|---|---|---|---|---|---|
| Hgb | Normal | NLL | 0.01 | 5 | 1,373 | 0.8061 | 0.9609 | 0.0907 | 0.9333 |
| WBC | LogNormal | NLL | 0.01 | 3 | 3,174 | 0.7579 | 0.9147 | 0.1409 | 1.7791 |
| PLT | LogNormal | NLL | 0.01 | 5 | 2,274 | 0.8137 | 0.9661 | 0.0916 | 4.6689 |

Panel (minimum of the three P(stable)): test AUROC 0.7374, AP 0.8227. Test set: 110,016 (Hgb),
107,706 (WBC) and 106,761 (PLT) patient-nights; 102,114 panels.

## What is frozen

| Group | Files |
|---|---|
| Final models (NLL) | `ngboost_<lab>.pkl` (dict: `model`, `n_rounds`, `prep` = fitted missing-value handling, `settings`) |
| Predictions for the decision layer | `<lab>_predictions.parquet` (val and test: `hadm_id`, `snapshot_time`, `split`, `p_ngboost_<lab>`, `pred_mean_<lab>`, `pred_sd_<lab>`) |
| Settings and tuning | `best_params.json`, `tuning_grid.csv`, tuning logs |
| Metrics and loss curves | `component_metrics.csv`, `metrics_<lab>.csv`, `panel_ranking_metrics.csv`, `loss_curve_<lab>.csv/.png`, `loss_curves.png`, `final_<lab>.log` |
| Sensitivity analysis (CRPS) | `crps/` (final CRPS models, same layout), `best_params_crps.json`, `tuning_grid_crps.csv`, `score_comparison.csv`, `dist_loss_comparison.csv`, logs |

Not frozen, because the scripts regenerate them from the frozen predictions: calibration plots,
the Jiang et al. evaluation (`jiang_*`) and the target-distribution plot.

For LogNormal components, `pred_mean` and `pred_sd` are the moments of the predicted distribution
and are extremely large for a few rows with a very wide prediction. Use the median or quantiles
when a point value is needed (see `evaluate_jiang_metrics.py`).

## Checksums of the main files (SHA-256)

```
ea762b9c7dcfeb800b1a23aa754aa487364a71e74e6f0461c507c041bd055a73  ngboost_hgb.pkl
b1ae0364b92dc78f2c2cc1b0ec7487fb91558bf6dc9e973a98644ccc205dbc67  ngboost_wbc.pkl
848b6d2bdc3b1fabd298a2243dd6aa91230e7b7a998bd94fc839e6d47f68d1b7  ngboost_plt.pkl
2ceafb058dd09d03bd41c7fe2a873a8eec4d718421770ff067a3a45758d34ec0  hgb_predictions.parquet
b98001c438ae2fdceef8c9041ceb2df05971f108939c2d18a23266afdba9b0c5  wbc_predictions.parquet
14d9895a619b02e854fd75f55f471b4357ddc07e26a76b61dc306ba7e42db70c  plt_predictions.parquet
8192c4d92606a36467ecb5178a56a1f2358234e101ab6b0654c3e6b8f4e08951  best_params.json
```

## Provenance

- Trained 2026-11-15 (NLL models 15:00-16:18; CRPS models 18:49-19:16).
- Code: this branch, `xinyu/model-revision`. The NLL models were trained with the code of commit
  90594cb except that the base tree had no `random_state` (added before the CRPS models were
  trained). The CRPS models match 90594cb.
- Input data: the preprocessing output (`analysis_table.parquet`, `feature_columns.json`) from
  MIMIC-IV v3.1.
  - `analysis_table.parquet` sha256 cb59c67a09671b520d3a791b7df2ac977d18e4a399e9d4107968d5407df6c47c
  - `feature_columns.json` sha256 836d07d7db042b1941a44dbeea6302a124f49a8ed857d4a5bd0309371049bac8
- Environment: Python 3.11.18, ngboost 0.5.11, scikit-learn 1.9.1, numpy 2.4.6, pandas 2.3.3,
  scipy 1.17.1 (as in `requirements.txt`).
- Check at freezing: each saved model, reloaded and run on the test set, reproduced the saved test
  P(stable) exactly (maximum difference 0, all 6 models).
