# Which Morning Labs Can Wait? Next-Morning CBC Stability on MIMIC-IV

CBB 7400 (Intro to Health Informatics) final project, built on MIMIC-IV v3.1 (`hosp` module).
Team: Ruihan Chen, Yiyang Wang, Helen Dong, Rong Xing, Xinyu Li.

At the 8 pm evening review, the project predicts whether each component of an adult ward
patient's next-morning routine CBC (hemoglobin, WBC, platelets) will be **stable** compared with
the last result, and turns these predictions into a recommendation: omit the CBC, draw only the
components that may change, or keep the full CBC.

The repository holds the whole pipeline, code only (no data):

| Layer | What it does | Section |
|---|---|---|
| Preprocessing | MIMIC-IV hosp tables to one analysis table: one row per patient-evening, 95 features known at 8 pm, next-morning CBC, stability labels, safety outcomes | [4](#4-running-the-preprocessing), [5](#5-preprocessing-in-detail) |
| Prediction | One NGBoost model per component, P(stable) for Hb, WBC and PLT | [6](#6-prediction-layer-ngboost-component-models) |
| Baselines | Logistic regression and random forest, compared with NGBoost on the test set | [7](#7-baseline-models-and-benchmarking) |
| Decision | Threshold and safety rules turn the three P(stable) into one action per CBC, evaluated on validation and test | [8](#8-decision-layer) |

## Contents

1. [Pipeline overview](#1-pipeline-overview)
2. [Data access and data safety](#2-data-access-and-data-safety)
3. [Setup](#3-setup)
4. [Running the preprocessing](#4-running-the-preprocessing)
5. [Preprocessing in detail](#5-preprocessing-in-detail)
6. [Prediction layer (NGBoost component models)](#6-prediction-layer-ngboost-component-models)
7. [Baseline models and benchmarking](#7-baseline-models-and-benchmarking)
8. [Decision layer](#8-decision-layer)
9. [Full run in order](#9-full-run-in-order)
10. [Code layout](#10-code-layout)
11. [Troubleshooting](#11-troubleshooting)
12. [References](#12-references)

## 1. Pipeline overview

```
MIMIC-IV hosp tables (9 csv.gz files)
  │
  │  run_preprocess.py
  ├─ 1. build_lab_table   filter labevents to the 9 study labs (cached as Parquet)
  ├─ 2. build_cohort      8 pm ward snapshots + first routine CBC drawn 04:00-10:00 next morning
  ├─ 3. build_features    95 features known at 8 pm (labs, medications, patient and stay)
  ├─ 4. add_labels        stable / not stable per component, eligibility, safety outcomes
  └─ 5. split             train / validation / test by patient (70 / 15 / 15)
  │
  ▼
analysis_table.parquet   one row per snapshot, 127 columns on MIMIC-IV v3.1
  │
  │  tune_ngboost.py, run_component_validation.py          (section 6)
  ▼
<lab>_predictions.parquet   P(stable) for Hb, WBC, PLT on validation and test
  │                          (compared with LR / RF baselines, section 7)
  │  decision_layer_final.py, evaluate_decision_layer.py   (section 8)
  ▼
one action per snapshot: Omit CBC / Hb/Hct only / WBC only / PLT only / Retain CBC
```

## 2. Data access and data safety

MIMIC-IV is credentialed data under the PhysioNet Credentialed Health Data Use Agreement.

- **Get your own access.** Everyone who runs this code needs their own PhysioNet credentialing:
  a PhysioNet account, CITI "Data or Specimens Only Research" training, and the signed data use
  agreement for MIMIC-IV. Never share data files, the `cache/` folder or the analysis table with
  anyone, teammates included.
- **Keep data off cloud-synced folders.** Store MIMIC files and outputs in local folders outside
  iCloud, Dropbox, OneDrive or Google Drive (for example `~/mimic_data/` and `~/mimic_outputs/`).
  On a Mac, Desktop and Documents are often synced to iCloud. Turn on disk encryption
  (FileVault on macOS, BitLocker on Windows).
- **Keep data out of online tools and Git.** Do not paste MIMIC rows into ChatGPT or other online
  tools. Follow PhysioNet's guidance on the responsible use of LLMs:
  https://physionet.org/news/post/llm-responsible-use/. This repository holds code only;
  `.gitignore` blocks `*.csv`, `*.parquet`, `*.json`, `*.png` and `cache/` so outputs are not
  committed by mistake.
- **Check aggregate results before sharing.** Aggregate numbers (counts, rates) can be shared.
  Before putting numbers in slides or the report, check for small cells (fewer than 10 patients).

## 3. Setup

### Step 1. Check the requirements

| Item | Requirement |
|---|---|
| OS | macOS, Linux or Windows (commands below are for a macOS/Linux terminal; on Windows use Anaconda Prompt and Windows paths) |
| Python | 3.11 (tested with 3.11.18) |
| RAM | 16 GB recommended. 8 GB works with `--memory-limit 4GB` |
| Disk | About 5 GB for the 9 MIMIC files, plus about 1 GB for the cache and the analysis table |
| Tools | `git`, `conda` (Anaconda or Miniconda), `wget` (macOS: `brew install wget`) |

### Step 2. Get the code

The repository is private, so ask the owner to add your GitHub account as a collaborator. Then
clone it into a normal (non-synced) folder:

```bash
git clone https://github.com/inulxy/cbb7400-morning-lab-cds.git
cd cbb7400-morning-lab-cds
```

To update later, run `git pull` inside this folder.

### Step 3. Create the Python environment

```bash
conda create -n labcds python=3.11 -y
conda activate labcds
pip install -r requirements.txt
```

Run `conda activate labcds` in every new terminal before using the code. `requirements.txt` pins
the exact package versions the code was tested with, so everyone gets the same results:
duckdb 2.0.0, pandas 2.3.3, numpy 2.4.6, pyarrow 26.0.0.

### Step 4. Download the MIMIC-IV v3.1 hosp tables

The preprocessing reads 9 of the 22 `hosp` tables (about 4.7 GB in total; `labevents` alone is
2.6 GB):

`patients`, `admissions`, `transfers`, `services`, `labevents`, `d_labitems`, `emar`,
`prescriptions`, `poe`

Download only these files (you are asked for your PhysioNet password once):

```bash
mkdir -p ~/mimic_data/mimic-iv-3.1/hosp
cd ~/mimic_data/mimic-iv-3.1/hosp
for t in patients admissions transfers services labevents d_labitems emar prescriptions poe; do
  echo "https://physionet.org/files/mimiciv/3.1/hosp/$t.csv.gz"
done > urls.txt
wget -N -c --user YOUR_PHYSIONET_USERNAME --ask-password -i urls.txt
```

Alternatively, download the files in a browser from https://physionet.org/content/mimiciv/3.1/
(Files, `hosp/`) and move them into a `hosp/` folder.

**You do not need to download the files again.** If you already have MIMIC-IV v3.1, point the
code at the folder that contains `hosp/`. For example, `wget -r` creates
`physionet.org/files/mimiciv/3.1/`. Keep the files gzipped (`.csv.gz`); unzipped `.csv` and
`.parquet` copies also work. The expected layout is:

```
~/mimic_data/mimic-iv-3.1/          <- pass this folder as --mimic-dir
└── hosp/
    ├── admissions.csv.gz
    ├── d_labitems.csv.gz
    ├── emar.csv.gz
    ├── labevents.csv.gz
    ├── patients.csv.gz
    ├── poe.csv.gz
    ├── prescriptions.csv.gz
    ├── services.csv.gz
    └── transfers.csv.gz
```

### Step 5. Check the setup

Run these commands from the repository folder with `labcds` active.

**a) On fake data (no MIMIC files needed, under a minute).** This checks the environment and the
code:

```bash
python tests/make_synthetic_mimic.py --out ~/fake_mimic --patients 800
python tests/test_pipeline.py ~/fake_mimic
python run_preprocess.py --mimic-dir ~/fake_mimic --out-dir ~/fake_outputs
```

The checks print `unit checks passed` and `timing checks passed`. The last command ends with
`done: ... snapshots`.

**b) On your MIMIC files (a few minutes).** This checks that all 9 files are found, that the lab
item IDs match your copy of MIMIC, and that no information from after 8 pm leaks into the
features:

```bash
python tests/test_pipeline.py ~/mimic_data/mimic-iv-3.1
```

## 4. Running the preprocessing

Run these commands from the repository folder with `labcds` active. Replace
`~/mimic_data/mimic-iv-3.1` with your own MIMIC folder.

### 4.1 Preprocessing

```bash
python run_preprocess.py --mimic-dir ~/mimic_data/mimic-iv-3.1 --out-dir ~/mimic_outputs/cbc
```

This writes three files to `--out-dir`:
- `analysis_table.parquet`: the preprocessed table, one row per snapshot (see [5.5](#55-the-analysis-table));
- `feature_columns.json`: the 95 model-input columns;
- `flow.json`: cohort counts.

The first run also filters `labevents` into `cache/labs_cbc_study.parquet`. Later runs reuse
that file and are faster.

Open the table in Python:

```python
import pandas as pd
t = pd.read_parquet("~/mimic_outputs/cbc/analysis_table.parquet")
t.shape                     # (822244, 127) on MIMIC-IV v3.1
```

The table holds row-level MIMIC-derived data. Keep it in the output folder and never commit or
share it.

To confirm your preprocessing matches ours, compare your `flow.json` with these MIMIC-IV v3.1
counts:

| Count | Value |
|---|---|
| Ward snapshots at 8 pm (adults) | 1,866,562 |
| With a routine CBC drawn 04:00-10:00 next morning | 822,244 (1,878 drawn after leaving the ward) |
| With all three components | 818,619 (122,065 patients) |
| Eligible for modelling: Hgb / WBC / PLT | 721,945 / 707,103 / 704,319 |
| Features | 95 |
| Train / validation / test rows | 573,632 / 123,281 / 125,331 |

### 4.2 Options

| Option | Default | Meaning |
|---|---|---|
| `--mimic-dir` | (required) | Folder that contains `hosp/` (or the `hosp/` folder itself) |
| `--out-dir` | `~/mimic_outputs/cbc` | Where the outputs go; keep it outside synced folders |
| `--split` | `patient` | `patient` (random by patient) or `temporal` (by `anchor_year_group`) |
| `--memory-limit` | `8GB` | DuckDB memory cap; use `4GB` on an 8 GB laptop |

All study settings (time windows, item IDs, stable thresholds, drug lists, care-unit patterns)
are in `cbc_model/config.py`, in pipeline order.

## 5. Preprocessing in detail

### 5.1 Input tables

| Table | Columns used | Used for |
|---|---|---|
| `patients` | `subject_id`, `gender`, `anchor_age`, `anchor_year`, `anchor_year_group` | Age at snapshot (`anchor_age + year of snapshot - anchor_year`), sex, temporal split |
| `admissions` | `hadm_id`, `admittime`, `admission_type`, `edregtime` | Hospital day, admission type, admitted through the ED |
| `transfers` | `hadm_id`, `careunit`, `intime`, `outtime`, `eventtype` | Unit type at 8 pm (ward / ICU / ED / excluded), recent ICU stay, heme/onc unit, PACU stay, ICU transfer outcome |
| `services` | `hadm_id`, `curr_service`, `transfertime` | Service at 8 pm (latest change before 8 pm) |
| `labevents` | `hadm_id`, `specimen_id`, `itemid`, `charttime`, `storetime`, `valuenum`, `priority` | Lab history features and the next-morning CBC |
| `d_labitems` | `itemid`, `label` | Item ID check |
| `emar` | `hadm_id`, `medication`, `event_txt`, `charttime`, `storetime` | Doses actually given (48 h drug classes, 14-day chemotherapy) |
| `prescriptions` | `hadm_id`, `drug`, `route`, `starttime`, `stoptime` | IV heparin running at 8 pm |
| `poe` | `hadm_id`, `order_type`, `order_subtype`, `transaction_type`, `ordertime` | Red cell and platelet orders (recent transfusion, transfusion outcome) |

Study labs (`d_labitems.itemid`, checked on v3.1): hemoglobin 51222, WBC 51301, platelets 51265,
urea nitrogen 51006, creatinine 50912, INR(PT) 51237, PTT 51275, albumin 50862, RDW 51277.
Blood-gas hemoglobin (50811) is a different assay and is not used.

### 5.2 Cohort (`data/cohort.py`)

1. **Unit types.** Each `transfers` row gets a unit type from regexes on `careunit`, checked in
   this order:
   - ICU: intensive care, ICU, CCU, CVICU, MICU, SICU, TSICU;
   - ED: emergency;
   - excluded: PACU, labor and delivery, obstetrics, psychiatry, observation, discharge lounge,
     nursery, unknown;
   - ward: everything else, including intermediate and step-down units.
   
   Discharge events and rows with missing times are dropped.
2. **Snapshots.** One snapshot is made at 20:00 on each evening an adult patient is on a ward.
3. **Next-morning CBC.** The target is the first `ROUTINE` hemoglobin drawn (`charttime`) between
   04:00 and 10:00 the next morning. WBC and platelets come from the same `specimen_id`, so all
   three are one tube. The draw is kept wherever the patient is by then, so overnight ICU transfers
   stay in the cohort (`target_on_ward` records the location). STAT draws are not targets.

### 5.3 Features (`data/features.py`)

Only information available at 8 pm is used:
- labs only if resulted (`storetime`) before 20:00;
- `emar` doses only if charted (`storetime`) before 20:00.

| Group | Function | Count | Features |
|---|---|---|---|
| A. CBC history | `lab_history_features` | 36 | For Hgb, WBC, PLT: last, previous, delta, hours since last, number this admission, number / min / max / mean / slope in the last 72 h, distance from the lower and upper normal limits |
| B. Other labs | `lab_history_features` | 12 | BUN, creatinine, INR, PTT, albumin, RDW: last value, hours since last |
| C. Medications | `medication_features` | 13 | Given in the last 48 h: heparin, enoxaparin, warfarin, DOAC, antiplatelet, antibiotic, steroid, G-CSF, iron/EPO; red cell or platelet order in the last 48 h; IV heparin running; chemotherapy in the last 14 days and days since the last dose |
| D. Patient and stay | `context_features` | 8 | Age, female, hospital day, admitted through the ED, ICU stay ended in the last 48 h, heme/onc unit, specimens drawn in the last 24 h, CBCs in the last 72 h |
| E. Service | `context_features` + one-hot | 17 | `svc_*`, service at 8 pm; services with fewer than 100 snapshots are pooled as OTHER |
| F. Admission type | `context_features` + one-hot | 9 | `adm_*` |

Diagnosis codes are not used, because MIMIC assigns them at discharge. Missing values are left
as missing in the table (for example, no INR yet, or no chemotherapy for `days_since_chemo`).

### 5.4 Labels and safety outcomes (`data/labels.py`)

For each component, the **stable interval** is built around the last value known at 8 pm
(SmartAlert consensus thresholds):

| Component | Allowed drop | Allowed rise | Normal range |
|---|---|---|---|
| Hemoglobin (g/dL) | 0.99 | 1.9 | 9.5-16.4 |
| WBC (K/uL) | 2.7 | 1.8 | 4.6-11.6 |
| Platelets (K/uL) | 36.5 | 65.6 | 124.7-496.1 |

- If the last value is inside the normal range, the interval is clipped to that range, so
  leaving the normal range counts as a change.
- A last value already outside the normal range is judged on the size of the change alone.
- `stable_<c>` = 1 if the next-morning value falls inside the interval, else 0. This is the
  primary label.
- `stable_sym_<c>` uses symmetric thresholds (±1.0 / ±1.75 / ±62.5) for a sensitivity analysis.
- `predictable_<c>`: the last value is in the range Jiang et al. accept (Hgb 7-25, WBC 1-20,
  PLT 50-1000) and the component was resulted in the last 72 h.
- `eligible_<c>`: predictable and the next value exists. Only eligible rows have a label.
- `stable_panel` = all three components stable.

Safety outcomes are recorded after 8 pm, so they are never used as features:
- `outcome_critical`: next-morning Hgb < 7 or PLT < 50;
- `outcome_transfusion_24h`: red cell or platelet order within 24 h after the next-morning result;
- `outcome_icu_24h`: new ICU stay from 8 pm to 24 h after the result.

### 5.5 The analysis table

`analysis_table.parquet` has one row per snapshot and 127 columns on MIMIC-IV v3.1:

| Block | Columns |
|---|---|
| Identifiers (3) | `subject_id`, `hadm_id`, `snapshot_time` |
| Next-morning CBC (7) | `specimen_id`, `target_charttime`, `target_storetime`, `target_on_ward`, `next_hgb`, `next_wbc`, `next_plt` |
| Features (95) | listed in `feature_columns.json` |
| Labels (14) | `predictable_*`, `eligible_*`, `stable_*`, `stable_sym_*`, `eligible_panel`, `stable_panel` |
| Safety outcomes (3) | `outcome_critical`, `outcome_transfusion_24h`, `outcome_icu_24h` |
| Other (5) | `service`, `admission_type` (raw text), `anchor_year_group`, `rule_recent_surgery` (PACU stay in the last 48 h), `split` |

## 6. Prediction layer (NGBoost component models)

One NGBoost model per component (Hgb, WBC, PLT) predicts a distribution for the next-morning
value; P(stable) is the probability mass inside the stable interval (Jiang et al., 2023).

**Final models.** Training loss NLL (ngboost `LogScore`), minibatch fraction 0.1, trees with a
fixed seed. Settings chosen by `tune_ngboost.py`:

| Component | Distribution | Learning rate | Tree depth | Rounds (early stopping) |
|---|---|---|---|---|
| Hgb | Normal | 0.01 | 5 | 1,373 |
| WBC | LogNormal | 0.01 | 3 | 3,174 |
| PLT | LogNormal | 0.01 | 5 | 2,274 |

The trained models and their predictions are frozen; [FROZEN_RESULTS.md](FROZEN_RESULTS.md) lists
their test results, checksums and provenance (the files themselves stay off GitHub).

**Data use (no leakage).** Train patients are split 80/20 (by patient, seed 7400) into
inner-train and inner-val. All tuning, early stopping and missing-value fitting use only these
two parts. The validation and test splits are used only to evaluate the final models; the
validation loss curve is drawn for monitoring only.

**Missing values.** Count features (`*_n_72h`, `*_n_admission`, `n_*`) are set to 0 when
missing. Other features get median imputation plus a missing-value indicator (fitted on
inner-train).

### 6.1 Main pipeline

Run in this order. `~/mimic_outputs/cbc` is the folder with `analysis_table.parquet` and
`feature_columns.json` from `run_preprocess.py`; outputs go to `--out-dir` (default
`~/mimic_outputs/model_revision`).

```bash
python plot_target_distributions.py ~/mimic_outputs/cbc
python tune_ngboost.py ~/mimic_outputs/cbc
python run_component_validation.py ~/mimic_outputs/cbc
python run_panel_validation.py ~/mimic_outputs/cbc
python plot_calibration.py ~/mimic_outputs/cbc
python evaluate_jiang_metrics.py ~/mimic_outputs/cbc
python bootstrap_test_metrics.py ~/mimic_outputs/cbc
python feature_importance.py
python export_benchmark_curves.py ~/mimic_outputs/cbc --out-dir ~/mimic_outputs/model_revision
```

| Script | Details | Outputs |
|---|---|---|
| `plot_target_distributions.py` | Next-morning WBC and PLT on train, with maximum-likelihood Normal and LogNormal fits | `target_distributions_wbc_plt.png` / `.csv` |
| `tune_ngboost.py` | Grid: distribution (Normal for Hgb; Normal and LogNormal for WBC, PLT) x learning rate {0.01, 0.02, 0.05, 0.1} x tree depth {3, 5} (40 settings). Each is fitted on 100,000 inner-train rows with early stopping (patience 50) on 40,000 inner-val rows; lowest inner-val NLL wins | `tuning_grid.csv`, `best_params.json` |
| `run_component_validation.py` | Refit on all inner-train rows, early stopping on all inner-val rows (patience 100); loss per round; AUROC, AP, Brier and NLL on validation and test | `loss_curves.png`, `component_metrics.csv`, `<lab>_predictions.parquet`, `ngboost_<lab>.pkl` |
| `run_panel_validation.py` | Panels ranked by the minimum of the three P(stable) (a ranking score, not a joint probability) | `panel_ranking_metrics.csv` |
| `plot_calibration.py` | 10 equal-size bins of P(stable) per component, validation and test | `calibration.png`, `calibration_bins.csv` |
| `bootstrap_test_metrics.py` | 95% confidence intervals of the test AUROC, AP, Brier and NLL (components) and AUROC, AP (panel), by bootstrap over patients (1,000 resamples) | `bootstrap_test_ci.csv` |
| `feature_importance.py` | Split-gain importance of each input for the location and the spread of each final model, counting trees up to the chosen round | `feature_importance.csv`, `feature_importance.png` |
| `evaluate_jiang_metrics.py` | The evaluation of Jiang et al. (2023): isotonic calibration fitted on validation; on test, precision-recall curves, calibration plots, recall at 90% precision (read off the test curve, and with the threshold fixed on validation), true value vs predicted median. For the project's (consensus) and Jiang's (symmetric) definition of stable | `jiang_metrics.csv`, `jiang_pr_calibration_<definition>.png`, `jiang_pred_vs_actual.png` |
| `export_benchmark_curves.py` | Test-set ROC and PR points at 200 score quantiles (points with fewer than 10 rows on either side dropped) and 10 equal-frequency calibration bins, for the three-model figures without row-level predictions | `ngboost_test_curves.csv` |

`<lab>_predictions.parquet` (P(stable), predicted mean and SD per row) is the input for the
decision layer. For LogNormal components the saved mean and SD are the moments of the predicted
distribution; for a few rows with a very wide prediction they are huge, so use the median or
quantiles (rebuilt as in `evaluate_jiang_metrics.py`) when a point value is needed. It and
`ngboost_<lab>.pkl` are derived from row-level MIMIC data: keep them local and never commit them.

The training loss was chosen by comparing NLL with CRPS (the loss of Jiang et al.) on
inner-train / inner-val (`tune_ngboost.py --score crps`). CRPS lowered the Brier score slightly
(by 0.0003 to 0.0014) but predicted a near-zero spread for some rows, with overconfident
P(stable), so the final models use the NLL. The one-off comparison scripts are in the Git history
(`compare_scores.py`, `compare_dist_loss.py`, `check_crps_spread.py`).

## 7. Baseline Models and Benchmarking

The logistic-regression (LR) and random-forest (RF) baselines reuse `read_features`, `load_lab`,
and `FeaturePrep` from `cbc_model/prediction/ngboost_model.py`. Therefore, eligible
`stable_<lab>` rows, feature order, count handling, median imputation, and missingness indicators
match the NGBoost pipeline. The baseline scripts save row-level test predictions, so always point
their output folders outside the repository (below: `~/mimic_outputs/...`).

### 7.1 Train/validation tuning

The tuning scripts request only the official `train` and `val` splits, never `test`. They fit
`FeaturePrep` on train, checkpoint AUROC, average precision (AP), and Brier score after every fit
at full Python float precision, and select settings using unrounded validation AUROC.

```bash
python run_logistic_regression.py --tune --data-dir ~/mimic_outputs/cbc --output-dir ~/mimic_outputs/baseline_tuning
python run_random_forest.py --tune --data-dir ~/mimic_outputs/cbc --output-dir ~/mimic_outputs/baseline_tuning
```

Add `--resume` to continue an interrupted search (settings already in the result CSVs are
skipped). Use `--plot-only --output-dir ~/mimic_outputs/baseline_tuning` instead of `--tune` to
redraw the figures without fitting. LR evaluates `C = 0.01, 0.1, 1, 10`. RF evaluates the
complete `max_depth = 8, 12, 16, 20` by `min_samples_leaf = 10, 20, 50` grid with 100 trees,
`max_features="sqrt"`, and `random_state=7400`. Outputs are `lr_validation_search.csv`,
`lr_c_vs_auroc.png`, `rf_validation_search.csv`, `rf_depth_vs_auroc.png`, and
`rf_validation_heatmap.png`.

### 7.2 Locked final LR/RF evaluation

`run_baseline_evaluation.py` does not read tuning CSVs or select settings at runtime. Its fixed
settings are:

| Lab | LR `C` | RF `max_depth` | RF `min_samples_leaf` |
|---|---:|---:|---:|
| HGB | 0.1 | 20 | 20 |
| WBC | 0.1 | 20 | 10 |
| PLT | 1.0 | 20 | 20 |

Every RF also uses 100 trees, `max_features="sqrt"`, and `random_state=7400`; every LR uses
`max_iter=1000` and `random_state=7400`. LR/RF fit preprocessing and the classifier on the
official train split only. Validation is not added to training, and test is loaded only for the
single final evaluation. LR/RF have no early stopping, so they use all official train rows. This
matches the NGBoost protocol at the official-split level: NGBoost develops its model with an
inner-train/inner-val split inside official train, monitors official validation, and evaluates on
official test.

```bash
python run_baseline_evaluation.py --check-config      # checks the locked settings, reads no data
python run_baseline_evaluation.py ~/mimic_outputs/cbc --out-dir ~/mimic_outputs/baseline_evaluation
```

The output folder holds `baseline_test_metrics.csv` (six LR/RF x lab rows),
`baseline_test_predictions.csv` (row-level: keys, subject, lab, model, label, probability; keep
it local), and baseline ROC, precision-recall, and calibration figures (ten equal-frequency
calibration bins).

### 7.3 Three-model comparison

`plot_model_comparison.py` does not load the analysis table or train a model. It combines the
cached LR/RF predictions and metrics with aggregate NGBoost curve coordinates from
`export_benchmark_curves.py` (section 6.1):

```bash
python plot_model_comparison.py \
  --ngboost-curves ~/mimic_outputs/model_revision/ngboost_test_curves.csv \
  --predictions ~/mimic_outputs/baseline_evaluation/baseline_test_predictions.csv \
  --metrics ~/mimic_outputs/baseline_evaluation/baseline_test_metrics.csv \
  --out-dir ~/mimic_outputs/baseline_evaluation
```

It writes `three_model_test_roc.png`, `three_model_test_pr.png`, and
`three_model_test_calibration.png` (use `--prefix` to change the names). The curve file needs all
nine curve/lab groups (ROC, PR, and calibration for HGB, WBC, and PLT); an Excel workbook with an
`ngboost_test_curves` sheet also works. The script checks numeric values, bounds, point counts
and coordinate order, and it accepts LR/RF legend metrics only after recomputing them from the
cached predictions. The three labs have different eligible test rows; within a lab, LR and RF use
the same rows.

Test results (AUROC / AP / Brier):

| Model | Hb | WBC | PLT |
|---|---|---|---|
| Logistic regression | 0.701 / 0.932 / 0.103 | 0.686 / 0.877 / 0.150 | 0.760 / 0.949 / 0.097 |
| Random forest | 0.802 / 0.960 / 0.092 | 0.757 / 0.914 / 0.140 | 0.811 / 0.965 / 0.092 |
| NGBoost | 0.806 / 0.961 / 0.091 | 0.758 / 0.915 / 0.141 | 0.814 / 0.966 / 0.092 |

## 8. Decision layer

`decision_layer_final.py` holds one function, `apply_decision_layer(data, threshold)`. Its input is
one row per snapshot with the three P(stable) columns (`p_ngboost_hgb`, `p_ngboost_wbc`,
`p_ngboost_plt`, from `<lab>_predictions.parquet`) and 12 safety columns from the analysis table.

**Model recommendation.** With threshold `t` (`STABILITY_THRESHOLD = 0.906945`):

| Components with P(stable) ≥ t | Recommendation |
|---|---|
| all three | Omit CBC |
| WBC and PLT (Hb below t) | Hb/Hct only |
| Hb and PLT (WBC below t) | WBC only |
| Hb and WBC (PLT below t) | PLT only |
| one or none | Retain CBC |

**Safety rules.** Any of these turns the recommendation into Retain CBC: R1 blood-bank order in
the last 48 h; R2 PACU stay in the last 48 h (recent surgery); R3 IV heparin running at 8 pm; R4
hematology/oncology unit or service; R5 chemotherapy in the last 14 days; R6 last Hb ≤ 7 g/dL; R7
last WBC ≤ 1 or ≥ 40 K/µL; R8 last PLT ≤ 20 or ≥ 800 K/µL; R9 no Hb, WBC or PLT in the last 72 h.
The output adds `prediction_recommendation`, `final_recommendation`, `safety_override`, one
column per rule, and plain-language reasons (`model_reason`, `safety_reasons`,
`recommendation_reason`) for the evening-review display.

**Threshold.** On the validation set, snapshots are ranked by the lowest of their three
P(stable). The threshold is the lowest score at which at least 90% of the omitted CBCs (before the
safety rules) were stable in all three components, so that as many CBCs as possible are omitted at
90% precision. `select_threshold()` in `decision_layer_validation.py` recomputes it; the test set
is evaluated once with it fixed. Snapshots without all three predictions (last value older than
72 h or outside the eligible range) get no model recommendation and are counted as Retain CBC.

```bash
python decision_layer_validation.py --data-dir ~/mimic_outputs/cbc --pred-dir ~/mimic_outputs/model_revision
python evaluate_decision_layer.py --data-dir ~/mimic_outputs/cbc --pred-dir ~/mimic_outputs/model_revision \
    --out-dir ~/mimic_outputs/decision_layer_eval
```

| Script | Details | Outputs |
|---|---|---|
| `decision_layer_validation.py` | Validation set: recomputed threshold, rule triggers, recommendations before and after the rules, precision per recommendation, safety outcomes among omitted CBCs | printed only |
| `evaluate_decision_layer.py` | Validation and test: actions as a share of all and of scored snapshots; omission rate and precision with 95% patient-bootstrap CIs; skipped component tests and missed critical values; safety outcomes by action; rule ablation; carry-forward and random baselines; threshold sensitivity (85 / 90 / 95% targets) | aggregate tables `*.csv` (counts 1-9 shown as "<10") |

Test results after the safety rules: the full CBC is omitted for 7.9% of snapshots (95% CI
7.5-8.2), and 90.2% (89.6-90.9) of the omitted CBCs were stable in all three components; 20.8% of
all component tests are skipped, 96.0% of them stable. At the same number of omissions, NGBoost
omits CBCs that are stable 79.7% of the time, versus 70.7% for a carry-forward rule ("the last
change was stable") and 64.6% for random omission.

Open issue: omitted CBCs had more critical next-morning values (Hb < 7 or PLT < 50) than all
scored snapshots (2.1% vs 1.7%), because patients with stable but low counts look stable. In an
exploratory check, also retaining snapshots with a last Hb < 8 g/dL or PLT < 75 K/µL lowers this to
0.2%, at an omission rate of 6.1%. This rule is not in the code yet. R7-R9 rarely or never fire,
because the eligibility ranges already exclude those rows.

## 9. Full run in order

From the repository folder with `labcds` active (outputs in `~/mimic_outputs/`):

```bash
# 1. preprocessing (a few minutes)
python run_preprocess.py --mimic-dir ~/mimic_data/mimic-iv-3.1 --out-dir ~/mimic_outputs/cbc
# 2. prediction layer (final training takes about 1-1.5 h per component)
python plot_target_distributions.py ~/mimic_outputs/cbc
python tune_ngboost.py ~/mimic_outputs/cbc
python run_component_validation.py ~/mimic_outputs/cbc
python run_panel_validation.py ~/mimic_outputs/cbc
python plot_calibration.py ~/mimic_outputs/cbc
python evaluate_jiang_metrics.py ~/mimic_outputs/cbc
python bootstrap_test_metrics.py ~/mimic_outputs/cbc
python feature_importance.py
python export_benchmark_curves.py ~/mimic_outputs/cbc --out-dir ~/mimic_outputs/model_revision
# 3. baselines
python run_logistic_regression.py --tune --data-dir ~/mimic_outputs/cbc --output-dir ~/mimic_outputs/baseline_tuning
python run_random_forest.py --tune --data-dir ~/mimic_outputs/cbc --output-dir ~/mimic_outputs/baseline_tuning
python run_baseline_evaluation.py ~/mimic_outputs/cbc --out-dir ~/mimic_outputs/baseline_evaluation
python plot_model_comparison.py --ngboost-curves ~/mimic_outputs/model_revision/ngboost_test_curves.csv \
  --predictions ~/mimic_outputs/baseline_evaluation/baseline_test_predictions.csv \
  --metrics ~/mimic_outputs/baseline_evaluation/baseline_test_metrics.csv \
  --out-dir ~/mimic_outputs/baseline_evaluation
# 4. decision layer
python decision_layer_validation.py
python evaluate_decision_layer.py
```

Every script runs end to end on the synthetic data from Step 5a of [section 3](#3-setup) (on
synthetic or retrained predictions, run `evaluate_decision_layer.py` with `--retune`).

## 10. Code layout

```
cbc_model/
  config.py              all study settings: data and cohort, labels, features, split
  data/
    access.py            DuckDB views over the MIMIC files; filters labevents once (Parquet cache)
    cohort.py            unit types, 8 pm ward snapshots, first routine CBC 04:00-10:00 next morning
    features.py          features known at 8 pm
    labels.py            stable intervals, eligibility, safety outcomes
    split.py             split by patient (default) or by anchor_year_group
  prediction/
    ngboost_model.py     data loading, missing values, NGBoost model, P(stable), metrics
run_preprocess.py        runs the preprocessing end to end and writes the analysis table

# prediction layer (section 6)
plot_target_distributions.py  WBC / PLT target distributions with Normal and LogNormal fits
tune_ngboost.py          NGBoost settings chosen on train only (inner-train / inner-val)
run_component_validation.py   final NGBoost models: loss curves, validation and test metrics, predictions
run_panel_validation.py  panel ranking metrics (minimum of the three P) on validation and test
plot_calibration.py      calibration of P(stable) on validation and test
evaluate_jiang_metrics.py     Jiang et al. evaluation: isotonic calibration, PR curves, recall at 90% precision
bootstrap_test_metrics.py     95% CIs of the test metrics (patient bootstrap)
feature_importance.py    split-gain importance per input and distribution parameter
export_benchmark_curves.py    aggregate NGBoost ROC / PR / calibration points for the comparison figures
FROZEN_RESULTS.md        frozen final models: test results, checksums, provenance

# baselines (section 7)
run_logistic_regression.py    LR train/validation search and validation plot
run_random_forest.py          RF train/validation grid and validation plots
run_baseline_evaluation.py    fixed LR/RF training and held-out test prediction cache
plot_model_comparison.py      LR/RF/NGBoost ROC, PR and calibration figures

# decision layer (section 8)
decision_layer_final.py       apply_decision_layer(): threshold, actions, safety rules, reasons
decision_layer_validation.py  validation summary and select_threshold()
evaluate_decision_layer.py    validation and test evaluation with CIs, baselines and sensitivity

tests/
  make_synthetic_mimic.py  fake MIMIC hosp folder with the columns the code reads
  test_pipeline.py         unit checks, item ID check and leakage (timing) checks
```

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `Missing MIMIC-IV hosp tables in ...` | `--mimic-dir` must be the folder that contains `hosp/`, and all 9 files from Step 4 must be in it |
| `ModuleNotFoundError` (duckdb, pandas, ...) | Run `conda activate labcds` first, then `pip install -r requirements.txt` |
| `itemid ... update config.py` from `test_pipeline.py` | Your MIMIC release uses other lab IDs. Find them with `cbc_model.data.access.lookup_itemids(con, "hemoglobin")` and update `config.py` |
| Out of memory, or the machine becomes very slow | Add `--memory-limit 4GB` and close other programs |
| Counts differ from the table in 4.1 | Check that you use MIMIC-IV v3.1 and the latest code (`git pull`); delete `cache/` in the output folder if it came from an older run |
| `STABILITY_THRESHOLD does not match` from `evaluate_decision_layer.py` | The predictions are not the frozen final models (for example, retrained ones). Add `--retune`, or set `STABILITY_THRESHOLD` in `decision_layer_final.py` to the value `decision_layer_validation.py` prints |

## 12. References

- Johnson A, et al. MIMIC-IV (version 3.1). PhysioNet. https://doi.org/10.13026/kpb9-mt58
- Jiang et al. Probabilistic prediction of laboratory test information yield. AMIA Annual Symposium, 2023.
- Liang et al. SmartAlert: implementing machine learning-driven clinical decision support for inpatient lab utilization reduction. arXiv:2512.04354, 2025.
  The consensus stable thresholds are from its Supplement S2.
- Duan T, et al. NGBoost: natural gradient boosting for probabilistic prediction. ICML, 2020.
- PhysioNet. Responsible use of MIMIC data with online services like GPT. https://physionet.org/news/post/llm-responsible-use/
