"""Aggregate ROC, precision-recall and calibration curves of the final NGBoost models (test set),
for plotting the benchmark figures without row-level predictions.

    python export_benchmark_curves.py <data_dir> --model-dir ~/mimic_outputs/model_revision \
        --out-dir ~/mimic_outputs/benchmark_curves

Score: the frozen P(stable) of each component (not recalibrated); positive class = stable
(consensus definition). Test rows with a valid label only.

- ROC / PR: one point per threshold t (predict "stable" when P(stable) >= t), with t at
  N_POINTS evenly spaced quantiles of the test scores, so each step covers about the same
  number of rows. A point is dropped when fewer than MIN_CELL rows are on either side of t
  (small-cell rule); the all-stable point (t = lowest score) and ROC's (0, 0) are kept.
- Calibration: sklearn.calibration.calibration_curve(n_bins=10, strategy="quantile").
Writes one file, ngboost_test_curves.csv, in long format: column `curve` is roc, pr or
calibration; each row fills only the columns of its curve (lab, fpr, tpr / recall, precision /
mean_predicted_probability, fraction_of_positives). Prints AUROC/AP from the exported points
next to the exact values as a check.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score

from cbc_model.prediction.ngboost_model import KEYS, LABS

N_POINTS, MIN_CELL = 200, 10

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path)
parser.add_argument("--model-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "benchmark_curves")
args = parser.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=True)

table = pd.read_parquet(args.data_dir / "analysis_table.parquet",
                        columns=[*KEYS, *[f"stable_{lab}" for lab in LABS]],
                        filters=[("split", "==", "test")])
roc, pr, cal, checks = [], [], [], []
for lab in LABS:
    pred = pd.read_parquet(args.model_dir / f"{lab}_predictions.parquet")
    pred = pred.loc[pred["split"] == "test", [*KEYS, f"p_ngboost_{lab}"]]
    df = pred.merge(table[[*KEYS, f"stable_{lab}"]].dropna(), on=KEYS, how="inner", validate="one_to_one")
    if len(df) != len(pred):
        raise ValueError(f"{lab}: {len(df):,} of {len(pred):,} test predictions matched a label.")
    y, p = df[f"stable_{lab}"].to_numpy(int), df[f"p_ngboost_{lab}"].to_numpy(float)
    n, n_pos = len(y), y.sum()

    order = np.argsort(-p, kind="stable")
    p_sorted, tp_cum = p[order], np.cumsum(y[order])
    thresholds = np.unique(np.quantile(p, np.linspace(0, 1, N_POINTS + 1)))[::-1]
    points = []
    for t in thresholds:
        k = np.searchsorted(-p_sorted, -t, side="right")          # rows with p >= t
        if k < MIN_CELL or (0 < n - k < MIN_CELL):
            continue
        tp = tp_cum[k - 1]
        points.append((tp / n_pos, (k - tp) / (n - n_pos), tp / k))  # recall=tpr, fpr, precision
    pts = pd.DataFrame(points, columns=["tpr", "fpr", "precision"])

    roc.append(pd.concat([pd.DataFrame({"fpr": [0.0], "tpr": [0.0]}), pts[["fpr", "tpr"]]])
               .assign(lab=lab)[["lab", "fpr", "tpr"]])
    pr.append(pts.rename(columns={"tpr": "recall"}).assign(lab=lab)[["lab", "recall", "precision"]])
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    cal.append(pd.DataFrame({"lab": lab, "mean_predicted_probability": mean_pred,
                             "fraction_of_positives": frac_pos}))

    r = roc[-1]
    ap_points = float(np.sum(np.diff(np.r_[0.0, pts["tpr"]]) * pts["precision"]))
    checks.append({"lab": lab, "n_test": n, "n_roc_points": len(r), "n_pr_points": len(pts),
                   "auroc_exact": roc_auc_score(y, p), "auroc_from_points": np.trapezoid(r["tpr"], r["fpr"]),
                   "ap_exact": average_precision_score(y, p), "ap_from_points": ap_points})

columns = ["curve", "lab", "fpr", "tpr", "recall", "precision",
           "mean_predicted_probability", "fraction_of_positives"]
out = pd.concat([pd.concat(parts).assign(curve=curve) for curve, parts in
                 (("roc", roc), ("pr", pr), ("calibration", cal))], ignore_index=True)
out[columns].to_csv(args.out_dir / "ngboost_test_curves.csv", index=False)
print(pd.DataFrame(checks).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
