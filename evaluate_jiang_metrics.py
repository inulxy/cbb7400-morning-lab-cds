"""Evaluate the final component models with the metrics of Jiang et al. (AMIA 2023).

    python evaluate_jiang_metrics.py <data_dir> --out-dir ~/mimic_outputs/model_revision

Jiang et al. calibrate the stability score with isotonic regression on the validation set,
then report on the test set: precision-recall curves (area in the legend), calibration plots
and recall at 90% precision, with "stable" as the positive class. They also plot the true next
value against the predicted mean.

This script does the same with the saved predictions of run_component_validation.py, for two
definitions of "stable":
- consensus: the project's definition (SmartAlert thresholds; the labels the models were scored on);
- symmetric: Jiang et al.'s definition (last value +/- Hgb 1.0, WBC 1.75, PLT 62.5), so the
  numbers can be set next to their Table 3.
The predicted distribution of each row is rebuilt from the saved mean and SD (exact for Normal and
LogNormal; checked against the saved P(stable)).

Recall at 90% precision is given two ways: read off the test PR curve (as in Jiang et al.), and
with the threshold fixed on validation and applied once to test (a fair estimate of what a fixed
threshold achieves). The true-vs-predicted plot uses the predicted median: for a LogNormal the
mean exp(mu + sigma^2/2) explodes for the few rows with a very wide predicted distribution, while the
median exp(mu) does not (for a Normal the two are equal). Writes jiang_metrics.csv, jiang_pr_calibration_<definition>.png and
jiang_pred_vs_actual.png (hexbin, cells with fewer than 10 rows hidden).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from cbc_model.data.labels import stable_interval
from cbc_model.prediction.ngboost_model import KEYS, LABS

TARGET_PRECISION = 0.90
N_BINS, MIN_CELL = 10, 10
DEFINITIONS = {"consensus": "stable", "symmetric": "stable_sym"}
UNITS = {"hgb": "Hgb (g/dL)", "wbc": "WBC (K/uL)", "plt": "PLT (K/uL)"}


def distribution(dist: str, mean: np.ndarray, sd: np.ndarray):
    if dist == "normal":
        return stats.norm(loc=mean, scale=sd)
    s2 = np.log1p((sd / mean) ** 2)            # LogNormal from its mean and SD
    return stats.lognorm(s=np.sqrt(s2), scale=np.exp(np.log(mean) - s2 / 2))


def recall_at_precision(y: np.ndarray, p: np.ndarray, target: float):
    """Highest recall with precision >= target, and the lowest score threshold that gives it."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    ok = precision[:-1] >= target
    if not ok.any():
        return 0.0, np.inf
    i = np.flatnonzero(ok)[np.argmax(recall[:-1][ok])]
    return float(recall[i]), float(thresholds[i])


def calibration_bins(y: np.ndarray, p: np.ndarray, bins: np.ndarray) -> pd.DataFrame:
    """Mean prediction and observed stable proportion per bin. The bins are deciles of the raw
    score, shared by the raw and the calibrated score: isotonic output has many ties, so it
    cannot be cut into equal-size bins itself, and being monotone it keeps the same order."""
    g = pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"),
                                                                       observed=("y", "mean"))
    if g["n"].min() < MIN_CELL:
        raise ValueError("A calibration bin has fewer than 10 rows.")
    return g


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path)
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
parser.add_argument("--params", default="best_params.json", help="settings file with the distribution per component")
args = parser.parse_args()
params_file = next(p for p in (args.out_dir / args.params, args.out_dir.parent / args.params) if p.exists())
dists = {lab: v["dist"] for lab, v in json.loads(params_file.read_text()).items()}

rows, data = [], {}
for lab in LABS:
    pred = pd.read_parquet(args.out_dir / f"{lab}_predictions.parquet")
    labels = pd.read_parquet(args.data_dir / "analysis_table.parquet",
                             columns=[*KEYS, f"{lab}_last", f"next_{lab}", f"stable_{lab}", f"stable_sym_{lab}"],
                             filters=[("split", "in", ["val", "test"])]).dropna(subset=[f"stable_{lab}"])
    df = pred.merge(labels, on=KEYS, how="inner", validate="one_to_one")
    if len(df) != len(pred):
        raise ValueError(f"{lab}: {len(df):,} of {len(pred):,} predictions matched a label.")
    d = distribution(dists[lab], df[f"pred_mean_{lab}"].to_numpy(float), df[f"pred_sd_{lab}"].to_numpy(float))
    last = df[f"{lab}_last"].to_numpy(float)
    scores = {}
    for definition in DEFINITIONS:
        lower, upper = stable_interval(last, lab, definition)
        scores[definition] = np.clip(d.cdf(upper) - d.cdf(lower), 0.0, 1.0)
    gap = np.abs(scores["consensus"] - df[f"p_ngboost_{lab}"].to_numpy(float)).max()
    if gap > 1e-4:
        raise ValueError(f"{lab}: rebuilt distribution does not match the saved P(stable) (max gap {gap:.2g}).")
    data[lab] = {"df": df, "test": {}}

    for definition, label_col in DEFINITIONS.items():
        y_all = df[f"{label_col}_{lab}"].to_numpy(int)
        is_val, is_test = (df["split"] == "val").to_numpy(), (df["split"] == "test").to_numpy()
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores[definition][is_val],
                                                                                  y_all[is_val])
        p_cal = iso.predict(scores[definition])
        y_val, y_test = y_all[is_val], y_all[is_test]
        p_val_cal, p_test_cal, p_test_raw = p_cal[is_val], p_cal[is_test], scores[definition][is_test]
        r_test, _ = recall_at_precision(y_test, p_test_cal, TARGET_PRECISION)
        r_val, thr_val = recall_at_precision(y_val, p_val_cal, TARGET_PRECISION)
        flagged = p_test_cal >= thr_val
        rows.append({
            "lab": lab, "definition": definition, "n_test": int(is_test.sum()), "stable_rate_test": y_test.mean(),
            "auprc_test_raw": average_precision_score(y_test, p_test_raw),
            "auprc_test_calibrated": average_precision_score(y_test, p_test_cal),
            "recall_at_90_test_curve": r_test,
            "val_threshold": thr_val, "recall_at_90_val": r_val,
            "test_precision_at_val_threshold": y_test[flagged].mean() if flagged.sum() >= MIN_CELL else np.nan,
            "test_recall_at_val_threshold": flagged[y_test == 1].mean(),
            "test_share_flagged": flagged.mean(),
            "brier_test_raw": np.mean((p_test_raw - y_test) ** 2),
            "brier_test_calibrated": np.mean((p_test_cal - y_test) ** 2),
        })
        data[lab]["test"][definition] = (y_test, p_test_raw, p_test_cal)

table = pd.DataFrame(rows)
table.to_csv(args.out_dir / "jiang_metrics.csv", index=False)

# PR curves and calibration plots on test, one figure per definition.
for definition in DEFINITIONS:
    fig, axes = plt.subplots(2, len(LABS), figsize=(5 * len(LABS), 9))
    for j, lab in enumerate(LABS):
        y, p_raw, p_cal = data[lab]["test"][definition]
        r = table.loc[(table["lab"] == lab) & (table["definition"] == definition)].iloc[0]
        precision, recall, _ = precision_recall_curve(y, p_cal)
        ax = axes[0, j]
        ax.plot(recall, precision, color="#1f4e79", lw=1.8, label=f"test, calibrated (AUPRC {r['auprc_test_calibrated']:.3f})")
        ax.axhline(y.mean(), color="#999999", lw=1, ls=":", label=f"stable rate {y.mean():.3f}")
        ax.axhline(TARGET_PRECISION, color="#c0504d", lw=1, ls="--", label="90% precision")
        ax.plot([r["recall_at_90_test_curve"]], [TARGET_PRECISION], "o", color="#c0504d", ms=6,
                label=f"recall at 90% precision {r['recall_at_90_test_curve']:.3f}")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(max(0, y.mean() - 0.1), 1.0)
        ax.set_xlabel("recall (stable found)")
        ax.set_ylabel("precision (truly stable)")
        ax.set_title(f"{lab.upper()}: precision-recall, test")
        ax.legend(frameon=False, fontsize=8, loc="lower left")

        ax = axes[1, j]
        bins = pd.qcut(p_raw, N_BINS, labels=False, duplicates="drop")
        lo = 1.0
        for p, name, color in ((p_raw, "raw", "#999999"), (p_cal, "isotonic (fitted on validation)", "#1f4e79")):
            g = calibration_bins(y, p, bins)
            lo = min(lo, g["mean_p"].min(), g["observed"].min())
            ax.plot(g["mean_p"], g["observed"], "o-", color=color, ms=4, lw=1.5, label=name)
        lo = max(0.0, lo - 0.05)
        ax.plot([0, 1], [0, 1], color="#c0504d", lw=1, ls=":")
        ax.set_xlim(lo, 1.0)
        ax.set_ylim(lo, 1.0)
        ax.set_xlabel("predicted P(stable), bin mean")
        ax.set_ylabel("observed stable proportion")
        ax.set_title(f"{lab.upper()}: calibration, test ({N_BINS} equal-size bins)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Jiang et al. metrics on the test set, '{definition}' definition of stable", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out_dir / f"jiang_pr_calibration_{definition}.png", dpi=150)
    plt.close(fig)

# True next value against the predicted mean (test), as a density map.
fig, axes = plt.subplots(1, len(LABS), figsize=(5 * len(LABS), 4.6))
for ax, lab in zip(axes, LABS):
    df = data[lab]["df"]
    test = df.loc[df["split"] == "test"]
    mean, sd = test[f"pred_mean_{lab}"].to_numpy(float), test[f"pred_sd_{lab}"].to_numpy(float)
    x, y = distribution(dists[lab], mean, sd).median(), test[f"next_{lab}"].to_numpy(float)
    lo, hi = np.quantile(np.r_[x, y], [0.005, 0.995])
    keep = (x >= lo) & (x <= hi) & (y >= lo) & (y <= hi)
    hb = ax.hexbin(x[keep], y[keep], gridsize=60, mincnt=MIN_CELL, cmap="Blues")
    if hb.get_array().size == 0:      # tiny data: every cell is below the small-cell limit
        ax.text(0.5, 0.5, f"no cell with {MIN_CELL}+ rows", ha="center", transform=ax.transAxes)
    else:
        hb.set_norm(matplotlib.colors.LogNorm(vmin=MIN_CELL, vmax=hb.get_array().max()))
        fig.colorbar(hb, ax=ax, label="rows per cell (log)")
    ax.plot([lo, hi], [lo, hi], color="#c0504d", lw=1, ls=":")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"predicted median, {UNITS[lab]}")
    ax.set_ylabel(f"true next value, {UNITS[lab]}")
    ax.set_title(f"{lab.upper()}: MAE {np.mean(np.abs(x - y)):.2f}, r = {np.corrcoef(x, y)[0, 1]:.3f}")
fig.tight_layout()
fig.savefig(args.out_dir / "jiang_pred_vs_actual.png", dpi=150)

print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nSaved jiang_metrics.csv and plots to {args.out_dir}")
