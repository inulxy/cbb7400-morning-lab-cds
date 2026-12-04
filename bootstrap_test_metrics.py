"""95% confidence intervals for the test-set metrics, by patient bootstrap.

    python bootstrap_test_metrics.py <data_dir> --out-dir ~/mimic_outputs/model_revision

Patients contribute many patient-nights, and nights of the same patient are correlated, so the
bootstrap resamples patients (with replacement), not rows. Each resample gives every row the
weight "number of times its patient was drawn"; AUROC, AP, Brier and NLL are computed with these
weights. Uses the saved test predictions of the final models (nothing is refitted). The point
estimates are checked against component_metrics.csv and panel_ranking_metrics.csv.

The NLL needs the density of the true next value, so the predicted distribution of each row is
rebuilt from the saved mean and SD (exact for Normal and LogNormal). Writes bootstrap_test_ci.csv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from cbc_model.prediction.ngboost_model import KEYS, LABS, LOGNORMAL_FLOOR

N_BOOT, SEED = 1000, 7400


def distribution(dist: str, mean: np.ndarray, sd: np.ndarray):
    if dist == "normal":
        return stats.norm(loc=mean, scale=sd)
    s2 = np.log1p((sd / mean) ** 2)            # LogNormal from its mean and SD
    return stats.lognorm(s=np.sqrt(s2), scale=np.exp(np.log(mean) - s2 / 2))


def metrics(y, p, w, nll=None) -> dict:
    out = {"auroc": roc_auc_score(y, p, sample_weight=w), "ap": average_precision_score(y, p, sample_weight=w)}
    if nll is not None:
        out["brier"] = np.average((p - y) ** 2, weights=w)
        out["nll"] = np.average(nll, weights=w)
    return out


def bootstrap(subject: np.ndarray, y: np.ndarray, p: np.ndarray, nll=None) -> pd.DataFrame:
    _, codes = np.unique(subject, return_inverse=True)
    n_patients = codes.max() + 1
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(N_BOOT):
        drawn = np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients)
        w = drawn[codes].astype(float)
        keep = w > 0
        rows.append(metrics(y[keep], p[keep], w[keep], None if nll is None else nll[keep]))
    return pd.DataFrame(rows)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path)
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
args = parser.parse_args()
dists = {lab: v["dist"] for lab, v in json.loads((args.out_dir / "best_params.json").read_text()).items()}
reported = pd.read_csv(args.out_dir / "component_metrics.csv")
reported_panel = pd.read_csv(args.out_dir / "panel_ranking_metrics.csv")

table = pd.read_parquet(args.data_dir / "analysis_table.parquet",
                        columns=[*KEYS, "subject_id", "stable_panel",
                                 *[c for lab in LABS for c in (f"next_{lab}", f"stable_{lab}")]],
                        filters=[("split", "==", "test")])
results, panel = [], None
for lab in LABS:
    pred = pd.read_parquet(args.out_dir / f"{lab}_predictions.parquet")
    pred = pred.loc[pred["split"] == "test"].drop(columns="split")
    df = pred.merge(table[[*KEYS, "subject_id", f"next_{lab}", f"stable_{lab}"]], on=KEYS, how="inner",
                    validate="one_to_one")
    if len(df) != len(pred):
        raise ValueError(f"{lab}: {len(df):,} of {len(pred):,} test predictions matched a label.")
    y, p = df[f"stable_{lab}"].to_numpy(int), df[f"p_ngboost_{lab}"].to_numpy(float)
    nxt = df[f"next_{lab}"].to_numpy(float)
    if dists[lab] == "lognormal":
        nxt = np.maximum(nxt, LOGNORMAL_FLOOR)
    nll = -distribution(dists[lab], df[f"pred_mean_{lab}"].to_numpy(float),
                        df[f"pred_sd_{lab}"].to_numpy(float)).logpdf(nxt)
    point = metrics(y, p, np.ones(len(y)), nll)
    ref = reported.loc[(reported["lab"] == lab) & (reported["split"] == "test")].iloc[0]
    for k in point:
        if abs(point[k] - ref[k]) > 1e-3:
            raise ValueError(f"{lab} {k}: recomputed {point[k]:.5f} differs from reported {ref[k]:.5f}.")
    boot = bootstrap(df["subject_id"].to_numpy(), y, p, nll)
    for k, v in point.items():
        lo, hi = np.quantile(boot[k], [0.025, 0.975])
        results.append({"group": lab, "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi,
                        "n_rows": len(y), "n_patients": df["subject_id"].nunique()})
    print(f"{lab} done", flush=True)
    part = df[[*KEYS, "subject_id", f"p_ngboost_{lab}"]]
    panel = part if panel is None else panel.merge(part, on=[*KEYS, "subject_id"], how="inner",
                                                   validate="one_to_one")

panel = panel.merge(table[[*KEYS, "stable_panel"]].dropna(), on=KEYS, how="inner", validate="one_to_one")
y = panel["stable_panel"].to_numpy(int)
p = panel[[f"p_ngboost_{lab}" for lab in LABS]].min(axis=1).to_numpy(float)
point = metrics(y, p, np.ones(len(y)))
ref = reported_panel.loc[reported_panel["split"] == "test"].iloc[0]
if len(panel) != int(ref["n_panels"]) or abs(point["auroc"] - ref["auroc"]) > 1e-3:
    raise ValueError("Panel point estimates differ from panel_ranking_metrics.csv.")
boot = bootstrap(panel["subject_id"].to_numpy(), y, p)
for k, v in point.items():
    lo, hi = np.quantile(boot[k], [0.025, 0.975])
    results.append({"group": "panel", "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi,
                    "n_rows": len(y), "n_patients": panel["subject_id"].nunique()})

out = pd.DataFrame(results)
out.to_csv(args.out_dir / "bootstrap_test_ci.csv", index=False)
print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
