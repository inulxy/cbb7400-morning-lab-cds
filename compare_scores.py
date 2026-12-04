"""Compare the NLL and CRPS training losses on inner-val (train split only, no leakage).

    python compare_scores.py <data_dir> --out-dir ~/mimic_outputs/model_revision

Needs best_params.json (tune_ngboost.py --score nll) and best_params_crps.json and
tuning_grid_crps.csv (tune_ngboost.py --score crps). For each component, the chosen NLL
setting and the chosen CRPS setting (same distribution) are refitted on the same
100,000-row inner-train sample and scored on the same 40,000-row inner-val sample as in
tuning. For WBC and PLT, the best Normal + CRPS setting (the Jiang et al. 2023 setup) is
added as a reference.

Metrics on P(stable): Brier (primary), AUROC, AP; plus NLL on the original scale, which is
comparable across losses and distributions. Differences (CRPS - NLL) have 95% intervals
from a paired bootstrap over inner-val patients.

This is a sensitivity analysis. The final models use the NLL: CRPS lowered the Brier score
only slightly and sometimes predicted a near-zero spread with overconfident P(stable)
(see check_crps_spread.py). Writes score_comparison.csv.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cbc_model.prediction.ngboost_model import LABS
from tune_ngboost import run_grid_point

N_BOOT, BOOT_SEED = 1000, 7400


def patient_bootstrap(subject: np.ndarray, y: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray) -> dict:
    """95% intervals of (new - ref) Brier and AUROC, resampling patients with replacement."""
    codes, idx = np.unique(subject, return_inverse=True)
    rows_of = np.split(np.argsort(idx, kind="stable"), np.cumsum(np.bincount(idx))[:-1])
    rng = np.random.default_rng(BOOT_SEED)
    d_brier, d_auroc = [], []
    for _ in range(N_BOOT):
        take = np.concatenate([rows_of[i] for i in rng.integers(0, len(codes), len(codes))])
        yb = y[take]
        d_brier.append(np.mean((p_new[take] - yb) ** 2) - np.mean((p_ref[take] - yb) ** 2))
        d_auroc.append(roc_auc_score(yb, p_new[take]) - roc_auc_score(yb, p_ref[take]))
    q = lambda d: np.quantile(d, [0.025, 0.975])
    return {"brier_diff_ci": q(d_brier), "auroc_diff_ci": q(d_auroc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    best_nll = json.loads((args.out_dir / "best_params.json").read_text())
    best_crps = json.loads((args.out_dir / "best_params_crps.json").read_text())
    grid_crps = pd.read_csv(args.out_dir / "tuning_grid_crps.csv")

    arms = []
    for lab in LABS:
        arms.append((lab, "nll", best_nll[lab]))
        arms.append((lab, "crps", best_crps[lab]))
        ref = grid_crps.loc[(grid_crps["lab"] == lab) & (grid_crps["dist"] == "normal")]
        if best_crps[lab]["dist"] != "normal" and len(ref):
            r = ref.sort_values("inner_val_loss").iloc[0]
            arms.append((lab, "crps_normal_ref", {"dist": "normal", "learning_rate": float(r["learning_rate"]),
                                                  "max_depth": int(r["max_depth"])}))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_grid_point, args.data_dir, lab, s["dist"], s["learning_rate"], s["max_depth"],
                               "nll" if arm == "nll" else "crps", True) for lab, arm, s in arms]
        results = [f.result() for f in futures]

    rows = []
    for (lab, arm, _), (row, subject, y, p) in zip(arms, results):
        rows.append({"lab": lab, "arm": arm, **{k: row[k] for k in
                     ["dist", "learning_rate", "max_depth", "best_rounds", "inner_val_brier", "inner_val_auroc",
                      "inner_val_ap", "inner_val_nll"]}, "n": len(y)})
    table = pd.DataFrame(rows)
    by_arm = {(lab, arm): res for (lab, arm, _), res in zip(arms, results)}
    for lab in LABS:
        _, subject, y, p_nll = by_arm[(lab, "nll")]
        for arm in ("crps", "crps_normal_ref"):
            if (lab, arm) not in by_arm:
                continue
            _, subject2, y2, p_new = by_arm[(lab, arm)]
            assert np.array_equal(subject, subject2) and np.array_equal(y, y2), "inner-val samples differ"
            ci = patient_bootstrap(subject, y, p_nll, p_new)
            mask = (table["lab"] == lab) & (table["arm"] == arm)
            table.loc[mask, ["brier_diff_lo", "brier_diff_hi"]] = ci["brier_diff_ci"]
            table.loc[mask, ["auroc_diff_lo", "auroc_diff_hi"]] = ci["auroc_diff_ci"]
    table.to_csv(args.out_dir / "score_comparison.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nDifferences are (CRPS - NLL); saved {args.out_dir / 'score_comparison.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
