"""Distribution x loss comparison for WBC and PLT on inner-val (train split only, no leakage).

    python compare_dist_loss.py <data_dir> --out-dir ~/mimic_outputs/model_revision

Four cells per component: {Normal, LogNormal} x {NLL, CRPS}. Each cell's setting is the
grid point with the lowest inner-val value of its own training loss (tuning_grid.csv for
NLL, tuning_grid_crps.csv for CRPS). All cells are refitted on the same 100,000-row
inner-train sample and scored on the same 40,000-row inner-val sample as in tuning.

Metrics on P(stable): Brier, AUROC, AP; plus NLL on the original scale. Differences against
the reference cell (LogNormal + CRPS) have 95% intervals from a paired
bootstrap over inner-val patients. Writes dist_loss_comparison.csv.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from compare_scores import patient_bootstrap
from tune_ngboost import run_grid_point

LABS = ["wbc", "plt"]
CELLS = [("normal", "nll"), ("lognormal", "nll"), ("normal", "crps"), ("lognormal", "crps")]
REFERENCE = ("lognormal", "crps")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    grids = {"nll": (pd.read_csv(args.out_dir / "tuning_grid.csv"), "inner_val_nll"),
             "crps": (pd.read_csv(args.out_dir / "tuning_grid_crps.csv"), "inner_val_loss")}

    jobs = []
    for lab in LABS:
        for dist, score in CELLS:
            grid, key = grids[score]
            rows = grid.loc[(grid["lab"] == lab) & (grid["dist"] == dist)]
            if rows.empty:
                raise ValueError(f"No {dist} + {score} grid points for {lab}.")
            best = rows.sort_values(key).iloc[0]
            jobs.append((lab, dist, score, float(best["learning_rate"]), int(best["max_depth"]),
                         sorted(rows["learning_rate"].unique().tolist())))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_grid_point, args.data_dir, lab, dist, lr, depth, score, True)
                   for lab, dist, score, lr, depth, _ in jobs]
        results = {(job[0], job[1], job[2]): f.result() for job, f in zip(jobs, futures)}

    rows = []
    for lab, dist, score, lr, depth, lrs_tried in jobs:
        row, subject, y, p = results[(lab, dist, score)]
        out = {"lab": lab, "dist": dist, "loss": score, "learning_rate": lr, "max_depth": depth,
               "learning_rates_tried": " ".join(str(v) for v in lrs_tried), "rounds": row["best_rounds"],
               "brier": row["inner_val_brier"], "auroc": row["inner_val_auroc"], "ap": row["inner_val_ap"],
               "nll": row["inner_val_nll"], "n": len(y)}
        if (dist, score) != REFERENCE:
            _, _, _, p_ref = results[(lab, *REFERENCE)]
            ci = patient_bootstrap(subject, y, p_ref, p)
            out.update(brier_diff_lo=ci["brier_diff_ci"][0], brier_diff_hi=ci["brier_diff_ci"][1],
                       auroc_diff_lo=ci["auroc_diff_ci"][0], auroc_diff_hi=ci["auroc_diff_ci"][1])
        rows.append(out)
    table = pd.DataFrame(rows)
    table.to_csv(args.out_dir / "dist_loss_comparison.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nDifferences are (cell - {REFERENCE[0]} + {REFERENCE[1].upper()}); "
          f"saved {args.out_dir / 'dist_loss_comparison.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
