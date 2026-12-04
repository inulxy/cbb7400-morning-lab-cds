"""Choose NGBoost settings per component using the train split only (no leakage).

    python tune_ngboost.py <data_dir> --out-dir ~/mimic_outputs/model_revision [--score nll|crps]

Train patients are split 80/20 into inner-train and inner-val (by patient). For speed,
each grid point is fitted on a random 100,000 inner-train rows and scored on 40,000
inner-val rows, with early stopping on the inner-val loss. The validation and test splits
are never read.

Grid: distribution (Normal for Hgb; Normal and LogNormal for WBC and PLT),
learning rate {0.01, 0.02, 0.05, 0.1}, tree depth {3, 5}. minibatch_frac is fixed at 0.1.
--labs, --learning-rates and --wbc-plt-dist run extra grid points; --append merges them with the
earlier grid file before the best setting is chosen.

--score nll (default): training loss NLL; the grid point with the lowest inner-val NLL wins.
    Writes tuning_grid.csv and best_params.json.
--score crps: training loss CRPS. ngboost computes the LogNormal CRPS on log(y), so CRPS is
    not comparable across distributions. The distribution is therefore fixed to the one in
    best_params.json (the NLL choice), so the two losses differ only in the loss itself; the
    lowest inner-val CRPS among those grid points wins. Other distributions are kept in the
    grid file for reference. Writes tuning_grid_crps.csv and best_params_crps.json.
"""

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from cbc_model.prediction.ngboost_model import (LABS, FeaturePrep, classification_metrics, inner_split,
                                                load_lab, make_model, mean_nll, p_stable, read_features, target)

GRID = {
    "dist": {"hgb": ["normal"], "wbc": ["normal", "lognormal"], "plt": ["normal", "lognormal"]},
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "max_depth": [3, 5],
}
N_FIT, N_SCORE = 100_000, 40_000
MAX_ROUNDS, PATIENCE = 3000, 50

_cache = {}


def tuning_data(data_dir: Path, lab: str):
    """Inner-train / inner-val samples for one component (cached per worker process)."""
    if lab not in _cache:
        features = read_features(data_dir)
        train = load_lab(data_dir, lab, features, ["train"])
        is_inner_val = inner_split(train)
        fit_df = train.loc[~is_inner_val].sample(min(N_FIT, int((~is_inner_val).sum())), random_state=0)
        score_df = train.loc[is_inner_val].sample(min(N_SCORE, int(is_inner_val.sum())), random_state=0)
        prep = FeaturePrep(features).fit(fit_df)
        _cache[lab] = (fit_df, score_df, prep.transform(fit_df), prep.transform(score_df))
    return _cache[lab]


def run_grid_point(data_dir: Path, lab: str, dist: str, learning_rate: float, max_depth: int,
                   score: str = "nll", return_predictions: bool = False):
    """Fit one setting on the inner-train sample with early stopping on the inner-val sample.

    With return_predictions, also returns the inner-val subject_id, stable label and P(stable).
    """
    fit_df, score_df, X_fit, X_score = tuning_data(data_dir, lab)
    y_fit, y_score = target(fit_df, lab, dist), target(score_df, lab, dist)
    start = time.time()
    model = make_model(dist, learning_rate, max_depth, MAX_ROUNDS, score)
    model.fit(X_fit, y_fit, X_val=X_score, Y_val=y_score, early_stopping_rounds=PATIENCE)
    n_best = model.best_val_loss_itr + 1
    val_loss = next(iter(model.evals_result["val"].values()))
    pred = model.pred_dist(X_score, max_iter=n_best)
    y_stable = score_df[f"stable_{lab}"].to_numpy(dtype=int)
    p = p_stable(pred, score_df, lab)
    row = {"lab": lab, "score": score, "dist": dist, "learning_rate": learning_rate, "max_depth": max_depth,
           "best_rounds": n_best, "rounds_run": len(val_loss), "inner_val_loss": float(val_loss[n_best - 1]),
           "inner_val_nll": mean_nll(pred, y_score),
           **{f"inner_val_{k}": v for k, v in classification_metrics(y_stable, p).items()},
           "minutes": (time.time() - start) / 60}
    if return_predictions:
        return row, score_df["subject_id"].to_numpy(), y_stable, p
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--score", choices=["nll", "crps"], default="nll")
    parser.add_argument("--labs", nargs="+", choices=LABS, default=LABS, help="components to run")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=GRID["learning_rate"])
    parser.add_argument("--wbc-plt-dist", nargs="+", choices=["normal", "lognormal"],
                        default=["normal", "lognormal"])
    parser.add_argument("--append", action="store_true", help="merge with an existing grid file")
    args = parser.parse_args()
    GRID["learning_rate"] = args.learning_rates
    GRID["dist"]["wbc"] = GRID["dist"]["plt"] = args.wbc_plt_dist
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.score == "nll" else f"_{args.score}"
    grid_file, best_file = args.out_dir / f"tuning_grid{suffix}.csv", args.out_dir / f"best_params{suffix}.json"
    if args.score == "crps":
        nll_choice = json.loads((args.out_dir / "best_params.json").read_text())

    jobs = [(lab, dist, lr, depth) for lab in args.labs
            for dist, lr, depth in itertools.product(GRID["dist"][lab], GRID["learning_rate"], GRID["max_depth"])]
    print(f"{len(jobs)} grid points, loss {args.score}, {args.workers} workers", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_grid_point, args.data_dir, *job, args.score): job for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"  {row['lab']} {row['dist']:9s} lr={row['learning_rate']:<4} depth={row['max_depth']} "
                  f"rounds={row['best_rounds']:4d}/{row['rounds_run']:4d} loss={row['inner_val_loss']:.4f} "
                  f"NLL={row['inner_val_nll']:.4f} AUROC={row['inner_val_auroc']:.4f} "
                  f"Brier={row['inner_val_brier']:.4f} ({row['minutes']:.1f} min)", flush=True)

    grid = pd.DataFrame(results)
    if args.append and grid_file.exists():
        grid = pd.concat([pd.read_csv(grid_file), grid])
    grid["score"] = grid["score"].fillna(args.score) if "score" in grid else args.score
    grid = grid.drop_duplicates(["lab", "dist", "learning_rate", "max_depth"], keep="last")
    key = "inner_val_nll" if args.score == "nll" else "inner_val_loss"
    grid = grid.sort_values(["lab", "dist", key])
    grid.to_csv(grid_file, index=False)

    best = {}
    for lab in LABS:
        rows = grid.loc[grid["lab"] == lab]
        if args.score == "crps":
            rows = rows.loc[rows["dist"] == nll_choice[lab]["dist"]]
        v = rows.sort_values(key).iloc[0]
        best[lab] = {"dist": v["dist"], "learning_rate": float(v["learning_rate"]), "max_depth": int(v["max_depth"]),
                     "grid_rounds": int(v["best_rounds"]), "score": args.score}
    best_file.write_text(json.dumps(best, indent=2))
    print(f"\nChosen settings (lowest inner-val {args.score.upper()}):")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
