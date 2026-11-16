"""Train the final NGBoost model for each CBC component and evaluate it on validation and test.

    python run_component_validation.py <data_dir> --out-dir ~/mimic_outputs/model_revision [--labs hgb wbc plt]
        [--params best_params_crps.json]

Needs best_params.json from tune_ngboost.py (or the file given by --params, read from the
directory of --out-dir or its parent). The training loss (NLL or CRPS) comes from that file.
For each component:
1. Fit missing-value handling on inner-train (80% of train patients): counts -> 0, other
   features -> median + missing-value indicator.
2. Fit NGBoost on inner-train with early stopping on inner-val (the other 20% of train
   patients). The number of rounds is the best inner-val loss round; val and test are not used.
3. Loss curves per round, in the training loss: inner-train (fixed 100,000-row sample),
   inner-val (used for early stopping) and validation (monitoring only, not used for any choice).
4. P(stable) = predicted probability mass inside the stable interval; AUROC, AP, Brier and NLL
   on validation and test. Predictions are saved for the panel analysis and the decision layer.
"""

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cbc_model.prediction.ngboost_model import (KEYS, LABS, FeaturePrep, classification_metrics, inner_split,
                                                load_lab, make_model, mean_nll, p_stable, read_features, target)

MAX_ROUNDS, PATIENCE = 8000, 100
CURVE_SAMPLE = 100_000


def staged_loss(model, X: np.ndarray, y: np.ndarray, n_rounds: int) -> np.ndarray:
    """Training loss after each boosting round (same arithmetic as NGBRegressor.pred_param and the
    early-stopping loss, without storing every stage)."""
    params = np.ones((X.shape[0], model.Dist.n_params)) * model.init_params
    out = np.empty(n_rounds)
    for i, (trees, scale, cols) in enumerate(zip(model.base_models, model.scalings, model.col_idxs)):
        if i == n_rounds:
            break
        params -= model.learning_rate * scale * np.array([t.predict(X[:, cols]) for t in trees]).T
        out[i] = model.Manifold(params.T).total_score(y)
    return out


def plot_curve(ax, curve: pd.DataFrame, lab: str, settings: dict, n_best: int):
    cols = ["inner_train_loss", "inner_val_loss", "val_loss"]
    ax.plot(curve["round"], curve[cols[0]], color="#7f7f7f", lw=1.5, label="inner-train")
    ax.plot(curve["round"], curve[cols[1]], color="#1f4e79", lw=2, label="inner-val (early stopping)")
    ax.plot(curve["round"], curve[cols[2]], color="#c0504d", lw=1.5, ls="--", label="validation (monitor only)")
    ax.axvline(n_best, color="black", lw=1, ls=":", label=f"chosen: {n_best} rounds")
    lo = min(curve[cols].iloc[len(curve) // 10:].min())
    hi = max(curve[cols].iloc[len(curve) // 10:].max())
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.6 * (hi - lo))
    ax.set_xlabel("boosting round")
    score = settings.get("score", "nll")
    ax.set_ylabel("mean negative log-likelihood" if score == "nll" else
                  "mean CRPS" + (" (on log scale)" if settings["dist"] == "lognormal" else ""))
    ax.set_title(f"{lab.upper()}: {settings['dist']}, {score.upper()}, lr {settings['learning_rate']}, "
                 f"depth {settings['max_depth']}")
    ax.legend(frameon=False, fontsize=8)


def run_lab(data_dir: Path, out_dir: Path, lab: str, settings: dict) -> dict:
    start = time.time()
    features = read_features(data_dir)
    train = load_lab(data_dir, lab, features, ["train"])
    evaluation = load_lab(data_dir, lab, features, ["val", "test"])
    is_inner_val = inner_split(train)
    inner_train, inner_val = train.loc[~is_inner_val], train.loc[is_inner_val]
    dist, score = settings["dist"], settings.get("score", "nll")
    print(f"\n=== {lab.upper()}: {len(inner_train):,} inner-train, {len(inner_val):,} inner-val, "
          f"{(evaluation.split == 'val').sum():,} val, {(evaluation.split == 'test').sum():,} test ===", flush=True)

    prep = FeaturePrep(features).fit(inner_train)
    X_fit, X_stop = prep.transform(inner_train), prep.transform(inner_val)
    y_fit, y_stop = target(inner_train, lab, dist), target(inner_val, lab, dist)
    print(f"{X_fit.shape[1]} model inputs ({X_fit.shape[1] - len(features)} missing-value indicators); "
          f"settings {settings}", flush=True)

    model = make_model(dist, settings["learning_rate"], settings["max_depth"], MAX_ROUNDS, score)
    model.fit(X_fit, y_fit, X_val=X_stop, Y_val=y_stop, early_stopping_rounds=PATIENCE)
    n_best = model.best_val_loss_itr + 1
    n_run = len(model.base_models)
    print(f"Early stopping: best inner-val {score.upper()} at round {n_best} of {n_run} run "
          f"({(time.time() - start) / 60:.1f} min)", flush=True)

    # Loss curves over every round that was run.
    sample = inner_train.sample(min(CURVE_SAMPLE, len(inner_train)), random_state=0)
    val = evaluation.loc[evaluation.split == "val"]
    curve = pd.DataFrame({
        "round": np.arange(1, n_run + 1),
        "inner_train_loss": staged_loss(model, prep.transform(sample), target(sample, lab, dist), n_run),
        "inner_val_loss": next(iter(model.evals_result["val"].values()))[:n_run],
        "val_loss": staged_loss(model, prep.transform(val), target(val, lab, dist), n_run),
    })
    curve.to_csv(out_dir / f"loss_curve_{lab}.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    plot_curve(ax, curve, lab, settings, n_best)
    fig.tight_layout()
    fig.savefig(out_dir / f"loss_curve_{lab}.png", dpi=150)
    plt.close(fig)

    # Evaluation on validation and test with the chosen number of rounds.
    rows, predictions = [], []
    for split in ("val", "test"):
        part = evaluation.loc[evaluation.split == split]
        pred = model.pred_dist(prep.transform(part), max_iter=n_best)
        p = p_stable(pred, part, lab)
        y = part[f"stable_{lab}"].to_numpy(dtype=int)
        rows.append({"lab": lab, "split": split, "n": len(part), "stable_rate": y.mean(),
                     **classification_metrics(y, p), "nll": mean_nll(pred, target(part, lab, dist)),
                     "score": score, "dist": dist, "learning_rate": settings["learning_rate"],
                     "max_depth": settings["max_depth"], "rounds": n_best})
        predictions.append(part[KEYS].assign(split=split, **{f"p_ngboost_{lab}": p,
                                                              f"pred_mean_{lab}": pred.mean(),
                                                              f"pred_sd_{lab}": pred.std()}))
    pd.concat(predictions).to_parquet(out_dir / f"{lab}_predictions.parquet", index=False)
    with open(out_dir / f"ngboost_{lab}.pkl", "wb") as f:
        pickle.dump({"model": model, "n_rounds": n_best, "prep": prep, "settings": settings}, f)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / f"metrics_{lab}.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(f"{lab.upper()} done in {(time.time() - start) / 60:.1f} min", flush=True)
    return {"lab": lab, "n_best": n_best, "settings": settings}


def combine_outputs(out_dir: Path, best: dict):
    """Rebuild the combined metrics table and loss-curve figure from whatever components are done."""
    done = [lab for lab in LABS if (out_dir / f"metrics_{lab}.csv").exists()]
    pd.concat([pd.read_csv(out_dir / f"metrics_{lab}.csv") for lab in done]).to_csv(
        out_dir / "component_metrics.csv", index=False)
    fig, axes = plt.subplots(1, len(done), figsize=(6 * len(done), 4.2), squeeze=False)
    for ax, lab in zip(axes[0], done):
        curve = pd.read_csv(out_dir / f"loss_curve_{lab}.csv")
        n_best = int(pd.read_csv(out_dir / f"metrics_{lab}.csv")["rounds"].iloc[0])
        plot_curve(ax, curve, lab, best[lab], n_best)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
    parser.add_argument("--labs", nargs="+", choices=LABS, default=LABS)
    parser.add_argument("--params", default="best_params.json", help="settings file from tune_ngboost.py")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    params = next(p for p in (args.out_dir / args.params, args.out_dir.parent / args.params) if p.exists())
    best = json.loads(params.read_text())
    print(f"Settings from {params}", flush=True)
    for lab in args.labs:
        run_lab(args.data_dir, args.out_dir, lab, best[lab])
    combine_outputs(args.out_dir, best)
    print(f"\nSaved metrics, loss curves and predictions to {args.out_dir}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
