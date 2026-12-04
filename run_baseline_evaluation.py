"""Fit fixed LR/RF baselines on official train and evaluate once on test.

Hyperparameters are fixed per lab in this script and do not depend on tuning CSVs.

Training protocol matches the NGBoost evaluation at the official-split level:
official validation and test rows are never used for fitting FeaturePrep or a model.
NGBoost additionally divides official train into inner-train/inner-val for early
stopping; LR and RF need no early stopping and therefore fit all official train rows.

Example:
    python run_baseline_evaluation.py /absolute/path/to/cbc \
        --out-dir baseline_evaluation

To print the fixed configuration without reading data or fitting models:
    python run_baseline_evaluation.py --check-config
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cbc_model.prediction.ngboost_model import KEYS, FeaturePrep, load_lab, read_features
from plot_model_comparison import plot_calibration, plot_pr, plot_roc

SEED = 7400
LABS = ("hgb", "wbc", "plt")
MODELS = ("lr", "rf")
LR_C = {"hgb": 0.1, "wbc": 0.1, "plt": 1.0}
RF_PARAMS = {
    "hgb": {"max_depth": 20, "min_samples_leaf": 20},
    "wbc": {"max_depth": 20, "min_samples_leaf": 10},
    "plt": {"max_depth": 20, "min_samples_leaf": 20},
}
RF_ESTIMATORS = 100


def make_estimator(model_name: str, lab: str):
    if model_name == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=LR_C[lab], max_iter=1000, random_state=SEED),
        )
    settings = RF_PARAMS[lab]
    return RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        max_depth=settings["max_depth"],
        min_samples_leaf=settings["min_samples_leaf"],
        max_features="sqrt",
        random_state=SEED,
        n_jobs=-1,
    )


def evaluate(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = read_features(data_dir)
    metric_rows: list[dict] = []
    prediction_parts: list[pd.DataFrame] = []

    for lab in LABS:
        # Each lab has its own eligible-row set. Nothing from val/test is fitted.
        train = load_lab(data_dir, lab, features, ["train"])
        test = load_lab(data_dir, lab, features, ["test"])
        prep = FeaturePrep(features).fit(train)
        x_train, x_test = prep.transform(train), prep.transform(test)
        y_train = train[f"stable_{lab}"].to_numpy(dtype=int)
        y_test = test[f"stable_{lab}"].to_numpy(dtype=int)

        for model_name in MODELS:
            estimator = make_estimator(model_name, lab)
            estimator.fit(x_train, y_train)
            # float64, so the saved predictions reproduce the saved metrics exactly
            probability = estimator.predict_proba(x_test)[:, 1].astype("float64")
            settings = (
                {"C": LR_C[lab]}
                if model_name == "lr"
                else {
                    **RF_PARAMS[lab],
                    "n_estimators": RF_ESTIMATORS,
                    "max_features": "sqrt",
                }
            )
            metric_rows.append(
                {
                    "model": model_name,
                    "lab": lab,
                    "split": "test",
                    "n": len(test),
                    "stable_rate": float(y_test.mean()),
                    "auroc": float(roc_auc_score(y_test, probability)),
                    "ap": float(average_precision_score(y_test, probability)),
                    "brier": float(brier_score_loss(y_test, probability)),
                    "train_protocol": "official_train_only",
                    "settings": json.dumps(settings, sort_keys=True),
                }
            )
            prediction_parts.append(
                test[KEYS]
                .assign(
                    subject_id=test["subject_id"].to_numpy(),
                    split="test",
                    lab=lab,
                    model=model_name,
                    y_true=y_test,
                    probability=probability,
                )
                [[*KEYS, "subject_id", "split", "lab", "model", "y_true", "probability"]]
            )
            print(
                f"{model_name.upper()} {lab.upper()}: n={len(test):,}, "
                f"AUROC={metric_rows[-1]['auroc']:.4f}, AP={metric_rows[-1]['ap']:.4f}, "
                f"Brier={metric_rows[-1]['brier']:.4f}",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows).sort_values(["model", "lab"]).reset_index(drop=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    return metrics, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path, nargs="?", help="Directory containing analysis_table.parquet")
    parser.add_argument("--out-dir", type=Path, default=Path("baseline_evaluation"))
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Print fixed parameters without reading data or fitting models.",
    )
    args = parser.parse_args()
    if not args.check_config and args.data_dir is None:
        parser.error("data_dir is required unless --check-config is used")
    return args


def main() -> None:
    args = parse_args()
    print(f"Fixed LR C: {LR_C}")
    print(f"Fixed RF settings: {RF_PARAMS}")
    print(f"RF shared settings: n_estimators={RF_ESTIMATORS}, max_features='sqrt'")
    print("Protocol: FeaturePrep and LR/RF fit on official train only; test is evaluation only.")
    if args.check_config:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics, predictions = evaluate(args.data_dir)
    metrics.to_csv(args.out_dir / "baseline_test_metrics.csv", index=False)
    predictions.to_csv(args.out_dir / "baseline_test_predictions.csv", index=False)
    plot_roc(predictions, args.out_dir / "baseline_test_roc.png", metrics)
    plot_pr(predictions, args.out_dir / "baseline_test_pr.png", metrics)
    plot_calibration(predictions, args.out_dir / "baseline_test_calibration.png", metrics)
    print(f"Saved 6 metric rows, predictions, and three figures to {args.out_dir}")


if __name__ == "__main__":
    main()
