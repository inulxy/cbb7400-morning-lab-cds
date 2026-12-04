"""Plot cached LR/RF predictions together with frozen NGBoost curve coordinates.

This entry point never fits a model.  LR/RF curves and metrics are checked from
the cached baseline CSVs; NGBoost coordinates are read from the aggregate Excel
workbook and its legend values are the frozen final-test metrics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

LABS = ("hgb", "wbc", "plt")
BASELINE_MODELS = ("lr", "rf")
COLORS = {"lr": "#35618f", "rf": "#d95f02", "ngboost": "#2ca02c"}
CALIBRATION_BINS = 10
METRIC_COLUMNS = {"roc": "auroc", "pr": "ap", "calibration": "brier"}
NGBOOST_METRICS = {
    "hgb": {"auroc": 0.8061, "ap": 0.9609, "brier": 0.0907},
    "wbc": {"auroc": 0.7579, "ap": 0.9147, "brier": 0.1409},
    "plt": {"auroc": 0.8137, "ap": 0.9661, "brier": 0.0916},
}
CURVE_COLUMNS = {
    "roc": ("fpr", "tpr"),
    "pr": ("recall", "precision"),
    "calibration": ("mean_predicted_probability", "fraction_of_positives"),
}


def validate_baselines(predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    required_predictions = {"lab", "model", "y_true", "probability"}
    required_metrics = {"lab", "model", "auroc", "ap", "brier", "n", "stable_rate"}
    if missing := required_predictions - set(predictions):
        raise ValueError(f"Predictions CSV is missing columns: {sorted(missing)}")
    if missing := required_metrics - set(metrics):
        raise ValueError(f"Metrics CSV is missing columns: {sorted(missing)}")
    expected = {(lab, model) for lab in LABS for model in BASELINE_MODELS}
    prediction_groups = set(map(tuple, predictions[["lab", "model"]].drop_duplicates().to_numpy()))
    metric_groups = set(map(tuple, metrics[["lab", "model"]].drop_duplicates().to_numpy()))
    if prediction_groups != expected or metric_groups != expected:
        raise ValueError("Baseline CSVs must each contain exactly LR/RF x HGB/WBC/PLT groups")

    for lab, model in sorted(expected):
        part = predictions.query("lab == @lab and model == @model")
        row = metrics.query("lab == @lab and model == @model").iloc[0]
        calculated = {
            "n": len(part),
            "stable_rate": part["y_true"].mean(),
            "auroc": roc_auc_score(part["y_true"], part["probability"]),
            "ap": average_precision_score(part["y_true"], part["probability"]),
            "brier": brier_score_loss(part["y_true"], part["probability"]),
        }
        for name, value in calculated.items():
            tolerance = 0 if name == "n" else 1e-10
            if abs(float(row[name]) - float(value)) > tolerance:
                raise ValueError(f"Cached {model}/{lab} {name} does not match predictions")


def load_ngboost_curves(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":          # written by export_benchmark_curves.py
        curves = pd.read_csv(path)
    else:
        curves = pd.read_excel(path, sheet_name="ngboost_test_curves")
    required = {"curve", "lab", *(column for pair in CURVE_COLUMNS.values() for column in pair)}
    if missing := required - set(curves):
        raise ValueError(f"NGBoost workbook is missing columns: {sorted(missing)}")
    curves["curve"] = curves["curve"].astype(str).str.strip().str.lower()
    curves["lab"] = curves["lab"].astype(str).str.strip().str.lower()
    expected = {(curve, lab) for curve in CURVE_COLUMNS for lab in LABS}
    actual = set(map(tuple, curves[["curve", "lab"]].drop_duplicates().to_numpy()))
    if actual != expected:
        raise ValueError(f"Expected curve/lab groups {sorted(expected)}, found {sorted(actual)}")

    validated = []
    for curve, lab in sorted(expected):
        x_name, y_name = CURVE_COLUMNS[curve]
        part = curves.query("curve == @curve and lab == @lab").copy()
        part[x_name] = pd.to_numeric(part[x_name], errors="coerce")
        part[y_name] = pd.to_numeric(part[y_name], errors="coerce")
        if part[[x_name, y_name]].isna().any().any():
            raise ValueError(f"NGBoost {curve}/{lab} has missing or nonnumeric coordinates")
        if not part[x_name].between(0, 1).all() or not part[y_name].between(0, 1).all():
            raise ValueError(f"NGBoost {curve}/{lab} has coordinates outside [0, 1]")
        if len(part) < 2:
            raise ValueError(f"NGBoost {curve}/{lab} has fewer than two points")
        if not (part[x_name].diff().dropna() >= 0).all():
            raise ValueError(f"NGBoost {curve}/{lab} {x_name} is not sorted")
        validated.append(part)
        print(f"Validated NGBoost {curve}/{lab}: {len(part)} points")
    return pd.concat(validated, ignore_index=True)


def _baseline_curve(part: pd.DataFrame, curve: str) -> tuple[pd.Series, pd.Series]:
    if curve == "roc":
        x, y, _ = roc_curve(part["y_true"], part["probability"])
    elif curve == "pr":
        y, x, _ = precision_recall_curve(part["y_true"], part["probability"])
    else:
        y, x = calibration_curve(
            part["y_true"], part["probability"], n_bins=CALIBRATION_BINS, strategy="quantile"
        )
    return x, y


def plot_comparison(
    curve: str,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    path: Path,
    ngboost_curves: pd.DataFrame | None = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metric_name = METRIC_COLUMNS[curve]
    for ax, lab in zip(axes, LABS):
        prevalence = None
        for model in BASELINE_MODELS:
            part = predictions.query("lab == @lab and model == @model")
            x, y = _baseline_curve(part, curve)
            value = metrics.query("lab == @lab and model == @model").iloc[0][metric_name]
            prevalence = float(part["y_true"].mean())
            ax.plot(x, y, lw=2, marker="o" if curve == "calibration" else None,
                    color=COLORS[model], label=f"{model.upper()} ({value:.3f})")
        if ngboost_curves is not None:
            x_name, y_name = CURVE_COLUMNS[curve]
            part = ngboost_curves.query("curve == @curve and lab == @lab")
            ax.plot(part[x_name], part[y_name], lw=2,
                    marker="o" if curve == "calibration" else None, color=COLORS["ngboost"],
                    label=f"NGBoost ({NGBOOST_METRICS[lab][metric_name]:.3f})")
        if curve == "roc":
            ax.plot([0, 1], [0, 1], color="0.65", ls="--", lw=1)
            ax.set(xlabel="False-positive rate", ylabel="True-positive rate")
        elif curve == "pr":
            ax.axhline(prevalence, color="0.65", ls="--", lw=1, label="prevalence")
            ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
        else:
            ax.plot([0, 1], [0, 1], color="0.65", ls="--", lw=1)
            ax.set(xlabel="Mean predicted probability", ylabel="Observed stable proportion",
                   xlim=(0, 1), ylim=(0, 1))
        ax.set_title(lab.upper())
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    titles = {
        "roc": "Test ROC curves (area in legend)",
        "pr": "Test precision-recall curves (AP in legend)",
        "calibration": "Test calibration (Brier in legend)",
    }
    fig.suptitle(titles[curve])
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc(predictions: pd.DataFrame, path: Path, metrics: pd.DataFrame | None = None) -> None:
    metrics = metrics if metrics is not None else metrics_from_predictions(predictions)
    plot_comparison("roc", predictions, metrics, path)


def plot_pr(predictions: pd.DataFrame, path: Path, metrics: pd.DataFrame | None = None) -> None:
    metrics = metrics if metrics is not None else metrics_from_predictions(predictions)
    plot_comparison("pr", predictions, metrics, path)


def plot_calibration(predictions: pd.DataFrame, path: Path, metrics: pd.DataFrame | None = None) -> None:
    metrics = metrics if metrics is not None else metrics_from_predictions(predictions)
    plot_comparison("calibration", predictions, metrics, path)


def metrics_from_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lab, model), part in predictions.groupby(["lab", "model"]):
        rows.append({"lab": lab, "model": model, "n": len(part),
                     "stable_rate": part["y_true"].mean(),
                     "auroc": roc_auc_score(part["y_true"], part["probability"]),
                     "ap": average_precision_score(part["y_true"], part["probability"]),
                     "brier": brier_score_loss(part["y_true"], part["probability"])})
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=Path("baseline_evaluation/baseline_test_predictions.csv"))
    parser.add_argument("--metrics", type=Path,
                        default=Path("baseline_evaluation/baseline_test_metrics.csv"))
    parser.add_argument("--ngboost-curves", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("baseline_evaluation"))
    parser.add_argument("--prefix", default="three_model_test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions)
    metrics = pd.read_csv(args.metrics)
    validate_baselines(predictions, metrics)
    curves = load_ngboost_curves(args.ngboost_curves)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for curve in CURVE_COLUMNS:
        path = args.out_dir / f"{args.prefix}_{curve}.png"
        plot_comparison(curve, predictions, metrics, path, curves)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
