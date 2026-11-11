import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


parser = argparse.ArgumentParser(description="Evaluate CBC panel scores on validation data.")
parser.add_argument("data_dir", type=Path, help="Directory containing analysis_table.parquet.")
parser.add_argument(
    "--out-dir",
    type=Path,
    default=Path.home() / "cbb7400-panel-validation-v1",
    help="Directory containing the component predictions.",
)
parser.add_argument("--min-stable-rate", type=float, default=0.90)
args = parser.parse_args()

if not 0 < args.min_stable_rate <= 1:
    parser.error("--min-stable-rate must be greater than 0 and at most 1.")

keys = ["hadm_id", "snapshot_time"]
labs = ["hgb", "wbc", "plt"]
outcomes = {
    "critical_flagged": "outcome_critical",
    "transfusion_flagged": "outcome_transfusion_24h",
    "icu_flagged": "outcome_icu_24h",
}
wbc_tail_cutoff = 43.83

labels = pd.read_parquet(
    args.data_dir / "analysis_table.parquet",
    columns=[*keys, "stable_panel", *outcomes.values()],
    filters=[("split", "==", "val")],
    engine="pyarrow",
).dropna(subset=["stable_panel"])

panel = labels.copy()
for lab in labs:
    path = args.out_dir / f"{lab}_val_predictions.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing component predictions: {path}")
    predictions = pd.read_parquet(path)
    panel = panel.merge(predictions, on=keys, how="inner", validate="one_to_one")

if panel.empty or len(panel) != len(labels):
    raise ValueError(
        f"Prediction coverage mismatch: {len(panel):,} matched rows "
        f"for {len(labels):,} labeled panels."
    )

panel["stable_panel"] = panel["stable_panel"].astype(int)
n = len(panel)
print(f"Eligible validation panels: {n:,}")
print(f"Observed panel stability: {panel['stable_panel'].mean():.2%}")
print(f"Minimum stability among flagged panels: {args.min_stable_rate:.0%}")

summary = []
for model in ("ngboost", "logistic"):
    columns = [f"p_{model}_{lab}" for lab in labs]
    probabilities = panel[columns].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError(f"Invalid component probabilities for {model}.")

    ranked = panel.assign(score=probabilities.min(axis=1)).sort_values(
        "score", ascending=False, kind="stable"
    )
    scores = ranked["score"].to_numpy()
    y = ranked["stable_panel"].to_numpy()

    # Evaluate each threshold after including all records with the same score.
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    flagged = ends + 1
    stable_flagged = np.cumsum(y)[ends]
    unstable_flagged = flagged - stable_flagged

    curve = pd.DataFrame({
        "threshold": scores[ends],
        "flagged": flagged,
        "coverage": flagged / n,
        "stable_flagged": stable_flagged,
        "unstable_flagged": unstable_flagged,
        "stable_rate_flagged": stable_flagged / flagged,
        "unstable_rate_flagged": unstable_flagged / flagged,
    })
    for output_name, source_name in outcomes.items():
        curve[output_name] = np.cumsum(ranked[source_name].to_numpy())[ends]

    row = {
        "model": model,
        "n_panels": n,
        "auroc": roc_auc_score(y, scores),
        "ap": average_precision_score(y, scores),
    }
    if model == "ngboost":
        tail = ranked["sd_ngboost_wbc"].to_numpy() > wbc_tail_cutoff
        row["wbc_tail_in_panel_cohort"] = int(tail.sum())
        curve["wbc_tail_flagged"] = np.cumsum(tail)[ends]

    curve.to_csv(args.out_dir / f"{model}_panel_threshold_curve.csv", index=False)
    feasible = curve.loc[curve["stable_rate_flagged"] >= args.min_stable_rate]
    if feasible.empty:
        row.update(status="no_feasible_threshold", flagged=0, coverage=0.0)
    else:
        row.update(status="candidate_threshold", **feasible.iloc[-1].to_dict())
    summary.append(row)

result = pd.DataFrame(summary)
result.to_csv(args.out_dir / "panel_validation_summary.csv", index=False)
print("\n=== Panel validation comparison ===")
print(result.T.to_string(float_format=lambda x: f"{x:.6f}"))
print(f"\nSaved summary and threshold curves to {args.out_dir}")
