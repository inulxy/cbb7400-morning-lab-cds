"""Retrospective validation summary for the reusable CBC decision layer.

Run in the project folder, next to decision_layer_final.py:
    python decision_layer_validation.py [--data-dir ~/mimic_outputs/cbc] [--pred-dir ~/mimic_outputs/model_revision]

Reads the local analysis table and the final NGBoost component predictions
(~/mimic_outputs/model_revision/<lab>_predictions.parquet, validation rows only). Prints ONLY aggregate
results; no row-level patient data is exported or displayed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from decision_layer_final import (
    PROBABILITY_COLUMNS,
    RECOMMENDATION_ORDER,
    STABILITY_THRESHOLD,
    apply_decision_layer,
)

DATA_DIR = Path.home() / "mimic_outputs" / "cbc"               # run_preprocess.py output
PRED_DIR = Path.home() / "mimic_outputs" / "model_revision"    # run_component_validation.py output
KEYS = ["hadm_id", "snapshot_time"]


def load_validation_data(data_dir: Path = DATA_DIR, pred_dir: Path = PRED_DIR) -> pd.DataFrame:
    """Join the component predictions to the validation cohort."""
    predictions = None
    for lab in ("hgb", "wbc", "plt"):
        column = f"p_ngboost_{lab}"
        path = pred_dir / f"{lab}_predictions.parquet"
        part = pd.read_parquet(path, columns=KEYS + ["split", column])
        part = part.loc[part["split"].eq("val"), KEYS + [column]]
        if part[KEYS].isna().any().any() or part.duplicated(KEYS).any():
            raise ValueError(f"Missing/duplicate prediction keys: {path.name}")
        predictions = (
            part if predictions is None
            else predictions.merge(part, on=KEYS, how="inner", validate="one_to_one")
        )

    # Filter before joining; eligibility follows the original component scripts.
    analysis = pd.read_parquet(data_dir / "analysis_table.parquet")
    analysis = analysis.loc[analysis["split"].eq("val")].copy()
    if analysis.duplicated(KEYS).any():
        raise ValueError("Duplicate patient-evening keys in analysis table")
    merged = analysis.merge(predictions, on=KEYS, how="inner", validate="one_to_one")
    print(f"Matched prediction rows: {len(predictions):,}")
    print(f"Final validation rows: {len(merged):,}")
    return merged


def select_threshold(df: pd.DataFrame, target: float = 0.90, min_omitted: int = 10) -> float:
    """Lowest threshold on min(P(stable)) with >= target all-stable among omissions (no rules)."""
    score = df[PROBABILITY_COLUMNS].min(axis=1).to_numpy()
    stable = df[["stable_hgb", "stable_wbc", "stable_plt"]].eq(1).all(axis=1).to_numpy()
    order = np.argsort(-score, kind="stable")
    precision = np.cumsum(stable[order]) / np.arange(1, len(score) + 1)
    ok = np.flatnonzero(precision >= target)
    ok = ok[ok >= min_omitted - 1]
    if not len(ok):
        raise ValueError("No threshold reaches the target precision.")
    return float(score[order][ok.max()])


def precision_by_recommendation(df: pd.DataFrame) -> pd.DataFrame:
    """Compare observed stability of omitted components before/after rules."""
    stable = {
        lab: df[f"stable_{lab}"].eq(1) for lab in ("hgb", "wbc", "plt")
    }
    correct = {
        "Omit CBC": stable["hgb"] & stable["wbc"] & stable["plt"],
        "Hb/Hct only": stable["wbc"] & stable["plt"],
        "WBC only": stable["hgb"] & stable["plt"],
        "PLT only": stable["hgb"] & stable["wbc"],
    }
    rows = []
    for stage, column in (
        ("Before safety rules", "prediction_recommendation"),
        ("After safety rules", "final_recommendation"),
    ):
        for recommendation, accurate in correct.items():
            selected = df[column].eq(recommendation)
            total = int(selected.sum())
            true = int((selected & accurate).sum())
            rows.append({
                "Stage": stage,
                "Recommendation": recommendation,
                "Total": total,
                "Correct": true,
                "Incorrect": total - true,
                "Precision (%)": round(100 * true / total, 2) if total else float("nan"),
            })
    return pd.DataFrame(rows)


def outcomes_among_omissions(df: pd.DataFrame) -> pd.DataFrame:
    """Count observed subsequent outcomes for full-CBC omission groups."""
    outcomes = [
        "outcome_critical", "outcome_transfusion_24h", "outcome_icu_24h"
    ]
    rows = []
    for stage, column in (
        ("Before safety rules", "prediction_recommendation"),
        ("After safety rules", "final_recommendation"),
    ):
        selected = df[column].eq("Omit CBC")
        row = {"Stage": stage, "CBCs omitted": int(selected.sum())}
        for outcome in outcomes:
            values = df.loc[selected, outcome]
            # The original report treated missing outcome values as zero.
            row[outcome] = int(values.eq(1).sum())
            row[f"{outcome}_missing"] = int(values.isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    args = parser.parse_args()
    df = load_validation_data(args.data_dir.expanduser(), args.pred_dir.expanduser())
    print(f"Threshold re-derived on validation: {select_threshold(df):.6f} "
          f"(STABILITY_THRESHOLD = {STABILITY_THRESHOLD})")
    df = apply_decision_layer(df)
    print("\n--- Safety rule triggers ---")
    rule_cols = [c for c in df if c.startswith("R") and "_" in c and c[1:2].isdigit()]
    print(df[rule_cols].sum().sort_values(ascending=False).to_string())
    print(f"\nPatient-evenings with any override: {int(df['safety_override'].sum()):,}")

    for stage, column in (
        ("Before safety rules", "prediction_recommendation"),
        ("After safety rules", "final_recommendation"),
    ):
        counts = df[column].value_counts().reindex(RECOMMENDATION_ORDER, fill_value=0)
        print(f"\n--- Recommendations: {stage} ---")
        print(pd.DataFrame({
            "Count": counts,
            "Percent": (100 * counts / len(df)).round(2),
        }).to_string())

    print("\n--- Precision by recommendation ---")
    print(precision_by_recommendation(df).to_string(index=False))
    print("\n--- Subsequent outcomes among complete CBC omissions ---")
    print(outcomes_among_omissions(df).to_string(index=False))
    print("\nNote: these are validation-set associations, not clinical safety claims.")


if __name__ == "__main__":
    main()
