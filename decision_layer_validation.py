"""Retrospective validation summary for the reusable CBC decision layer.

Run in the project folder after placing decision_layer_clean.py beside it:
    python run_decision_layer_validation.py

Reads local MIMIC-derived data and component predictions. Prints ONLY aggregate
results; no row-level patient data is exported or displayed.
"""

from pathlib import Path

import pandas as pd

from decision_layer_clean import (
    RECOMMENDATION_ORDER,
    apply_decision_layer,
)

DATA_DIR = Path.home() / "mimic_outputs" / "cbc"
PRED_DIR = Path.home() / "cbb7400-panel-validation-v1"
KEYS = ["hadm_id", "snapshot_time"]


def load_validation_data() -> pd.DataFrame:
    """Join the component predictions to the validation cohort."""
    predictions = None
    for lab in ("hgb", "wbc", "plt"):
        column = f"p_ngboost_{lab}"
        path = PRED_DIR / f"{lab}_val_predictions.parquet"
        part = pd.read_parquet(path, columns=KEYS + [column])
        if part[KEYS].isna().any().any() or part.duplicated(KEYS).any():
            raise ValueError(f"Missing/duplicate prediction keys: {path.name}")
        predictions = (
            part if predictions is None
            else predictions.merge(part, on=KEYS, how="inner", validate="one_to_one")
        )

    # Filter before joining; eligibility follows the original component scripts.
    analysis = pd.read_parquet(DATA_DIR / "analysis_table.parquet")
    analysis = analysis.loc[analysis["split"].eq("val")].copy()
    if analysis.duplicated(KEYS).any():
        raise ValueError("Duplicate patient-evening keys in analysis table")
    merged = analysis.merge(predictions, on=KEYS, how="inner", validate="one_to_one")
    print(f"Matched prediction rows: {len(predictions):,}")
    print(f"Final validation rows: {len(merged):,}")
    return merged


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
    df = apply_decision_layer(load_validation_data())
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
