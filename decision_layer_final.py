"""CBC testing decision layer for the CBB 7400 research project.

The threshold and safety cutoffs were chosen for exploratory validation; Hb/Hct-only is a testing label:
only hemoglobin (not hematocrit) was modeled.
"""

import numpy as np
import pandas as pd

# Threshold selected on the validation set with the final NGBoost models
# (~/mimic_outputs/model_revision): the lowest threshold on min(P(stable)) at which at
# least 90% of omitted CBCs are stable in all three components, before safety rules.
# Re-derived by select_threshold() below. Keep fixed for the test set.
# (0.870938 was the same rule applied to the earlier, pre-revision predictions.)
STABILITY_THRESHOLD = 0.906945

PROBABILITY_COLUMNS = ["p_ngboost_hgb", "p_ngboost_wbc", "p_ngboost_plt"]
SAFETY_COLUMNS = [
    "transfusion_48h", "rule_recent_surgery", "heparin_iv_active",
    "heme_onc_unit", "svc_OMED", "med_chemo_14d", "hgb_last",
    "wbc_last", "plt_last", "hgb_n_72h", "wbc_n_72h", "plt_n_72h",
]
RECOMMENDATION_ORDER = [
    "Omit CBC", "Hb/Hct only", "WBC only", "PLT only", "Retain CBC"
]


def apply_decision_layer(data: pd.DataFrame, threshold: float = STABILITY_THRESHOLD) -> pd.DataFrame:
    """Return a copy of *data* with recommendations and safety override flags.

    Required inputs are the hemoglobin, white blood cell count, and platelet
    count probabilities, plus safety features.
    """
    required = PROBABILITY_COLUMNS + SAFETY_COLUMNS
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing decision-layer columns: {missing}")
    if not 0 <= threshold <= 1:
        raise ValueError("The stability threshold must be between 0 and 1.")

    result = data.copy()
    probs = result[PROBABILITY_COLUMNS]
    if not np.isfinite(probs.to_numpy(dtype=float)).all():
        raise ValueError("Predicted probabilities must be finite and nonmissing.")
    if ((probs < 0) | (probs > 1)).any().any():
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    hgb_ok = result["p_ngboost_hgb"] >= threshold
    wbc_ok = result["p_ngboost_wbc"] >= threshold
    plt_ok = result["p_ngboost_plt"] >= threshold

    result["panel_score"] = probs.min(axis=1)
    result["prediction_recommendation"] = np.select(
        [
            hgb_ok & wbc_ok & plt_ok,
            ~hgb_ok & wbc_ok & plt_ok,
            hgb_ok & ~wbc_ok & plt_ok,
            hgb_ok & wbc_ok & ~plt_ok,
        ],
        RECOMMENDATION_ORDER[:4],
        default="Retain CBC",
    )

    # These are proposed conservative research overrides, not validated rules.
    rules = {
        "R1_transfusion": result["transfusion_48h"].fillna(0).eq(1),
        "R2_surgery": result["rule_recent_surgery"].fillna(0).eq(1),
        "R3_heparin": result["heparin_iv_active"].fillna(0).eq(1),
        "R4_hematology_oncology": (
            result["heme_onc_unit"].fillna(0).eq(1)
            | result["svc_OMED"].fillna(0).eq(1)
        ),
        "R5_chemotherapy": result["med_chemo_14d"].fillna(0).eq(1),
        "R6_critical_hgb": result["hgb_last"].le(7.0).fillna(False),
        "R7_critical_wbc": (
            result["wbc_last"].le(1.0) | result["wbc_last"].ge(40.0)
        ).fillna(False),
        "R8_critical_plt": (
            result["plt_last"].le(20.0) | result["plt_last"].ge(800.0)
        ).fillna(False),
        "R9_missing_history": (
            result["hgb_n_72h"].fillna(0).eq(0)
            | result["wbc_n_72h"].fillna(0).eq(0)
            | result["plt_n_72h"].fillna(0).eq(0)
        ),
    }
    for name, triggered in rules.items():
        result[name] = triggered

    result["safety_override"] = result[list(rules)].any(axis=1)
    result["final_recommendation"] = result["prediction_recommendation"].mask(
        result["safety_override"], "Retain CBC"
    )

    rule_descriptions = {
        "R1_transfusion": "a blood-bank order was recorded in the previous 48 hours",
        "R2_surgery": "a PACU stay was recorded in the previous 48 hours (a proxy for recent surgery)",
        "R3_heparin": "IV heparin was active at the 8 p.m. snapshot",
        "R4_hematology_oncology": "a hematology/oncology care indicator was present",
        "R5_chemotherapy": "chemotherapy administration was recorded within the previous 14 days",
        "R6_critical_hgb": "the most recent hemoglobin was at or below 7.0 g/dL",
        "R7_critical_wbc": "the most recent WBC was at or below 1.0 or at or above 40.0 K/µL",
        "R8_critical_plt": "the most recent platelet count was at or below 20 or at or above 800 K/µL",
        "R9_missing_history": "at least one of hemoglobin, white blood cell count, or platelet count lacked a measurement in the previous 72 hours",
    }

    model_descriptions = {
        "Omit CBC": (
            "hemoglobin (Hb), white blood cell count (WBC), and platelet "
            "count (PLT) all met the predicted stability threshold"
        ),
        "Hb/Hct only": (
            "white blood cell count (WBC) and platelet count (PLT) met the "
            "predicted stability threshold, but hemoglobin (Hb) did not; "
            "hematocrit (Hct) was not separately predicted by the model"
        ),
        "WBC only": (
            "hemoglobin (Hb) and platelet count (PLT) met the predicted "
            "stability threshold, but white blood cell count (WBC) did not"
        ),
        "PLT only": (
            "hemoglobin (Hb) and white blood cell count (WBC) met the "
            "predicted stability threshold, but platelet count (PLT) did not"
        ),
        "Retain CBC": (
            "at least two of hemoglobin (Hb), white blood cell count (WBC), "
            "and platelet count (PLT) did not meet the predicted "
            "stability threshold"
        ),
    }

    result["model_reason"] = result["prediction_recommendation"].map(
        model_descriptions
    )

    rule_names = list(rule_descriptions)
    triggered_rows = result[rule_names].to_numpy(dtype=bool)
    result["safety_reasons"] = [
        "; ".join(rule_descriptions[name] for name, active in zip(rule_names, flags)
                  if active)
        for flags in triggered_rows
    ]
    result["recommendation_reason"] = [
        (
            "Retain the full complete blood count (CBC) under the proposed "
            "safety override because "
            + safety_text + ". The model-only recommendation was "
            + model_recommendation + " (" + model_reason + ")."
            if safety_text else
            "Model-based recommendation for complete blood count (CBC) "
            "testing: " + model_recommendation
            + " because " + model_reason + ". No proposed safety rule was triggered."
        )
        for model_recommendation, model_reason, safety_text in zip(
            result["prediction_recommendation"],
            result["model_reason"],
            result["safety_reasons"],
        )
    ]
    return result


def select_threshold(df: pd.DataFrame, target: float = 0.90, min_omitted: int = 10) -> float:
    """Validation-set threshold: the lowest value of min(P(stable)) at which at least `target`
    of the omitted CBCs (before the safety rules) were stable in all three components."""
    score = df[PROBABILITY_COLUMNS].min(axis=1).to_numpy()
    stable = df[["stable_hgb", "stable_wbc", "stable_plt"]].eq(1).all(axis=1).to_numpy()
    order = np.argsort(-score, kind="stable")
    precision = np.cumsum(stable[order]) / np.arange(1, len(score) + 1)
    ok = np.flatnonzero(precision >= target)
    ok = ok[ok >= min_omitted - 1]
    if not len(ok):
        raise ValueError("No threshold reaches the target precision.")
    return float(score[order][ok.max()])
