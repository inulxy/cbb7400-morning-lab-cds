import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ngboost import NGBRegressor
from ngboost.distns import Normal
from scipy.special import ndtr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cbc_model.data.labels import stable_interval


data_dir = Path(sys.argv[1])
out_dir = Path.home() / "cbb7400-panel-validation-v1"
out_dir.mkdir(exist_ok=True)

keys = ["hadm_id", "snapshot_time"]
settings = {
    "hgb": (0.05, 100),
    "wbc": (0.02, 250),
    "plt": (0.02, 100),
}
features = json.loads((data_dir / "feature_columns.json").read_text())

if not isinstance(features, list) or not features or len(set(features)) != len(features):
    raise ValueError("Invalid feature list.")

for name in features:
    if name in [*keys, "subject_id", "split"] or name.startswith(
        ("next_", "stable_", "outcome_", "eligible_")
    ):
        raise ValueError(f"Unexpected model feature: {name}")

columns = [*features, *keys, "split"]
for lab in settings:
    columns.extend([f"{lab}_last", f"next_{lab}", f"stable_{lab}"])

df = pd.read_parquet(
    data_dir / "analysis_table.parquet",
    columns=list(dict.fromkeys(columns)),
    filters=[("split", "in", ["train", "val"])],
    engine="pyarrow",
)

metrics = []
for lab, (learning_rate, rounds) in settings.items():
    label = f"stable_{lab}"
    target = f"next_{lab}"
    train = df.loc[df["split"].eq("train") & df[label].notna()]
    val = df.loc[df["split"].eq("val") & df[label].notna()]
    print(f"\n=== {lab.upper()}: {len(train):,} train, {len(val):,} validation ===")

    output = val[keys].copy()
    if output.isna().any().any() or output.duplicated().any():
        raise ValueError(f"Missing or duplicate snapshot keys for {lab}.")

    y_train = train[label].to_numpy(dtype=int)
    y_val = val[label].to_numpy(dtype=int)
    next_train = train[target].to_numpy(dtype=float)
    next_val = val[target].to_numpy(dtype=float)
    lower, upper = stable_interval(val[f"{lab}_last"].to_numpy(dtype=float), lab)

    if not all(np.isfinite(a).all() for a in (next_train, next_val, lower, upper)):
        raise ValueError(f"Non-finite target or stability bound for {lab}.")
    if not np.array_equal(((next_val >= lower) & (next_val <= upper)).astype(int), y_val):
        raise ValueError(f"Stored stability labels do not match for {lab}.")

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(train[features])
    X_val = imputer.transform(val[features])

    print(f"Fitting NGBoost: learning_rate={learning_rate}, rounds={rounds}")
    model = NGBRegressor(
        Dist=Normal,
        learning_rate=learning_rate,
        n_estimators=rounds,
        minibatch_frac=0.10,
        random_state=42,
        verbose=True,
        verbose_eval=25,
    )
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always", RuntimeWarning)
        model.fit(X_train, next_train)

    n_warnings = sum(issubclass(w.category, RuntimeWarning) for w in fit_warnings)
    print(f"Fit runtime warnings: {n_warnings}")

    dist = model.pred_dist(X_val)
    mean = np.asarray(dist.loc, dtype=float).reshape(-1)
    sd = np.asarray(dist.scale, dtype=float).reshape(-1)
    variance = np.asarray(dist.var, dtype=float).reshape(-1)
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(sd).all()
        or not np.isfinite(variance).all()
        or np.any(sd <= 0)
    ):
        raise ValueError(f"Invalid predicted distribution for {lab}.")
    p_ngboost = ndtr((upper - mean) / sd) - ndtr((lower - mean) / sd)

    print("Fitting logistic regression...")
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(X_train, y_train)
    p_logistic = logistic.predict_proba(X_val)[:, 1]

    for name, p in (("ngboost", p_ngboost), ("logistic", p_logistic)):
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f"Invalid probabilities for {lab}, {name}.")
        output[f"p_{name}_{lab}"] = p
        metrics.append({
            "lab": lab,
            "model": name,
            "n_val": len(val),
            "stable_rate": y_val.mean(),
            "auroc": roc_auc_score(y_val, p),
            "ap": average_precision_score(y_val, p),
            "brier": brier_score_loss(y_val, p),
        })

    output[f"sd_ngboost_{lab}"] = sd
    path = out_dir / f"{lab}_val_predictions.parquet"
    output.to_parquet(path, index=False)
    print(f"Saved {len(output):,} rows to {path}")

result = pd.DataFrame(metrics)
result.to_csv(out_dir / "component_validation_metrics.csv", index=False)
print("\n=== Component validation metrics ===")
print(result.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
