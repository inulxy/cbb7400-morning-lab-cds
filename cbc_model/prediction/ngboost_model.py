"""Shared pieces for the NGBoost component models: data loading, missing values,
the model itself and P(stable).

Data use (no leakage):
- train is split by patient into inner-train (80%) and inner-val (20%); all tuning
  and early stopping use only these two parts;
- val and test are used only to evaluate the final models.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from ngboost import NGBRegressor
from ngboost.distns import LogNormal, Normal
from ngboost.scores import CRPScore, LogScore
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.tree import DecisionTreeRegressor

from cbc_model.data.labels import stable_interval

LABS = ["hgb", "wbc", "plt"]
KEYS = ["hadm_id", "snapshot_time"]
DISTRIBUTIONS = {"normal": Normal, "lognormal": LogNormal}
# Training loss. ngboost computes the LogNormal CRPS on log(y), so CRPS values are only
# comparable between models with the same distribution.
SCORES = {"nll": LogScore, "crps": CRPScore}
INNER_VAL_FRACTION = 0.20
SEED = 7400
MINIBATCH_FRAC = 0.10
LOGNORMAL_FLOOR = 0.01   # LogNormal needs y > 0; a handful of next values are recorded as 0


def read_features(data_dir: Path) -> list[str]:
    features = json.loads((data_dir / "feature_columns.json").read_text())
    if not isinstance(features, list) or not features or len(set(features)) != len(features):
        raise ValueError("Invalid feature list.")
    for name in features:
        if name in [*KEYS, "subject_id", "split"] or name.startswith(
            ("next_", "stable_", "outcome_", "eligible_", "predictable_", "target_")
        ):
            raise ValueError(f"Unexpected model feature: {name}")
    return features


def load_lab(data_dir: Path, lab: str, features: list[str], splits: list[str]) -> pd.DataFrame:
    """Eligible rows (a valid stability label) for one component in the given splits."""
    columns = list(dict.fromkeys([*features, *KEYS, "subject_id", "split",
                                  f"{lab}_last", f"next_{lab}", f"stable_{lab}"]))
    df = pd.read_parquet(data_dir / "analysis_table.parquet", columns=columns,
                         filters=[("split", "in", splits)], engine="pyarrow")
    df = df.loc[df[f"stable_{lab}"].notna()].reset_index(drop=True)
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError(f"Missing or duplicate snapshot keys for {lab}.")
    lower, upper = stable_interval(df[f"{lab}_last"].to_numpy(dtype=float), lab)
    nxt = df[f"next_{lab}"].to_numpy(dtype=float)
    if not np.array_equal(((nxt >= lower) & (nxt <= upper)).astype(int), df[f"stable_{lab}"].to_numpy(dtype=int)):
        raise ValueError(f"Stored stability labels do not match for {lab}.")
    return df


def inner_split(train: pd.DataFrame) -> np.ndarray:
    """True for inner-val rows: 20% of train patients, chosen at random with a fixed seed."""
    patients = np.sort(train["subject_id"].unique())
    rng = np.random.default_rng(SEED)
    inner_val_patients = rng.choice(patients, size=int(len(patients) * INNER_VAL_FRACTION), replace=False)
    return train["subject_id"].isin(inner_val_patients).to_numpy()


def count_columns(features: list[str]) -> list[str]:
    """Count features whose missing value means 'no result yet', i.e. 0."""
    return [c for c in features if c.endswith(("_n_72h", "_n_admission")) or c.startswith("n_")]


class FeaturePrep:
    """Counts: missing -> 0. Everything else: median imputation plus a missing-value
    indicator for each feature that has missing values in the data it is fitted on."""

    def __init__(self, features: list[str]):
        self.features = features
        self.counts = count_columns(features)
        self.imputer = SimpleImputer(strategy="median", add_indicator=True)

    def _fill_counts(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].copy()
        X[self.counts] = X[self.counts].fillna(0)
        return X

    def fit(self, df: pd.DataFrame) -> "FeaturePrep":
        self.imputer.fit(self._fill_counts(df))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.imputer.transform(self._fill_counts(df)).astype(np.float32)

    @property
    def output_names(self) -> list[str]:
        return list(self.imputer.get_feature_names_out())


def target(df: pd.DataFrame, lab: str, dist: str) -> np.ndarray:
    y = df[f"next_{lab}"].to_numpy(dtype=float)
    return np.maximum(y, LOGNORMAL_FLOOR) if dist == "lognormal" else y


def make_model(dist: str, learning_rate: float, max_depth: int, n_estimators: int,
               score: str = "nll") -> NGBRegressor:
    return NGBRegressor(
        Dist=DISTRIBUTIONS[dist],
        Score=SCORES[score],
        Base=DecisionTreeRegressor(criterion="squared_error", max_depth=max_depth, random_state=SEED),
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        minibatch_frac=MINIBATCH_FRAC,
        random_state=SEED,
        verbose=False,
    )


def p_stable(pred, df: pd.DataFrame, lab: str) -> np.ndarray:
    """Probability mass of the predicted distribution inside the stable interval."""
    lower, upper = stable_interval(df[f"{lab}_last"].to_numpy(dtype=float), lab)
    p = pred.cdf(upper) - pred.cdf(lower)
    return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)


def mean_nll(pred, y: np.ndarray) -> float:
    return float(-np.mean(pred.logpdf(y)))


def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"auroc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "brier": brier_score_loss(y, p)}
