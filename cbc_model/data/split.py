"""Train / validation / test splits. A patient never appears in two sets."""

import numpy as np
import pandas as pd

from .. import config


def patient_split(df: pd.DataFrame, seed: int = config.RANDOM_SEED) -> pd.Series:
    """Random split by subject_id into 'train', 'val' and 'test'."""
    subjects = np.sort(df["subject_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_train = int(len(subjects) * config.SPLIT_FRACTIONS[0])
    n_val = int(len(subjects) * config.SPLIT_FRACTIONS[1])
    assignment = {s: "train" for s in subjects[:n_train]}
    assignment.update({s: "val" for s in subjects[n_train:n_train + n_val]})
    assignment.update({s: "test" for s in subjects[n_train + n_val:]})
    return df["subject_id"].map(assignment)


def temporal_split(df: pd.DataFrame) -> pd.Series:
    """Split by MIMIC anchor_year_group: latest group is test, the one before is
    validation, all earlier groups are training. Each patient has a single
    anchor_year_group, so the sets are patient-disjoint."""
    groups = sorted(df["anchor_year_group"].dropna().unique())
    if len(groups) < 3:
        raise ValueError(f"Need at least 3 anchor_year_groups, found {groups}")
    mapping = {g: "train" for g in groups[:-2]}
    mapping[groups[-2]] = "val"
    mapping[groups[-1]] = "test"
    return df["anchor_year_group"].map(mapping)
