"""Stability labels and safety outcomes.

A component is *stable* when the next-morning value falls inside the stable
interval built from the last value known at the snapshot.
"""

import duckdb
import numpy as np
import pandas as pd

from .. import config


def stable_interval(last, comp: str, scheme: str = "consensus"):
    """Return (lower, upper) arrays of the stable interval around `last`."""
    last = np.asarray(last, dtype=float)
    if scheme == "consensus":
        t = config.CONSENSUS_THRESHOLDS[comp]
        lower, upper = last - t["drop"], last + t["rise"]
        # Clip to [low, high] only when the last value is inside it, so leaving the
        # range counts as a change. A value already outside is judged on change alone.
        inside = (last >= t["low"]) & (last <= t["high"])
        lower = np.where(inside, np.maximum(lower, t["low"]), lower)
        upper = np.where(inside, np.minimum(upper, t["high"]), upper)
    elif scheme == "symmetric":
        a = config.SYMMETRIC_THRESHOLDS[comp]
        lower, upper = last - a, last + a
    else:
        raise ValueError(f"Unknown stability scheme: {scheme}")
    return lower, upper


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add, for each component:
    - predictable_<comp>: known at the snapshot - last value resulted in the
      last 72 h and not extreme (Jiang et al. exclusion)
    - eligible_<comp>: predictable and the next value exists (rows we can score)
    - stable_<comp>: consensus-threshold label (primary)
    - stable_sym_<comp>: symmetric-threshold label (sensitivity analysis)
    plus outcome_critical (any critical next-morning value).
    """
    df = df.copy()
    for comp in config.COMPONENTS:
        last, nxt = df[f"{comp}_last"], df[f"next_{comp}"]
        lo, hi = config.ACCEPTABLE_PRIOR_RANGE[comp]
        df[f"predictable_{comp}"] = last.between(lo, hi) & (df[f"{comp}_n_72h"].fillna(0) > 0)
        df[f"eligible_{comp}"] = df[f"predictable_{comp}"] & nxt.notna()
        for scheme, name in (("consensus", "stable"), ("symmetric", "stable_sym")):
            lower, upper = stable_interval(last, comp, scheme)
            stable = (nxt >= lower) & (nxt <= upper)
            df[f"{name}_{comp}"] = stable.where(df[f"eligible_{comp}"]).astype(float)
    critical = pd.Series(False, index=df.index)
    for comp, cutoff in config.CRITICAL_LOW.items():
        critical |= df[f"next_{comp}"] < cutoff
    df["outcome_critical"] = critical.astype(int)
    df["eligible_panel"] = df[[f"eligible_{c}" for c in config.COMPONENTS]].all(axis=1)
    df["stable_panel"] = (
        df[[f"stable_{c}" for c in config.COMPONENTS]].eq(1).all(axis=1).where(df["eligible_panel"])
    ).astype(float)
    return df


def add_safety_outcomes(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> pd.DataFrame:
    """outcome_transfusion_24h: a blood product given or ordered within 24 h after
    the next-morning CBC result; outcome_icu_24h: an ICU transfer from the snapshot
    to 24 h after that result. Needs `transfusion_events` (features) and
    `unit_stays` (cohort)."""
    con.register("targets_df", df[["hadm_id", "snapshot_time", "target_storetime"]])
    window = config.SAFETY_WINDOW_HOURS
    hits = con.execute(
        f"""
        SELECT DISTINCT t.hadm_id, t.snapshot_time, 1 AS outcome_transfusion_24h
        FROM targets_df t JOIN transfusion_events e ON e.hadm_id = t.hadm_id
         AND e.event_time >= t.target_storetime
         AND e.event_time <  t.target_storetime + INTERVAL {window} HOUR
        """
    ).df()
    df = df.merge(hits, on=["hadm_id", "snapshot_time"], how="left")
    df["outcome_transfusion_24h"] = df["outcome_transfusion_24h"].fillna(0).astype(int)

    # outcome_icu_24h: moved to an ICU between the snapshot and 24 h after the
    # next-morning CBC result (unknown at 20:00, so a safety outcome, not a feature).
    icu = con.execute(
        f"""
        SELECT DISTINCT t.hadm_id, t.snapshot_time, 1 AS outcome_icu_24h
        FROM targets_df t JOIN unit_stays u ON u.hadm_id = t.hadm_id AND u.unit_type = 'icu'
         AND u.intime >= t.snapshot_time
         AND u.intime <  t.target_storetime + INTERVAL {window} HOUR
        """
    ).df()
    df = df.merge(icu, on=["hadm_id", "snapshot_time"], how="left")
    df["outcome_icu_24h"] = df["outcome_icu_24h"].fillna(0).astype(int)
    return df
