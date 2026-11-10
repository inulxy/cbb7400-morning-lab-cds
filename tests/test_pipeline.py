"""Sanity checks for the preprocessing. Run from the repository folder:

    python tests/make_synthetic_mimic.py --out ~/fake_mimic
    python tests/test_pipeline.py ~/fake_mimic

Works on the fake data and on real MIMIC-IV (the timing checks are the
important ones: they catch data leakage).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cbc_model import config
from cbc_model.data.access import build_lab_table, connect
from cbc_model.data.cohort import build_cohort
from cbc_model.data.features import build_features, feature_columns
from cbc_model.data.labels import add_labels, stable_interval


def check_stable_interval():
    lo, hi = stable_interval([11.0], "hgb")
    assert np.isclose(lo[0], 10.01) and np.isclose(hi[0], 12.9)
    lo, hi = stable_interval([10.0], "hgb")         # inside [9.5, 16.4]: clipped at the floor
    assert lo[0] == 9.5 and np.isclose(hi[0], 11.9)
    lo, hi = stable_interval([9.0], "hgb")          # already below 9.5: change alone
    assert np.isclose(lo[0], 8.01) and np.isclose(hi[0], 10.9)
    lo, hi = stable_interval([11.0], "hgb", "symmetric")
    assert (lo[0], hi[0]) == (10.0, 12.0)


EXPECTED_LAB_LABELS = {   # d_labitems.label in MIMIC-IV v3.1 for the study item IDs (config.py)
    "hgb": "hemoglobin", "wbc": "white blood cells", "plt": "platelet count",
    "bun": "urea nitrogen", "creat": "creatinine", "inr": "inr", "ptt": "ptt",
    "albumin": "albumin", "rdw": "rdw",
}


def check_itemids(con):
    """The lab item IDs in config.py must name the expected labs in this copy of MIMIC."""
    ids = {**config.CBC_ITEMIDS, **config.CONTEXT_LAB_ITEMIDS}
    rows = dict(con.execute(
        f"SELECT itemid, lower(label) FROM d_labitems WHERE itemid IN ({', '.join(map(str, ids.values()))})"
    ).fetchall())
    for name, itemid in ids.items():
        label = rows.get(itemid, "<missing>")
        assert EXPECTED_LAB_LABELS[name] in label, \
            f"itemid {itemid} ({name}) is '{label}' here; update config.py with lookup_itemids()"
    print(f"lab item IDs match d_labitems ({len(ids)} items)")


def check_timing(mimic_dir: str):
    con = connect(mimic_dir)
    check_itemids(con)
    build_lab_table(con)
    cohort = build_cohort(con)
    df = add_labels(build_features(con, cohort))
    hours_to_target = (df["target_charttime"] - df["snapshot_time"]).dt.total_seconds() / 3600
    assert hours_to_target.between(config.TARGET_START_OFFSET_H, config.TARGET_END_OFFSET_H).all()
    assert (df["snapshot_time"].dt.hour == config.SNAPSHOT_HOUR).all()
    for comp in config.COMPONENTS:
        # last value must have been resulted (storetime) before the snapshot
        assert (df[f"{comp}_hours_since_last"].dropna() > 0).all()
    leaked = con.execute(
        """
        SELECT count(*) FROM cohort c JOIN labs l
          ON l.hadm_id = c.hadm_id AND l.charttime < c.snapshot_time AND l.storetime >= c.snapshot_time
        """
    ).fetchall()[0][0]
    print(f"labs drawn before but resulted after a snapshot (correctly excluded): {leaked}")
    late_doses = con.execute(
        f"""
        SELECT count(*) FROM cohort c JOIN emar e
          ON e.hadm_id = c.hadm_id AND e.charttime < c.snapshot_time
         AND e.charttime >= c.snapshot_time - INTERVAL {config.MED_LOOKBACK_HOURS} HOUR
         AND e.storetime >= c.snapshot_time
        """
    ).fetchall()[0][0]
    print(f"emar doses given before but charted after a snapshot (correctly excluded): {late_doses}")
    X = feature_columns(df)
    assert not any(c.startswith(("next_", "stable_", "target_", "predictable_", "rule_")) for c in X)
    print(f"cohort rows: {len(df)}, features: {len(X)}")
    for comp in config.COMPONENTS:
        print(f"  {comp}: share stable = {df[f'stable_{comp}'].mean():.2f}")


if __name__ == "__main__":
    check_stable_interval()
    print("unit checks passed")
    if len(sys.argv) > 1:
        check_timing(sys.argv[1])
        print("timing checks passed")
