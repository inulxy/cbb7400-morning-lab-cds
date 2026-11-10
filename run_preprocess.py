"""Preprocess MIMIC-IV into the next-morning CBC analysis table.

    python run_preprocess.py --mimic-dir ~/mimic_data/mimic-iv-3.1 --out-dir ~/mimic_outputs/cbc

Steps (cbc_model/data/):
    1. build_lab_table   filter labevents to the 9 study labs (cached as Parquet)
    2. build_cohort      8 pm ward snapshots + first routine CBC drawn 04:00-10:00 next morning
    3. build_features    features known at 8 pm
    4. add_labels        stable / not stable per component, eligibility, safety outcomes
    5. split             train / validation / test by patient (or by anchor_year_group)

Outputs in --out-dir: analysis_table.parquet (one row per snapshot), feature_columns.json
(model-input columns) and flow.json (cohort counts). The table holds row-level
MIMIC-derived data: keep --out-dir outside iCloud/Dropbox-synced folders and never share it.
"""

import argparse
import json
import time
from pathlib import Path

from cbc_model import config
from cbc_model.data.access import build_lab_table, connect
from cbc_model.data.cohort import build_cohort
from cbc_model.data.features import build_features, feature_columns
from cbc_model.data.labels import add_labels, add_safety_outcomes
from cbc_model.data.split import patient_split, temporal_split


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def preprocess(mimic_dir: str, out: Path, split: str = "patient", memory_limit: str = "8GB"):
    """Run steps 1-5 and return the analysis table, the feature columns and the cohort counts."""
    con = connect(mimic_dir, memory_limit=memory_limit)
    log("1. lab table (first run filters labevents, later runs read the cache)")
    build_lab_table(con, cache_dir=out / "cache")
    log("2. cohort")
    cohort = build_cohort(con)
    flow = dict(cohort.attrs["flow"])
    log("3. features")
    df = build_features(con, cohort)
    log("4. labels and safety outcomes")
    df = add_safety_outcomes(con, add_labels(df)).reset_index(drop=True)
    log("5. split")
    df["split"] = patient_split(df) if split == "patient" else temporal_split(df)
    X_cols = feature_columns(df)

    complete = df[[f"next_{c}" for c in config.COMPONENTS]].notna().all(axis=1)
    for c in config.COMPONENTS:
        flow[f"eligible_{c}"] = int(df[f"eligible_{c}"].sum())
    flow["complete_next_cbc"] = int(complete.sum())
    flow["patients_complete_next_cbc"] = int(df.loc[complete, "subject_id"].nunique())
    flow["n_features"] = len(X_cols)
    flow["split_counts"] = df["split"].value_counts().to_dict()
    return df, X_cols, flow


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-dir", required=True, help="folder that contains hosp/ (or hosp/ itself)")
    ap.add_argument("--out-dir", default="~/mimic_outputs/cbc", help="keep it outside cloud-synced folders")
    ap.add_argument("--split", choices=["patient", "temporal"], default="patient")
    ap.add_argument("--memory-limit", default="8GB", help="DuckDB memory cap, e.g. 4GB on a laptop with 8 GB RAM")
    args = ap.parse_args()
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    df, X_cols, flow = preprocess(args.mimic_dir, out, args.split, args.memory_limit)
    df.to_parquet(out / "analysis_table.parquet", index=False)
    (out / "feature_columns.json").write_text(json.dumps(X_cols, indent=2))
    (out / "flow.json").write_text(json.dumps(flow, indent=2, default=str))
    log(f"done: {len(df):,} snapshots x {df.shape[1]} columns ({len(X_cols)} features) -> {out}")


if __name__ == "__main__":
    main()
