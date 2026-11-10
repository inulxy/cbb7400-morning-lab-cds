"""Features available at the 20:00 snapshot.

Leakage rule: a lab result is used only if its storetime (result time) is
before the snapshot; medications only if given before the snapshot.
Diagnosis codes from the current admission are not used because MIMIC
assigns them at discharge.
"""

import duckdb
import pandas as pd

from .. import config

ALL_LAB_ITEMIDS = {**config.CBC_ITEMIDS, **config.CONTEXT_LAB_ITEMIDS}
KEY = ["hadm_id", "snapshot_time"]


def register_cohort(con: duckdb.DuckDBPyConnection, cohort: pd.DataFrame) -> None:
    con.register("cohort_df", cohort[["subject_id", "hadm_id", "snapshot_time"]])
    con.execute("CREATE OR REPLACE TEMP TABLE cohort AS SELECT * FROM cohort_df")


def lab_history_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Last values, trends and counts for each lab item, one column per item and stat."""
    hist = config.HISTORY_HOURS
    id_list = ", ".join(str(i) for i in ALL_LAB_ITEMIDS.values())
    long = con.execute(
        f"""
        SELECT c.hadm_id, c.snapshot_time, l.itemid,
               arg_max(l.valuenum, l.charttime)                         AS last,
               list(l.valuenum ORDER BY l.charttime DESC)[2]            AS prev,
               date_diff('minute', max(l.charttime), c.snapshot_time) / 60.0 AS hours_since_last,
               count(*)                                                 AS n_admission,
               count(*) FILTER (WHERE l.charttime >= c.snapshot_time - INTERVAL {hist} HOUR) AS n_72h,
               min(l.valuenum) FILTER (WHERE l.charttime >= c.snapshot_time - INTERVAL {hist} HOUR) AS min_72h,
               max(l.valuenum) FILTER (WHERE l.charttime >= c.snapshot_time - INTERVAL {hist} HOUR) AS max_72h,
               avg(l.valuenum) FILTER (WHERE l.charttime >= c.snapshot_time - INTERVAL {hist} HOUR) AS mean_72h,
               regr_slope(l.valuenum, epoch(l.charttime) / 86400.0)
                   FILTER (WHERE l.charttime >= c.snapshot_time - INTERVAL {hist} HOUR) AS slope_per_day_72h
        FROM cohort c
        JOIN labs l ON l.hadm_id = c.hadm_id AND l.itemid IN ({id_list})
                   AND l.storetime < c.snapshot_time
        GROUP BY c.hadm_id, c.snapshot_time, l.itemid
        """
    ).df()
    long["item"] = long["itemid"].map({v: k for k, v in ALL_LAB_ITEMIDS.items()})
    wide = long.drop(columns="itemid").pivot_table(index=KEY, columns="item", aggfunc="first")
    wide.columns = [f"{item}_{stat}" for stat, item in wide.columns]
    wide = wide.reset_index()

    # Context labs only need their latest value; keep the full set for CBC items.
    keep = [c for c in wide.columns if c in KEY
            or c.split("_")[0] in config.CBC_ITEMIDS
            or c.endswith("_last")]
    wide = wide[keep]
    for comp in config.COMPONENTS:
        wide[f"{comp}_delta"] = wide[f"{comp}_last"] - wide[f"{comp}_prev"]
        bounds = config.CONSENSUS_THRESHOLDS[comp]
        wide[f"{comp}_above_low"] = wide[f"{comp}_last"] - bounds["low"]
        wide[f"{comp}_below_high"] = bounds["high"] - wide[f"{comp}_last"]
    return wide


def build_transfusion_events(con: duckdb.DuckDBPyConnection) -> None:
    """Times of new red-cell or platelet product orders (poe)."""
    subtypes = ", ".join(f"'{s}'" for s in config.TRANSFUSION_POE_SUBTYPES)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE transfusion_events AS
        SELECT hadm_id, ordertime AS event_time FROM poe
        WHERE hadm_id IS NOT NULL AND order_type = 'Blood Bank'
          AND order_subtype IN ({subtypes}) AND transaction_type = 'New'
        """
    )


def medication_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """0/1 flags for drug classes given in the 48 h before the snapshot, plus
    recent transfusion, active IV heparin and chemotherapy in the last 14 days
    (also used by the never-skip rules)."""
    look = config.MED_LOOKBACK_HOURS
    class_sql = ",\n".join(
        f"max(CASE WHEN regexp_matches(lower(e.medication), '{pattern}') THEN 1 ELSE 0 END) AS med_{name}"
        for name, pattern in config.MED_CLASSES.items()
    )
    meds = con.execute(
        f"""
        SELECT c.hadm_id, c.snapshot_time, {class_sql}
        FROM cohort c
        JOIN emar e ON e.hadm_id = c.hadm_id
                   AND e.charttime <  c.snapshot_time
                   AND e.charttime >= c.snapshot_time - INTERVAL {look} HOUR
                   -- charted in the system before the snapshot (late charting is not yet visible at 20:00)
                   AND e.storetime <  c.snapshot_time
                   AND regexp_matches(lower(e.event_txt), '{config.EMAR_GIVEN_PATTERN}')
        GROUP BY c.hadm_id, c.snapshot_time
        """
    ).df()

    build_transfusion_events(con)
    transfused = con.execute(
        f"""
        SELECT DISTINCT c.hadm_id, c.snapshot_time, 1 AS transfusion_48h
        FROM cohort c JOIN transfusion_events t ON t.hadm_id = c.hadm_id
         AND t.event_time <  c.snapshot_time
         AND t.event_time >= c.snapshot_time - INTERVAL {look} HOUR
        """
    ).df()

    routes = ", ".join(f"'{r}'" for r in config.HEPARIN_IV_ROUTES)
    heparin_iv = con.execute(
        f"""
        SELECT DISTINCT c.hadm_id, c.snapshot_time, 1 AS heparin_iv_active
        FROM cohort c JOIN prescriptions p ON p.hadm_id = c.hadm_id
         AND p.starttime <= c.snapshot_time
         AND (p.stoptime IS NULL OR p.stoptime > c.snapshot_time)
        WHERE regexp_matches(lower(p.drug), ?)
          AND NOT regexp_matches(lower(p.drug), ?)
          AND upper(p.route) IN ({routes})
        """,
        [config.HEPARIN_IV_DRUG_PATTERN, config.HEPARIN_IV_EXCLUDE_PATTERN],
    ).df()

    # Chemotherapy: longer look-back, since counts reach their lowest 7-14 days after a dose.
    chemo = con.execute(
        f"""
        SELECT c.hadm_id, c.snapshot_time, 1 AS med_chemo_14d,
               date_diff('hour', max(e.charttime), c.snapshot_time) / 24.0 AS days_since_chemo
        FROM cohort c
        JOIN emar e ON e.hadm_id = c.hadm_id
                   AND e.charttime <  c.snapshot_time
                   AND e.charttime >= c.snapshot_time - INTERVAL {config.CHEMO_LOOKBACK_DAYS} DAY
                   AND e.storetime <  c.snapshot_time
                   AND regexp_matches(lower(e.event_txt), '{config.EMAR_GIVEN_PATTERN}')
                   AND regexp_matches(lower(e.medication), ?)
        GROUP BY c.hadm_id, c.snapshot_time
        """,
        [config.CHEMO_PATTERN],
    ).df()

    out = con.execute("SELECT hadm_id, snapshot_time FROM cohort").df()
    for part in (meds, transfused, heparin_iv, chemo):
        out = out.merge(part, on=KEY, how="left")
    flag_cols = [c for c in out.columns if c not in KEY and c != "days_since_chemo"]
    out[flag_cols] = out[flag_cols].fillna(0).astype(int)
    return out   # days_since_chemo stays missing when no chemotherapy was given


def context_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Demographics, admission details, current service, recent ICU stay, and the
    rule-only flag for a recent PACU stay (surgery)."""
    look = config.MED_LOOKBACK_HOURS
    cbc_ids = ", ".join(str(i) for i in config.CBC_ITEMIDS.values())
    df = con.execute(
        f"""
        SELECT c.hadm_id, c.snapshot_time, p.anchor_year_group,
               p.anchor_age + (year(c.snapshot_time) - p.anchor_year) AS age,
               CASE WHEN p.gender = 'F' THEN 1 ELSE 0 END AS female,
               date_diff('hour', a.admittime, c.snapshot_time) / 24.0 AS hospital_day,
               a.admission_type,
               CASE WHEN a.edregtime IS NOT NULL THEN 1 ELSE 0 END AS via_ed,
               s.curr_service AS service,
               CASE WHEN EXISTS (
                   SELECT 1 FROM unit_stays u
                   WHERE u.hadm_id = c.hadm_id AND u.unit_type = 'icu'
                     AND u.outtime <= c.snapshot_time
                     AND u.outtime >  c.snapshot_time - INTERVAL {look} HOUR)
                    THEN 1 ELSE 0 END AS left_icu_48h,
               CASE WHEN EXISTS (
                   SELECT 1 FROM unit_stays u
                   WHERE u.hadm_id = c.hadm_id
                     AND c.snapshot_time >= u.intime AND c.snapshot_time < u.outtime
                     AND regexp_matches(u.careunit, '{config.HEME_ONC_UNIT_PATTERN}'))
                    THEN 1 ELSE 0 END AS heme_onc_unit,
               CASE WHEN EXISTS (
                   SELECT 1 FROM unit_stays u
                   WHERE u.hadm_id = c.hadm_id
                     AND u.intime  <  c.snapshot_time
                     AND u.outtime >  c.snapshot_time - INTERVAL {config.HARD_RULE_LOOKBACK_HOURS} HOUR
                     AND regexp_matches(u.careunit, '{config.RECENT_SURGERY_UNIT_PATTERN}'))
                    THEN 1 ELSE 0 END AS rule_recent_surgery,
               (SELECT count(DISTINCT l.specimen_id) FROM labs l
                WHERE l.hadm_id = c.hadm_id AND l.storetime < c.snapshot_time
                  AND l.charttime >= c.snapshot_time - INTERVAL 24 HOUR) AS n_specimens_24h,
               (SELECT count(DISTINCT l.specimen_id) FROM labs l
                WHERE l.hadm_id = c.hadm_id AND l.itemid IN ({cbc_ids})
                  AND l.storetime < c.snapshot_time
                  AND l.charttime >= c.snapshot_time - INTERVAL 72 HOUR) AS n_cbc_72h
        FROM cohort c
        JOIN patients p ON p.subject_id = c.subject_id
        JOIN admissions a ON a.hadm_id = c.hadm_id
        ASOF LEFT JOIN services s
               ON s.hadm_id = c.hadm_id AND c.snapshot_time >= s.transfertime
        """
    ).df()
    df["service"] = df["service"].fillna("UNKNOWN")
    df["admission_type"] = df["admission_type"].fillna("UNKNOWN")
    return df


def build_features(con: duckdb.DuckDBPyConnection, cohort: pd.DataFrame) -> pd.DataFrame:
    """Return the cohort with all feature columns added (one-hot encoded categoricals,
    original `service` kept for subgroup analysis)."""
    register_cohort(con, cohort)
    df = cohort.copy()
    for part in (lab_history_features(con), medication_features(con), context_features(con)):
        df = df.merge(part, on=KEY, how="left")
    categories = df[["service", "admission_type"]].apply(pool_rare)
    dummies = pd.get_dummies(categories, prefix=["svc", "adm"], dtype=int)
    return pd.concat([df, dummies], axis=1)


def pool_rare(values: pd.Series, min_rows: int = config.MIN_CATEGORY_ROWS) -> pd.Series:
    """Replace categories seen in fewer than `min_rows` snapshots with OTHER."""
    counts = values.map(values.value_counts())
    return values.where(counts >= min_rows, "OTHER")


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model inputs: everything except identifiers, targets, labels, outcomes,
    eligibility flags and rule-only flags (`rule_*` feed the decision layer only)."""
    excluded_prefixes = ("next_", "target_", "stable_", "label_", "outcome_", "eligible_", "predictable_", "rule_")
    excluded = set(KEY) | {"subject_id", "specimen_id", "service", "admission_type", "anchor_year_group", "split"}
    return [
        c for c in df.columns
        if c not in excluded and not c.startswith(excluded_prefixes)
        and pd.api.types.is_numeric_dtype(df[c])
    ]
