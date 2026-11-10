"""Build the prediction cohort: one row per ward evening snapshot with a
routine CBC drawn the next morning.

Requires the `labs` table from `data.access.build_lab_table`.
"""

import duckdb
import pandas as pd

from .. import config


def build_unit_stays(con: duckdb.DuckDBPyConnection) -> None:
    """Label each transfers row as icu, ed, excluded or ward."""
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE unit_stays AS
        SELECT subject_id, hadm_id, careunit, intime, outtime,
               CASE WHEN regexp_matches(careunit, ?) THEN 'icu'
                    WHEN regexp_matches(careunit, ?) THEN 'ed'
                    WHEN regexp_matches(careunit, ?) THEN 'excluded'
                    ELSE 'ward' END AS unit_type
        FROM transfers
        WHERE hadm_id IS NOT NULL AND careunit IS NOT NULL
          AND intime IS NOT NULL AND outtime IS NOT NULL
          AND eventtype <> 'discharge'
        """,
        [config.ICU_PATTERN, config.ED_PATTERN, config.EXCLUDED_UNIT_PATTERN],
    )


def build_snapshots(con: duckdb.DuckDBPyConnection) -> None:
    """One snapshot per adult ward patient per evening at SNAPSHOT_HOUR."""
    h = config.SNAPSHOT_HOUR
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE snapshots AS
        WITH days AS (
            SELECT subject_id, hadm_id, intime, outtime,
                   unnest(generate_series(date_trunc('day', intime),
                                          date_trunc('day', outtime),
                                          INTERVAL 1 DAY)) AS day
            FROM unit_stays WHERE unit_type = 'ward'
        )
        SELECT DISTINCT d.subject_id, d.hadm_id, d.day + INTERVAL {h} HOUR AS snapshot_time
        FROM days d
        JOIN patients p USING (subject_id)
        WHERE d.day + INTERVAL {h} HOUR >= d.intime
          AND d.day + INTERVAL {h} HOUR < d.outtime
          AND p.anchor_age >= {config.MIN_AGE}
        """
    )


def build_cbc_targets(con: duckdb.DuckDBPyConnection) -> None:
    """Attach the first routine next-morning CBC, wherever the patient is when it is
    drawn. The decision is made at 20:00 on the ward, so patients who move (e.g. to an
    ICU) overnight stay in the cohort; `target_on_ward` records where it was drawn.

    The CBC is identified by its hemoglobin row; WBC and platelets are taken
    from the same specimen.
    """
    hgb, wbc, plt = (config.CBC_ITEMIDS[k] for k in ("hgb", "wbc", "plt"))
    start, end = config.TARGET_START_OFFSET_H, config.TARGET_END_OFFSET_H
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cbc_targets AS
        WITH candidates AS (
            SELECT s.subject_id, s.hadm_id, s.snapshot_time,
                   l.specimen_id, l.charttime, l.storetime,
                   row_number() OVER (PARTITION BY s.hadm_id, s.snapshot_time
                                      ORDER BY l.charttime, l.specimen_id) AS rn
            FROM snapshots s
            JOIN labs l
              ON l.hadm_id = s.hadm_id
             AND l.itemid = {hgb}
             AND l.priority = 'ROUTINE'
             AND l.charttime >= s.snapshot_time + INTERVAL {start} HOUR
             AND l.charttime <  s.snapshot_time + INTERVAL {end} HOUR
        ),
        first_cbc AS (
            SELECT c.* EXCLUDE (rn),
                   EXISTS (SELECT 1 FROM unit_stays u
                           WHERE u.hadm_id = c.hadm_id AND u.unit_type = 'ward'
                             AND c.charttime >= u.intime AND c.charttime < u.outtime) AS target_on_ward
            FROM candidates c
            WHERE c.rn = 1
        )
        SELECT f.subject_id, f.hadm_id, f.snapshot_time, f.specimen_id,
               f.charttime AS target_charttime, f.storetime AS target_storetime, f.target_on_ward,
               max(CASE WHEN l.itemid = {hgb} THEN l.valuenum END) AS next_hgb,
               max(CASE WHEN l.itemid = {wbc} THEN l.valuenum END) AS next_wbc,
               max(CASE WHEN l.itemid = {plt} THEN l.valuenum END) AS next_plt
        FROM first_cbc f
        JOIN labs l ON l.specimen_id = f.specimen_id
        GROUP BY ALL
        """
    )


def build_cohort(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Run all cohort steps and return the snapshot-level cohort.

    Also returns the row counts after each step (for the flow diagram) in
    `df.attrs["flow"]`.
    """
    build_unit_stays(con)
    build_snapshots(con)
    build_cbc_targets(con)
    df = con.execute("SELECT * FROM cbc_targets ORDER BY subject_id, snapshot_time").df()
    df.attrs["flow"] = {
        "ward_snapshots": con.execute("SELECT count(*) FROM snapshots").fetchall()[0][0],
        "with_next_morning_routine_cbc": len(df),
        "next_morning_cbc_off_ward": int((~df["target_on_ward"].astype(bool)).sum()),
    }
    return df
