"""Open MIMIC-IV hosp tables with DuckDB without loading them into memory."""

from pathlib import Path

import duckdb

from .. import config

HOSP_TABLES = [
    "patients", "admissions", "transfers", "services",
    "labevents", "d_labitems", "emar", "prescriptions", "poe",
]

# Columns read with an explicit type so DuckDB's type sniffing on a sample
# cannot guess wrong on the large files.
TIMESTAMP_COLUMNS = {
    "admissions": ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    "transfers": ["intime", "outtime"],
    "services": ["transfertime"],
    "labevents": ["charttime", "storetime"],
    "emar": ["charttime", "scheduletime", "storetime"],
    "prescriptions": ["starttime", "stoptime"],
    "poe": ["ordertime"],
}


def _find_table_file(hosp_dir: Path, table: str) -> Path | None:
    for suffix in (".parquet", ".csv.gz", ".csv"):
        path = hosp_dir / f"{table}{suffix}"
        if path.exists():
            return path
    return None


def find_hosp_dir(mimic_dir: str) -> Path:
    """Accept the MIMIC-IV folder that contains `hosp/` (e.g. ~/mimic_data/mimic-iv-3.1 or
    physionet.org/files/mimiciv/3.1) or the `hosp/` folder itself, and check that every
    table the pipeline reads is there."""
    root = Path(mimic_dir).expanduser()
    hosp_dir = root / "hosp" if (root / "hosp").is_dir() else root
    missing = [t for t in HOSP_TABLES if _find_table_file(hosp_dir, t) is None]
    if missing:
        raise FileNotFoundError(
            f"Missing MIMIC-IV hosp tables in {hosp_dir}: {', '.join(missing)}.\n"
            "Pass --mimic-dir as the folder that contains hosp/, and download the missing files "
            "(<table>.csv.gz) from https://physionet.org/content/mimiciv/3.1/ (see README, Setup step 4)."
        )
    return hosp_dir


def connect(mimic_dir: str, memory_limit: str = "8GB") -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection with one view per MIMIC-IV hosp table.

    `mimic_dir` is the folder that contains `hosp/` (or `hosp/` itself). Keep it
    outside any cloud-synced folder (Desktop/Documents sync to iCloud on many Macs).
    `memory_limit` caps DuckDB's memory use (e.g. "4GB" on a laptop with 8 GB RAM).
    """
    hosp_dir = find_hosp_dir(mimic_dir)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'")
    for table in HOSP_TABLES:
        path = _find_table_file(hosp_dir, table)
        if path.suffix == ".parquet":
            source = f"read_parquet('{path}')"
        else:
            # fetchall(): DuckDB 2.0 blocks the connection while a result is unfetched
            header = con.execute(f"DESCRIBE SELECT * FROM read_csv('{path}', header=true)").fetchall()
            present = {row[0] for row in header}
            types = {col: "TIMESTAMP" for col in TIMESTAMP_COLUMNS.get(table, []) if col in present}
            if table == "labevents":
                types["valuenum"] = "DOUBLE"
            type_sql = ", ".join(f"'{k}': '{v}'" for k, v in types.items())
            type_arg = f", types={{{type_sql}}}" if types else ""
            source = (
                f"read_csv('{path}', header=true, auto_detect=true, "
                f"sample_size=200000{type_arg})"
            )
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM {source}")
    return con


def lookup_itemids(con: duckdb.DuckDBPyConnection, pattern: str):
    """List d_labitems rows whose label matches `pattern`, to verify item IDs."""
    return con.execute(
        "SELECT itemid, label, fluid, category FROM d_labitems "
        "WHERE regexp_matches(label, ?) ORDER BY itemid",
        [f"(?i){pattern}"],
    ).df()


def build_lab_table(con: duckdb.DuckDBPyConnection, cache_dir: str | None = None) -> None:
    """Create `labs`: only the lab items this study uses, with numeric values.

    labevents has well over 100 million rows, so we filter it once. If
    `cache_dir` is given, the filtered rows are saved as Parquet and reused.
    """
    itemids = list(config.CBC_ITEMIDS.values()) + list(config.CONTEXT_LAB_ITEMIDS.values())
    id_list = ", ".join(str(i) for i in itemids)
    query = f"""
        SELECT subject_id, hadm_id, specimen_id, itemid, charttime, storetime,
               valuenum, upper(priority) AS priority
        FROM labevents
        WHERE itemid IN ({id_list})
          AND hadm_id IS NOT NULL
          AND valuenum IS NOT NULL
          AND storetime IS NOT NULL
    """
    if cache_dir is None:
        con.execute(f"CREATE OR REPLACE TEMP TABLE labs AS {query}")
        return
    cache = Path(cache_dir).expanduser() / "labs_cbc_study.parquet"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY ({query}) TO '{cache}' (FORMAT PARQUET)")
    con.execute(f"CREATE OR REPLACE TEMP TABLE labs AS SELECT * FROM read_parquet('{cache}')")
