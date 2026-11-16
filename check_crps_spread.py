"""Check the CRPS models for near-zero predicted spread (sensitivity analysis).

    python check_crps_spread.py <data_dir> --out-dir ~/mimic_outputs/model_revision [--crps-dir crps]

Compares the final NLL models (<out-dir>/<lab>_predictions.parquet) with the final CRPS
models (<out-dir>/<crps-dir>/<lab>_predictions.parquet, from
run_component_validation.py --params best_params_crps.json --out-dir <out-dir>/crps).

Relative spread = predicted SD / predicted mean. A CRPS row counts as "narrow" when its
relative spread is below half of the NLL models' 1st percentile. For those rows (validation
and test together) the script prints the mean P(stable), the observed stable proportion and
the Brier score. Aggregate numbers only; groups with fewer than 10 rows are not shown.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cbc_model.prediction.ngboost_model import KEYS, LABS

MIN_CELL = 10

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path)
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
parser.add_argument("--crps-dir", default="crps", help="subdirectory of --out-dir with the CRPS predictions")
args = parser.parse_args()


def rel_spread(df: pd.DataFrame, lab: str) -> np.ndarray:
    return (df[f"pred_sd_{lab}"] / df[f"pred_mean_{lab}"]).to_numpy(dtype=float)


rows = []
for lab in LABS:
    labels = pd.read_parquet(args.data_dir / "analysis_table.parquet", columns=[*KEYS, f"stable_{lab}"],
                             filters=[("split", "in", ["val", "test"])]).dropna()
    nll = pd.read_parquet(args.out_dir / f"{lab}_predictions.parquet")
    crps = pd.read_parquet(args.out_dir / args.crps_dir / f"{lab}_predictions.parquet")
    crps = crps.merge(labels, on=KEYS, how="inner", validate="one_to_one")
    if len(crps) != len(labels):
        raise ValueError(f"{lab}: {len(crps):,} CRPS predictions matched {len(labels):,} labels.")

    cutoff = 0.5 * np.quantile(rel_spread(nll, lab), 0.01)
    row = {"lab": lab, "cutoff": cutoff, "nll_rows_below": int((rel_spread(nll, lab) < cutoff).sum())}
    narrow = crps.loc[rel_spread(crps, lab) < cutoff]
    row["crps_rows_below"] = len(narrow)
    if len(narrow) >= MIN_CELL:
        p, y = narrow[f"p_ngboost_{lab}"].to_numpy(), narrow[f"stable_{lab}"].to_numpy(dtype=float)
        row.update(mean_p=p.mean(), stable_rate=y.mean(), brier=np.mean((p - y) ** 2))
    rows.append(row)

table = pd.DataFrame(rows)
if ((table["nll_rows_below"] > 0) & (table["nll_rows_below"] < MIN_CELL)).any():
    table["nll_rows_below"] = table["nll_rows_below"].astype(str).where(
        (table["nll_rows_below"] == 0) | (table["nll_rows_below"] >= MIN_CELL), f"<{MIN_CELL}")
table["crps_rows_below"] = table["crps_rows_below"].astype(str).where(
    (table["crps_rows_below"] == 0) | (table["crps_rows_below"] >= MIN_CELL), f"<{MIN_CELL}")
print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
