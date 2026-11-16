"""Calibration of the component P(stable) on validation and test.

    python plot_calibration.py <data_dir> --out-dir ~/mimic_outputs/model_revision

Rows are grouped into 10 equal-size bins of predicted P(stable) per component and split;
each point is the mean predicted P against the observed stable proportion in that bin.
Writes calibration.png and calibration_bins.csv (aggregate counts only).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cbc_model.prediction.ngboost_model import KEYS, LABS

N_BINS = 10
COLORS = {"val": "#1f4e79", "test": "#c0504d"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path)
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
args = parser.parse_args()

rows = []
fig, axes = plt.subplots(1, len(LABS), figsize=(5 * len(LABS), 4.6))
for ax, lab in zip(axes, LABS):
    pred = pd.read_parquet(args.out_dir / f"{lab}_predictions.parquet", columns=[*KEYS, "split", f"p_ngboost_{lab}"])
    labels = pd.read_parquet(args.data_dir / "analysis_table.parquet", columns=[*KEYS, f"stable_{lab}"],
                             filters=[("split", "in", ["val", "test"])]).dropna()
    df = pred.merge(labels, on=KEYS, how="inner", validate="one_to_one")
    if len(df) != len(pred):
        raise ValueError(f"{lab}: {len(df):,} of {len(pred):,} predictions matched a label.")
    for split in ("val", "test"):
        part = df.loc[df["split"] == split]
        p, y = part[f"p_ngboost_{lab}"].to_numpy(), part[f"stable_{lab}"].to_numpy(dtype=float)
        bins = pd.qcut(p, N_BINS, labels=False, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"),
                                                                           observed=("y", "mean"))
        if g["n"].min() < 10:
            raise ValueError("A calibration bin has fewer than 10 rows.")
        rows += [{"lab": lab, "split": split, "bin": int(b), **r} for b, r in g.to_dict("index").items()]
        ax.plot(g["mean_p"], g["observed"], "o-", color=COLORS[split], ms=4, lw=1.5,
                label=f"{split}: mean P {p.mean():.3f}, observed {y.mean():.3f}")
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
    lo = min(r["mean_p"] for r in rows if r["lab"] == lab) - 0.05
    ax.set_xlim(max(0, lo), 1.0)
    ax.set_ylim(max(0, lo), 1.0)
    ax.set_xlabel("predicted P(stable), bin mean")
    ax.set_ylabel("observed stable proportion")
    ax.set_title(f"{lab.upper()}: {N_BINS} equal-size bins")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(args.out_dir / "calibration.png", dpi=150)
pd.DataFrame(rows).to_csv(args.out_dir / "calibration_bins.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
