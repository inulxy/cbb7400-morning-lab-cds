"""Distribution of the next-morning WBC and PLT values (train split, eligible rows),
with maximum-likelihood Normal and LogNormal fits.

    python plot_target_distributions.py <data_dir> --out-dir ~/mimic_outputs/model_revision

This shows the marginal distribution only; the NGBoost models predict a distribution
for each patient, and tune_ngboost.py picks Normal or LogNormal by held-out NLL.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from cbc_model.prediction.ngboost_model import LOGNORMAL_FLOOR

UNITS = {"wbc": "WBC next morning (K/uL)", "plt": "PLT next morning (K/uL)"}
# Values are recorded in steps (WBC 0.1, PLT 1). Each histogram bin holds the same number of
# steps and its edges fall halfway between two recorded values; equal-width bins that ignore
# the steps hold one or two recorded values each and give a comb-like pattern.
STEP = {"wbc": 0.1, "plt": 1.0}
STEPS_PER_BIN = {"wbc": 2, "plt": 5}


def aligned_edges(lo: float, hi: float, lab: str) -> np.ndarray:
    """Bin edges on the original scale, halfway between recorded values, covering [lo, hi]."""
    step, width = STEP[lab], STEP[lab] * STEPS_PER_BIN[lab]
    start = (np.floor(lo / width) * width) - step / 2
    return np.arange(start, hi + width, width)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path)
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
args = parser.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(args.data_dir / "analysis_table.parquet",
                     columns=["next_wbc", "next_plt", "stable_wbc", "stable_plt"],
                     filters=[("split", "==", "train")])

rows = []
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for i, lab in enumerate(UNITS):
    y = df.loc[df[f"stable_{lab}"].notna(), f"next_{lab}"].to_numpy(dtype=float)
    y = np.maximum(y, LOGNORMAL_FLOOR)
    mu, sd = y.mean(), y.std()
    log_mu, log_sd = np.log(y).mean(), np.log(y).std()
    nll_normal = -stats.norm.logpdf(y, mu, sd).mean()
    nll_lognormal = -stats.lognorm.logpdf(y, s=log_sd, scale=np.exp(log_mu)).mean()
    rows.append({"lab": lab, "n": len(y), "mean": mu, "median": np.median(y), "sd": sd,
                 "skewness": stats.skew(y), "skewness_log": stats.skew(np.log(y)),
                 "nll_normal": nll_normal, "nll_lognormal": nll_lognormal})

    # Left: original scale, cut at the 99.5th percentile for display.
    ax = axes[i, 0]
    hi = np.quantile(y, 0.995)
    ax.hist(y[y <= hi], bins=aligned_edges(0.0, hi, lab), density=True, color="#9db4c8", edgecolor="none", label="observed")
    x = np.linspace(max(1e-3, y.min()), hi, 600)
    ax.plot(x, stats.norm.pdf(x, mu, sd), color="#c0504d", lw=2, label=f"Normal fit (NLL {nll_normal:.3f})")
    ax.plot(x, stats.lognorm.pdf(x, s=log_sd, scale=np.exp(log_mu)), color="#1f4e79", lw=2,
            label=f"LogNormal fit (NLL {nll_lognormal:.3f})")
    ax.set_xlabel(UNITS[lab] + f"  [shown up to 99.5th pct = {hi:.0f}]")
    ax.set_ylabel("density")
    ax.set_title(f"{lab.upper()}: n = {len(y):,}, skewness = {stats.skew(y):.2f}")
    ax.legend(frameon=False, fontsize=9)

    # Right: log scale, where a LogNormal is a Normal.
    ax = axes[i, 1]
    ly = np.log(y)
    lo_q, hi_q = np.quantile(ly, [0.0005, 0.9995])
    edges = aligned_edges(np.exp(lo_q), np.exp(hi_q), lab)
    edges = np.log(edges[edges > 0])
    ax.hist(ly[(ly >= lo_q) & (ly <= hi_q)], bins=edges, density=True, color="#9db4c8", edgecolor="none",
            label="observed")
    xl = np.linspace(lo_q, hi_q, 600)
    ax.plot(xl, stats.norm.pdf(xl, log_mu, log_sd), color="#1f4e79", lw=2, label="Normal fit on log scale")
    ax.set_xlabel(f"log({lab.upper()})")
    ax.set_title(f"log scale: skewness = {stats.skew(ly):.2f}")
    ax.legend(frameon=False, fontsize=9)

fig.suptitle("Next-morning WBC and PLT (train split, eligible rows): Normal vs LogNormal", fontsize=12)
fig.tight_layout()
fig.savefig(args.out_dir / "target_distributions_wbc_plt.png", dpi=150)
summary = pd.DataFrame(rows)
summary.to_csv(args.out_dir / "target_distributions_wbc_plt.csv", index=False)
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"Saved {args.out_dir / 'target_distributions_wbc_plt.png'}")
