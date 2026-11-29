"""Feature importance of the final NGBoost models.

    python feature_importance.py --out-dir ~/mimic_outputs/model_revision [--top 15]

NGBoost fits one set of trees per distribution parameter: the location (the mean for Normal,
mu = log-scale mean for LogNormal) and the spread (log sigma). Importance is the split-gain
(impurity) importance of the trees, weighted by each round's step size, as in
NGBRegressor.feature_importances_, but counting only the rounds up to the chosen stopping round
(training continued for the patience rounds after it). Importances sum to 1 per parameter.

Split-gain importance shows which inputs the model relies on. It is not a causal effect, and it
can favour continuous inputs with many possible split points. A feature and its missing-value
indicator are reported separately (the indicator is marked "(missing)").
Writes feature_importance.csv and feature_importance.png.
"""

import argparse
import copy
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cbc_model.prediction.ngboost_model import LABS

PARAMS = ["location", "spread"]
COLORS = {"location": "#1f4e79", "spread": "#c0504d"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision")
parser.add_argument("--top", type=int, default=15)
args = parser.parse_args()


def label(name: str) -> str:
    return name.replace("missingindicator_", "") + " (missing)" if name.startswith("missingindicator_") else name


rows = []
for lab in LABS:
    bundle = pickle.loads((args.out_dir / f"ngboost_{lab}.pkl").read_bytes())
    model, n = copy.copy(bundle["model"]), bundle["n_rounds"]
    model.base_models, model.scalings = model.base_models[:n], model.scalings[:n]
    importance = model.feature_importances_                  # shape (2 parameters, n_inputs)
    for j, name in enumerate(bundle["prep"].output_names):
        rows.append({"lab": lab, "feature": label(name), **{p: importance[i, j] for i, p in enumerate(PARAMS)}})
table = pd.DataFrame(rows)
table.to_csv(args.out_dir / "feature_importance.csv", index=False)

fig, axes = plt.subplots(len(PARAMS), len(LABS), figsize=(5.4 * len(LABS), 0.33 * args.top * 2 + 2.5))
for i, param in enumerate(PARAMS):
    for j, lab in enumerate(LABS):
        top = table.loc[table["lab"] == lab].nlargest(args.top, param).iloc[::-1]
        ax = axes[i, j]
        ax.barh(top["feature"], top[param], color=COLORS[param])
        ax.set_title(f"{lab.upper()}: {'location (center)' if param == 'location' else 'spread (uncertainty)'}"
                     " of the next value", fontsize=10)
        ax.set_xlabel("share of split gain")
        ax.tick_params(axis="y", labelsize=8)
fig.suptitle(f"Top {args.top} inputs per component and distribution parameter (final models)", fontsize=12)
fig.tight_layout()
fig.savefig(args.out_dir / "feature_importance.png", dpi=150)

for lab in LABS:
    for param in PARAMS:
        top = table.loc[table["lab"] == lab].nlargest(8, param)
        print(f"{lab} {param}: " + ", ".join(f"{f} {v:.3f}" for f, v in zip(top["feature"], top[param])))
