"""Panel-level ranking metrics of the component models on validation and test.

    python run_panel_validation.py <data_dir> --out-dir ~/mimic_outputs/model_revision

A panel is stable when all three components are stable. Panels are ranked by the minimum
of the three P(stable); this is a ranking score, not a joint probability. Thresholds,
coverage and safety outcomes belong to the decision layer and are not computed here.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cbc_model.prediction.ngboost_model import KEYS, LABS

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data_dir", type=Path, help="Directory containing analysis_table.parquet.")
parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "model_revision",
                    help="Directory containing the component predictions.")
args = parser.parse_args()

rows = []
for split in ("val", "test"):
    labels = pd.read_parquet(args.data_dir / "analysis_table.parquet", columns=[*KEYS, "stable_panel"],
                             filters=[("split", "==", split)], engine="pyarrow").dropna(subset=["stable_panel"])
    panel = labels.copy()
    for lab in LABS:
        predictions = pd.read_parquet(args.out_dir / f"{lab}_predictions.parquet",
                                      columns=[*KEYS, "split", f"p_ngboost_{lab}"])
        predictions = predictions.loc[predictions["split"] == split].drop(columns="split")
        panel = panel.merge(predictions, on=KEYS, how="inner", validate="one_to_one")
    if panel.empty or len(panel) != len(labels):
        raise ValueError(f"{split}: {len(panel):,} matched rows for {len(labels):,} labeled panels.")

    probabilities = panel[[f"p_ngboost_{lab}" for lab in LABS]].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f"Invalid component probabilities on {split}.")
    y = panel["stable_panel"].astype(int).to_numpy()
    score = probabilities.min(axis=1)
    rows.append({"split": split, "model": "ngboost", "n_panels": len(panel), "stable_rate": y.mean(),
                 "auroc": roc_auc_score(y, score), "ap": average_precision_score(y, score)})

result = pd.DataFrame(rows)
result.to_csv(args.out_dir / "panel_ranking_metrics.csv", index=False)
print(result.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
