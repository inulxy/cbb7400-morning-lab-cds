"""Decision-level evaluation of the CBC decision layer on the validation and test sets.

    python evaluate_decision_layer.py [--data-dir ~/mimic_outputs/cbc] [--pred-dir ~/mimic_outputs/model_revision] \
        [--n-boot 1000] [--out-dir ~/mimic_outputs/decision_layer_eval] [--retune]

- Threshold: STABILITY_THRESHOLD from decision_layer_final.py, chosen on the validation set
  (checked here with select_threshold); the test set is only evaluated with it. With --retune
  (retrained models), the threshold re-selected on validation is used instead.
- Snapshots without all three component predictions (last value too old or out of range)
  are counted as "Retain CBC" so rates are reported against every snapshot as well.
- A skipped component is correct when its next-morning value was stable; an omitted CBC is
  correct when all three were stable. A missed critical value is a skipped Hb with next
  Hb < 7 g/dL or a skipped PLT with next PLT < 50 K/uL.
- 95% CIs: patient-level bootstrap (resample subject_id), seed 7400.
- Baselines at the same safety rules: a carry-forward rule (omit when the last change of every
  component was itself stable) and NGBoost with the same number of omissions.
Prints and saves aggregate tables only; counts from 1 to 9 are shown as "<10".
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cbc_model.data.labels import stable_interval
from decision_layer_final import (
    PROBABILITY_COLUMNS,
    SAFETY_COLUMNS,
    STABILITY_THRESHOLD,
    apply_decision_layer,
)
from decision_layer_validation import select_threshold

DATA_DIR = Path.home() / "mimic_outputs" / "cbc"
PRED_DIR = Path.home() / "mimic_outputs" / "model_revision"
KEYS = ["hadm_id", "snapshot_time"]
LABS = ("hgb", "wbc", "plt")
SKIPPED = {"Omit CBC": LABS, "Hb/Hct only": ("wbc", "plt"), "WBC only": ("hgb", "plt"),
           "PLT only": ("hgb", "wbc"), "Retain CBC": ()}
ACTIONS = list(SKIPPED)
OUTCOMES = {"outcome_critical": "critical Hb/PLT next morning",
            "outcome_transfusion_24h": "transfusion within 24 h",
            "outcome_icu_24h": "ICU transfer within 24 h"}
CRITICAL = {"hgb": 7.0, "plt": 50.0}
MIN_CELL = 10


# ----------------------------------------------------------------------------- helpers
def cnt(x) -> str:
    x = int(x)
    return "<10" if 0 < x < MIN_CELL else f"{x:,}"


def pct(num, den, digits=1) -> str:
    num = int(num)
    if 0 < num < MIN_CELL:
        return "suppressed"
    return f"{100 * num / den:.{digits}f}" if den else "NA"


class Bootstrap:
    """Patient-level bootstrap of ratios of row sums."""

    def __init__(self, subject_id: pd.Series, n_boot: int, seed: int = 7400):
        self.codes, uniques = pd.factorize(subject_id)
        n_pat, rng, chunks = len(uniques), np.random.default_rng(seed), []
        for start in range(0, n_boot, 100):
            idx = rng.integers(0, n_pat, size=(min(100, n_boot - start), n_pat))
            chunks.append(np.stack([np.bincount(r, minlength=n_pat) for r in idx]).astype(np.float32))
        self.weights, self.n_pat = np.vstack(chunks), n_pat

    def ratio(self, num, den, scale=100.0) -> str:
        num, den = np.asarray(num, float), np.asarray(den, float)
        point = scale * num.sum() / den.sum()
        num_p = np.bincount(self.codes, num, minlength=self.n_pat)
        den_p = np.bincount(self.codes, den, minlength=self.n_pat)
        boot = scale * (self.weights @ num_p) / (self.weights @ den_p)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return f"{point:.1f} ({lo:.1f}-{hi:.1f})"


# ----------------------------------------------------------------------------- data
def load(data_dir: Path = DATA_DIR, pred_dir: Path = PRED_DIR) -> pd.DataFrame:
    cols = (["subject_id", *KEYS, "split", *OUTCOMES, *SAFETY_COLUMNS]
            + [f"{p}_{lab}" for lab in LABS for p in ("stable", "next")]
            + [f"{lab}_prev" for lab in LABS])
    table = pd.read_parquet(data_dir / "analysis_table.parquet", columns=list(dict.fromkeys(cols)),
                            filters=[("split", "in", ["val", "test"])])
    preds = None
    for lab in LABS:
        part = pd.read_parquet(pred_dir / f"{lab}_predictions.parquet",
                               columns=[*KEYS, "split", f"p_ngboost_{lab}"])
        part = part.loc[part["split"].isin(["val", "test"]), [*KEYS, f"p_ngboost_{lab}"]]
        preds = part if preds is None else preds.merge(part, on=KEYS, how="inner", validate="one_to_one")
    df = table.merge(preds, on=KEYS, how="left", validate="one_to_one")
    df["scored"] = df[PROBABILITY_COLUMNS].notna().all(axis=1)
    return df


def decide(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Apply the decision layer to scored rows; unscored rows are retained."""
    scored = apply_decision_layer(df.loc[df["scored"]], threshold=threshold)
    keep = ["prediction_recommendation", "final_recommendation", "safety_override", "panel_score",
            *[c for c in scored if c[:1] == "R" and c[1:2].isdigit()]]
    out = df.join(scored[keep])
    for col in ("prediction_recommendation", "final_recommendation"):
        out[col] = out[col].fillna("Retain CBC")
    for col in keep[2:]:
        if col != "panel_score":
            out[col] = out[col].astype("boolean").fillna(False).astype(bool)
    return out


def skipped_stats(df: pd.DataFrame, rec: str) -> pd.DataFrame:
    """Per row: number of skipped components, unstable skipped ones and missed critical values."""
    n_skip = np.zeros(len(df)); n_unstable = np.zeros(len(df)); n_crit = np.zeros(len(df))
    per_lab = {}
    for action, labs in SKIPPED.items():
        sel = df[rec].eq(action).to_numpy()
        for lab in labs:
            n_skip += sel
            unstable = sel & df[f"stable_{lab}"].eq(0).to_numpy()
            n_unstable += unstable
            per_lab.setdefault(lab, [np.zeros(len(df)), np.zeros(len(df))])
            per_lab[lab][0] += sel; per_lab[lab][1] += unstable
            if lab in CRITICAL:
                n_crit += sel & (df[f"next_{lab}"] < CRITICAL[lab]).to_numpy()
    out = pd.DataFrame({"skip": n_skip, "unstable": n_unstable, "critical": n_crit}, index=df.index)
    for lab, (s, u) in per_lab.items():
        out[f"skip_{lab}"], out[f"unstable_{lab}"] = s, u
    return out


def all_stable(df: pd.DataFrame) -> pd.Series:
    return df[[f"stable_{lab}" for lab in LABS]].eq(1).all(axis=1)


# ----------------------------------------------------------------------------- tables
def action_table(df: pd.DataFrame, rec: str) -> pd.DataFrame:
    n_all, n_scored = len(df), int(df["scored"].sum())
    rows = []
    for action, labs in SKIPPED.items():
        sel = df[rec].eq(action)
        n = int(sel.sum())
        row = {"Action": action, "n": cnt(n), "% of all snapshots": pct(n, n_all),
               "% of scored": pct(int((sel & df["scored"]).sum()), n_scored)}
        if labs:
            ok = df.loc[sel, [f"stable_{lab}" for lab in labs]].eq(1).all(axis=1).sum()
            row["Skipped tests stable (%)"] = pct(ok, n)
        else:
            row["Skipped tests stable (%)"] = ""
        rows.append(row)
    no_pred = int((~df["scored"]).sum())
    rows.append({"Action": "  of which Retain (no prediction)", "n": cnt(no_pred),
                 "% of all snapshots": pct(no_pred, n_all), "% of scored": "", "Skipped tests stable (%)": ""})
    return pd.DataFrame(rows)


def headline(df: pd.DataFrame, rec: str, boot: Bootstrap) -> pd.DataFrame:
    omit = df[rec].eq("Omit CBC").to_numpy(float)
    ok = (df[rec].eq("Omit CBC") & all_stable(df)).to_numpy(float)
    sk = skipped_stats(df, rec)
    ones, scored = np.ones(len(df)), df["scored"].to_numpy(float)
    rows = [
        ("Full CBC omitted, % of all snapshots", boot.ratio(omit, ones)),
        ("Full CBC omitted, % of scored snapshots", boot.ratio(omit, scored)),
        ("Omitted CBCs with all three stable (%)", boot.ratio(ok, omit)),
        ("Component tests skipped, % of all component tests", boot.ratio(sk["skip"], 3 * ones)),
        ("Skipped component tests that were stable (%)", boot.ratio(sk["skip"] - sk["unstable"], sk["skip"])),
    ]
    for lab in LABS:
        rows.append((f"  skipped {lab.upper()} stable (%)",
                     boot.ratio(sk[f"skip_{lab}"] - sk[f"unstable_{lab}"], sk[f"skip_{lab}"])))
    n_crit = int(sk["critical"].sum())
    rows.append(("Missed critical values (skipped Hb < 7 or PLT < 50), n",
                 cnt(n_crit) + f" ({1000 * n_crit / sk['skip'].sum():.2f} per 1,000 skipped tests)"
                 if n_crit >= MIN_CELL or n_crit == 0 else "<10"))
    return pd.DataFrame(rows, columns=["Metric", "Value (95% CI)"])


def outcome_table(df: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "Omit CBC, before rules": df["prediction_recommendation"].eq("Omit CBC"),
        "Omit CBC, after rules": df["final_recommendation"].eq("Omit CBC"),
        "Partial CBC, after rules": df["final_recommendation"].isin(["Hb/Hct only", "WBC only", "PLT only"]),
        "Retain CBC, scored": df["final_recommendation"].eq("Retain CBC") & df["scored"],
        "All scored snapshots": df["scored"],
        "All snapshots": pd.Series(True, index=df.index),
    }
    rows = []
    for name, sel in groups.items():
        n = int(sel.sum())
        row = {"Group": name, "n": cnt(n)}
        for col, label in OUTCOMES.items():
            k = int(df.loc[sel, col].eq(1).sum())
            row[f"{label}, n"] = cnt(k)
            row[f"{label}, %"] = pct(k, n, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def rule_ablation(df: pd.DataFrame) -> pd.DataFrame:
    rules = [c for c in df if c[:1] == "R" and c[1:2].isdigit()]
    model_omit = df["prediction_recommendation"].eq("Omit CBC")
    stable = all_stable(df)
    rows = []
    for name in ["(all rules)", *rules, "(no rules)"]:
        others = [] if name == "(no rules)" else [r for r in rules if r != name]
        override = df[others].any(axis=1) if others else pd.Series(False, index=df.index)
        omit = model_omit & ~override
        n = int(omit.sum())
        row = {"Rule set": name if name.startswith("(") else f"without {name}",
               "Triggered (scored)": "" if name.startswith("(") else cnt(df.loc[df["scored"], name].sum()),
               "Omitted": cnt(n), "All three stable (%)": pct((omit & stable).sum(), n, 2)}
        for col, label in OUTCOMES.items():
            row[label] = cnt(df.loc[omit, col].eq(1).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    """Carry-forward rule vs NGBoost at the same number of omissions (both after safety rules)."""
    carry = pd.Series(True, index=df.index)
    for lab in LABS:
        lo, hi = stable_interval(df[f"{lab}_prev"], lab, "consensus")
        last = df[f"{lab}_last"]
        carry &= df[f"{lab}_prev"].notna() & (last >= lo) & (last <= hi)
    eligible = df["scored"] & ~df["safety_override"]
    stable = all_stable(df)
    rows = []

    def add(name, omit):
        n = int(omit.sum())
        rows.append({"Method": name, "Omitted": cnt(n), "% of all snapshots": pct(n, len(df)),
                     "All three stable (%)": pct((omit & stable).sum(), n),
                     **{label: cnt(df.loc[omit, col].eq(1).sum()) for col, label in OUTCOMES.items()}})

    omit_carry = eligible & carry
    add("Carry-forward rule (last change stable)", omit_carry)
    k = int(omit_carry.sum())
    top = df.loc[eligible, "panel_score"].nlargest(k).index
    add("NGBoost, same number omitted", df.index.isin(top) & eligible)
    add("NGBoost at the validation threshold", df["final_recommendation"].eq("Omit CBC"))
    rows.append({"Method": "Random omission (expected)", "Omitted": "", "% of all snapshots": "",
                 "All three stable (%)": pct(stable[eligible].sum(), int(eligible.sum()))})
    return pd.DataFrame(rows)


def sensitivity(val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    val_scored = val.loc[val["scored"]]
    rows = []
    for target in (0.85, 0.90, 0.95):
        t = select_threshold(val_scored, target=target)
        row = {"Target precision (val)": f"{target:.0%}", "Threshold": f"{t:.4f}"}
        for name, part in (("val", val), ("test", test)):
            d = decide(part, t)
            omit = d["final_recommendation"].eq("Omit CBC")
            n = int(omit.sum())
            row[f"{name} omitted (% all)"] = pct(n, len(d))
            row[f"{name} all stable (%)"] = pct((omit & all_stable(d)).sum(), n)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--retune", action="store_true",
                        help="use the threshold re-selected on validation (for retrained models) "
                             "instead of requiring it to equal STABILITY_THRESHOLD")
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "mimic_outputs" / "decision_layer_eval")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

    df = load(args.data_dir.expanduser(), args.pred_dir.expanduser())
    val, test = df.loc[df["split"].eq("val")].copy(), df.loc[df["split"].eq("test")].copy()
    t_val = select_threshold(val.loc[val["scored"]])
    print(f"Threshold: {STABILITY_THRESHOLD} (re-derived on val: {t_val:.6f})")
    threshold = STABILITY_THRESHOLD
    if args.retune:
        threshold = t_val
        print(f"--retune: using {threshold:.6f}")
    elif abs(t_val - STABILITY_THRESHOLD) > 1e-5:
        raise ValueError("STABILITY_THRESHOLD does not match the validation-set selection "
                         "(retrained models? use --retune).")

    tables = {}
    for name, part in (("val", val), ("test", test)):
        d = decide(part, threshold)
        boot = Bootstrap(d["subject_id"], args.n_boot)
        print(f"\n================ {name.upper()}: {len(d):,} snapshots, {int(d['scored'].sum()):,} scored "
              f"(all three predictions), {d['subject_id'].nunique():,} patients")
        for rec, stage in (("prediction_recommendation", "before"), ("final_recommendation", "after")):
            t = action_table(d, rec)
            tables[f"{name}_actions_{stage}_rules"] = t
            print(f"\n--- Actions, {stage} safety rules ---\n{t.to_string(index=False)}")
            t = headline(d, rec, boot)
            tables[f"{name}_headline_{stage}_rules"] = t
            print(f"\n--- Headline, {stage} safety rules ---\n{t.to_string(index=False)}")
        t = outcome_table(d)
        tables[f"{name}_outcomes"] = t
        print(f"\n--- Downstream outcomes by group ---\n{t.to_string(index=False)}")
        if name == "test":
            for key, fn in (("rule_ablation", rule_ablation), ("baselines", baseline_table)):
                t = fn(d)
                tables[f"test_{key}"] = t
                print(f"\n--- {key.replace('_', ' ').capitalize()} (test) ---\n{t.to_string(index=False)}")

    t = sensitivity(val, test)
    tables["threshold_sensitivity"] = t
    print(f"\n--- Threshold sensitivity (after rules) ---\n{t.to_string(index=False)}")
    for key, t in tables.items():
        t.to_csv(args.out_dir / f"{key}.csv", index=False)
    print(f"\nAggregate tables written to {args.out_dir}")


if __name__ == "__main__":
    main()
