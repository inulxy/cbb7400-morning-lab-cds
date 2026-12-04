"""Tune random forests on train/val only and plot the complete validation grid."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score

SEED=7400; LABS=("hgb","wbc","plt"); DEPTHS=(8,12,16,20); LEAVES=(10,20,50)
FIELDS=("lab","max_depth","min_samples_leaf","auroc","ap","brier")

def read_csv(path):
    if not path.exists(): return []
    with path.open(newline="") as f: raw=list(csv.DictReader(f))
    return [{"lab":r["lab"],"max_depth":int(r["max_depth"]),"min_samples_leaf":int(r["min_samples_leaf"]),"auroc":float(r["auroc"]),"ap":float(r["ap"]),"brier":float(r["brier"])} for r in raw]

def save(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def score(y,p): return {"auroc":float(roc_auc_score(y,p)),"ap":float(average_precision_score(y,p)),"brier":float(brier_score_loss(y,p))}

def tune(data_dir,csv_path,resume):
    from cbc_model.prediction.ngboost_model import FeaturePrep,load_lab,read_features
    rows=read_csv(csv_path) if resume else []; done={(r["lab"],r["max_depth"],r["min_samples_leaf"]) for r in rows}; features=read_features(data_dir)
    for lab in LABS:
        train=load_lab(data_dir,lab,features,["train"]); val=load_lab(data_dir,lab,features,["val"])
        prep=FeaturePrep(features); prep.fit(train); xtr,xv=prep.transform(train),prep.transform(val)
        ytr=train[f"stable_{lab}"].astype(int).to_numpy(); yv=val[f"stable_{lab}"].astype(int).to_numpy()
        for depth in DEPTHS:
            for leaf in LEAVES:
                key=(lab,depth,leaf)
                if key in done: print(f"Skipping completed: {lab} depth={depth} leaf={leaf}"); continue
                model=RandomForestClassifier(n_estimators=100,max_depth=depth,min_samples_leaf=leaf,max_features="sqrt",random_state=SEED,n_jobs=-1)
                model.fit(xtr,ytr); row={"lab":lab,"max_depth":depth,"min_samples_leaf":leaf,**score(yv,model.predict_proba(xv)[:,1])}
                rows.append(row); save(rows,csv_path); done.add(key)
                print(f"Saved {lab} depth={depth} leaf={leaf}: AUROC={row['auroc']:.17g}")
    return rows

def require_complete(rows):
    missing={(l,d,m) for l in LABS for d in DEPTHS for m in LEAVES}-{(r["lab"],r["max_depth"],r["min_samples_leaf"]) for r in rows}
    if missing: raise ValueError(f"CSV is incomplete; missing {sorted(missing)}")

def curves(rows,path):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,lab in zip(axes,LABS):
        for leaf in LEAVES:
            part=sorted((r for r in rows if r["lab"]==lab and r["min_samples_leaf"]==leaf),key=lambda r:r["max_depth"])
            ax.plot([r["max_depth"] for r in part],[r["auroc"] for r in part],marker="o",linewidth=2,label=f"leaf={leaf}")
        ax.set(title=lab.upper(),xlabel="Maximum tree depth",ylabel="Validation AUROC"); ax.set_xticks(DEPTHS); ax.grid(alpha=.25); ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Random forest validation search"); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=300,bbox_inches="tight"); plt.close(fig)

def heatmap(rows, path):
    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 3.7),
        constrained_layout=True
    )

    mats = {
        l: np.array([
            [
                next(
                    r["auroc"] for r in rows
                    if r["lab"] == l
                    and r["min_samples_leaf"] == m
                    and r["max_depth"] == d
                )
                for d in DEPTHS
            ]
            for m in LEAVES
        ])
        for l in LABS
    }

    lo = min(float(m.min()) for m in mats.values())
    hi = max(float(m.max()) for m in mats.values())

    for ax, lab in zip(axes, LABS):
        mat = mats[lab]

        image = ax.imshow(
            mat,
            aspect="auto",
            cmap="Blues",
            vmin=lo,
            vmax=hi
        )

        for i in range(len(LEAVES)):
            for j in range(len(DEPTHS)):
                ax.text(
                    j, i, f"{mat[i, j]:.4f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if mat[i, j] > (lo + hi) / 2 else "black"
                )

        ax.set(
            title=lab.upper(),
            xlabel="max_depth",
            ylabel="min_samples_leaf"
        )
        ax.set_xticks(range(len(DEPTHS)), DEPTHS)
        ax.set_yticks(range(len(LEAVES)), LEAVES)

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.75,
        pad=0.03,
        label="Validation AUROC"
    )

    fig.suptitle("Random forest complete validation grid")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
def report(rows):
    print("Selection rule: maximum full-precision validation AUROC (shallower depth, then larger leaf, break exact ties).")
    for lab in LABS:
        b=max((r for r in rows if r["lab"]==lab),key=lambda r:(r["auroc"],-r["max_depth"],r["min_samples_leaf"]))
        print(f"{lab.upper()}: depth={b['max_depth']}, leaf={b['min_samples_leaf']}, AUROC={b['auroc']:.17g}")

def arguments():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True); mode.add_argument("--tune",action="store_true"); mode.add_argument("--plot-only",action="store_true")
    p.add_argument("--resume",action="store_true"); p.add_argument("--data-dir",type=Path); p.add_argument("--output-dir",type=Path,default=Path("tuning_results")); a=p.parse_args()
    if a.tune and a.data_dir is None: p.error("--data-dir is required with --tune")
    if a.plot_only and a.resume: p.error("--resume is only valid with --tune")
    return a

def main():
    a=arguments(); csv_path=a.output_dir/"rf_validation_search.csv"; rows=tune(a.data_dir,csv_path,a.resume) if a.tune else read_csv(csv_path)
    if not rows: raise FileNotFoundError(f"No results found in {csv_path}")
    require_complete(rows); curves(rows,a.output_dir/"rf_depth_vs_auroc.png"); heatmap(rows,a.output_dir/"rf_validation_heatmap.png"); report(rows)
if __name__=="__main__": main()
