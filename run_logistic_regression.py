"""Tune logistic regression on train/val only and plot validation metrics."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED=7400; LABS=("hgb","wbc","plt"); CS=(.01,.1,1.,10.); FIELDS=("lab","C","auroc","ap","brier")

def read_csv(path):
    if not path.exists(): return []
    with path.open(newline="") as f: raw=list(csv.DictReader(f))
    return [{"lab":r["lab"],"C":float(r["C"]),"auroc":float(r["auroc"]),"ap":float(r["ap"]),"brier":float(r["brier"])} for r in raw]

def save(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def score(y,p):
    return {"auroc":float(roc_auc_score(y,p)),"ap":float(average_precision_score(y,p)),"brier":float(brier_score_loss(y,p))}

def tune(data_dir,csv_path,resume):
    from cbc_model.prediction.ngboost_model import FeaturePrep,load_lab,read_features
    rows=read_csv(csv_path) if resume else []; done={(r["lab"],r["C"]) for r in rows}; features=read_features(data_dir)
    for lab in LABS:
        train=load_lab(data_dir,lab,features,["train"]); val=load_lab(data_dir,lab,features,["val"])
        prep=FeaturePrep(features); prep.fit(train); xtr,xv=prep.transform(train),prep.transform(val)
        ytr=train[f"stable_{lab}"].astype(int).to_numpy(); yv=val[f"stable_{lab}"].astype(int).to_numpy()
        for c in CS:
            if (lab,c) in done: print(f"Skipping completed: {lab} C={c:g}"); continue
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,random_state=SEED))
            model.fit(xtr,ytr); row={"lab":lab,"C":c,**score(yv,model.predict_proba(xv)[:,1])}
            rows.append(row); save(rows,csv_path); done.add((lab,c))
            print(f"Saved {lab} C={c:g}: AUROC={row['auroc']:.17g}")
    return rows

def require_complete(rows):
    missing={(l,c) for l in LABS for c in CS}-{(r["lab"],r["C"]) for r in rows}
    if missing: raise ValueError(f"CSV is incomplete; missing {sorted(missing)}")

def plot(rows,path):
    require_complete(rows); fig,ax=plt.subplots(figsize=(7.2,4.8)); colors=("#35618f","#d95f02","#2a8c6f")
    for lab,color in zip(LABS,colors):
        part=sorted((r for r in rows if r["lab"]==lab),key=lambda r:r["C"])
        ax.plot([r["C"] for r in part],[r["auroc"] for r in part],marker="o",linewidth=2.2,label=lab.upper(),color=color)
    ax.set(xlabel="Inverse regularization strength (C)",ylabel="Validation AUROC",title="Logistic regression validation search")
    ax.set_xscale("log"); ax.set_xticks(CS,[f"{c:g}" for c in CS]); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=300,bbox_inches="tight"); plt.close(fig)

def report(rows):
    print("Selection rule: maximum full-precision validation AUROC (smaller C breaks an exact tie).")
    for lab in LABS:
        best=max((r for r in rows if r["lab"]==lab),key=lambda r:(r["auroc"],-r["C"]))
        print(f"{lab.upper()}: C={best['C']:g}, AUROC={best['auroc']:.17g}")

def arguments():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune",action="store_true"); mode.add_argument("--plot-only",action="store_true")
    p.add_argument("--resume",action="store_true"); p.add_argument("--data-dir",type=Path); p.add_argument("--output-dir",type=Path,default=Path("tuning_results")); a=p.parse_args()
    if a.tune and a.data_dir is None: p.error("--data-dir is required with --tune")
    if a.plot_only and a.resume: p.error("--resume is only valid with --tune")
    return a

def main():
    a=arguments(); csv_path=a.output_dir/"lr_validation_search.csv"; rows=tune(a.data_dir,csv_path,a.resume) if a.tune else read_csv(csv_path)
    if not rows: raise FileNotFoundError(f"No results found in {csv_path}")
    plot(rows,a.output_dir/"lr_c_vs_auroc.png"); report(rows)
if __name__=="__main__": main()
