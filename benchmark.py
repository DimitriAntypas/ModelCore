"""Reproduce ModelCore's independent, fixed-holdout experiments."""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, StratifiedKFold, TimeSeriesSplit, KFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, average_precision_score, roc_auc_score, brier_score_loss,
    log_loss, mean_absolute_error, mean_squared_error, r2_score, roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve

from datasets import load_credit, load_estate, load_bankruptcy, require_dataset, checksum, DATASETS
from models import Standardizer, KNNClassifier, LinearRegressor, LogisticClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
K_GRID = [3, 5, 9, 15, 25, 51]
L2_GRID = [.001, .01, .1, 1.0]


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y,p)))


def regression_metrics(y,p):
    return {"rmse": rmse(y,p), "mae": float(mean_absolute_error(y,p)),
            "r2": float(r2_score(y,p))}


def classification_metrics(y,p):
    return {"accuracy":float(accuracy_score(y,p)),
            "balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "macro_f1": float(f1_score(y,p,average="macro",zero_division=0))}


def binary_metrics(y,p):
    labels = (p>=.5).astype(int)
    return {**classification_metrics(y, labels), "roc_auc":float(roc_auc_score(y,p)),
            "average_precision":float(average_precision_score(y,p)),
            "brier_score":float(brier_score_loss(y,p)),
            "log_loss":float(log_loss(y,p,labels=[0,1])),
            "recall":float(recall_score(y,labels,zero_division=0)),
            "precision":float(precision_score(y,labels,zero_division=0))}


def train_model(kind, parameter, X, y):
    model = (KNNClassifier(k=parameter) if kind=="knn" else
             LinearRegressor(l2=parameter) if kind=="linear" else
             LogisticClassifier(l2=parameter, max_iter=1800, tol=1e-7))
    return model.fit(X,y)


def choose_parameter(kind, X, y, folds, grid):
    """Select only on internal validation folds; fit a fresh scaler per fold."""
    prepared=[]
    for tr,va in folds:
        scaler=Standardizer()
        prepared.append((scaler.fit_transform(X[tr]), y[tr], scaler.transform(X[va]), y[va]))
    rows=[]
    for p in grid:
        scores=[]
        diagnostics=[]
        for xtr,ytr,xva,yva in prepared:
            model=train_model(kind,p,xtr,ytr)
            if kind=="knn":
                score=average_precision_score(yva, model.predict_proba(xva)[:, 1])
            elif kind=="linear":
                score=rmse(yva,model.predict(xva))
            else:
                score=log_loss(yva,model.predict_proba(xva),labels=[0,1])
            scores.append(float(score))
            if hasattr(model,"optimization_"):
                diagnostics.append(model.optimization_)
        row={"parameter":p,"fold_scores":scores,"mean_score":float(np.mean(scores)),
             "std_score":float(np.std(scores))}
        if diagnostics:
            row["folds_converged"]=sum(d["converged"] for d in diagnostics)
        rows.append(row)
        print(kind, p, "CV mean", round(row["mean_score"],6), flush=True)
    selected=(max(rows,key=lambda r:r["mean_score"]) if kind=="knn"
              else min(rows,key=lambda r:r["mean_score"]))
    return selected["parameter"],rows


def bootstrap_ci(y, p, metric, *, draws=250, seed=SEED):
    """Fixed-model IID row bootstrap, descriptive only (not training uncertainty)."""
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(draws):
        i=rng.integers(0,len(y),len(y))
        try:
            value=metric(y[i],p[i])
            if np.isfinite(value): values.append(float(value))
        except ValueError:
            continue
    return {"lower":float(np.percentile(values,2.5)),"upper":float(np.percentile(values,97.5)),
            "resamples":len(values),"method":"IID holdout-row percentile bootstrap"}


# Illustrative relative costs, not observed financial losses.
BANKRUPTCY_COST_RATIOS = (1, 5, 10, 20, 50)
PRIMARY_BANKRUPTCY_COST_RATIO = 20


def decision_metrics(y, p, threshold, missed_cost=20):
    """Evaluate a fixed review rule with one cost unit per false alarm."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or len(y) == 0
            or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or not np.isfinite(threshold)
            or threshold < 0 or not np.isfinite(missed_cost) or missed_cost <= 0):
        raise ValueError("Invalid binary decision inputs")
    flag = p >= threshold
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "specificity": tn / max(tn + fp, 1),
            "balanced_accuracy": .5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            "flagged_rate": (tp + fp) / len(y),
            "cost": float(missed_cost * fn + fp), "cost_per_record": float((missed_cost * fn + fp) / len(y))}


def select_cost_threshold(y, p, missed_cost):
    """Minimize empirical cost on training OOF scores only; ties prefer fewer alerts."""
    p = np.asarray(p, dtype=float)
    candidates = np.unique(np.r_[0., p, np.nextafter(1., 2.)])
    rows = [decision_metrics(y, p, t, missed_cost) for t in candidates]
    return min(rows, key=lambda row: (row["cost"], -row["threshold"]))


def knn_oof_scores(X, y, folds, k):
    """Each training row is scored by a model and scaler not fitted on that row."""
    scores = np.full(len(y), np.nan)
    seen = np.zeros(len(y), dtype=int)
    for tr, va in folds:
        if np.intersect1d(tr, va).size:
            raise ValueError("Overlapping training and validation folds")
        scaler = Standardizer()
        model = KNNClassifier(k).fit(scaler.fit_transform(X[tr]), y[tr])
        scores[va] = model.predict_proba(scaler.transform(X[va]))[:, 1]
        seen[va] += 1
    if not np.all(seen == 1) or not np.isfinite(scores).all():
        raise ValueError("Expected exactly one OOF prediction per training observation")
    return scores


def bankruptcy_decision_study(policies, yte, p):
    """Fit each illustrative cost policy on training OOF data; evaluate fixed policies."""
    scenarios = []
    for ratio, chosen in zip(BANKRUPTCY_COST_RATIOS, policies):
        scenarios.append({"missed_cost_ratio": ratio, "training_oof": chosen,
                          "holdout_selected": decision_metrics(yte, p, chosen["threshold"], ratio),
                          "holdout_default": decision_metrics(yte, p, .5, ratio),
                          "holdout_flag_none": decision_metrics(yte, p, np.nextafter(1., 2.), ratio),
                          "holdout_flag_all": decision_metrics(yte, p, 0., ratio)})
    return {"selection": "Minimize FN*ratio + FP on training-only five-fold OOF scores",
            "primary_missed_cost_ratio": PRIMARY_BANKRUPTCY_COST_RATIO,
            "cost_units": "Illustrative normalized units; no actual exposures or monetary losses",
            "validation_scope": "Retrospective extension; original holdout was previously examined",
            "scenarios": scenarios}


def knn_experiment(data_dir=ROOT/"data", smoke=False):
    """Non-parametric corporate bankruptcy risk scores; no holdout tuning."""
    if smoke:
        X,y=make_classification(n_samples=600,n_features=10,n_informative=6,
                                weights=[.94,.06],random_state=SEED)
        names=[f"x{i}" for i in range(X.shape[1])]
        dataset="Synthetic bankruptcy smoke test (not empirical evidence)"
    else:
        X,y,names=load_bankruptcy(data_dir)
        dataset="UCI Taiwanese Bankruptcy Prediction"
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(Xtr,ytr))
    k,cv=choose_parameter("knn",Xtr,ytr,folds,K_GRID)
    oof=knn_oof_scores(Xtr,ytr,folds,k)
    # Select the policies before producing any holdout predictions.
    policies=[select_cost_threshold(ytr,oof,ratio) for ratio in BANKRUPTCY_COST_RATIOS]
    scaler=Standardizer()
    tr,te=scaler.fit_transform(Xtr),scaler.transform(Xte)
    model=KNNClassifier(k).fit(tr,ytr)
    reference=KNeighborsClassifier(n_neighbors=k,weights="uniform",metric="euclidean",
                                   algorithm="brute").fit(tr,ytr)
    p,r=model.predict_proba(te)[:,1],reference.predict_proba(te)[:,1]
    prior=np.repeat(ytr.mean(),len(yte))
    fpr,tpr,_=roc_curve(yte,p,drop_intermediate=False)
    precision,recall,_=precision_recall_curve(yte,p)
    return {
        "dataset":dataset,"rows":len(X),"features":X.shape[1],"feature_names":names,
        "training_rows":len(tr),"holdout_rows":len(te),"split":"Stratified 80/20, seed 42",
        "cv":"5-fold stratified, training only",
        "training_bankruptcy_rate":float(ytr.mean()),"holdout_bankruptcy_rate":float(yte.mean()),
        "selection_metric":"average precision","selected_k":k,"cv_scores":cv,
        "custom_metrics":binary_metrics(yte,p),"reference_metrics":binary_metrics(yte,r),
        "dummy_metrics":binary_metrics(yte,prior),
        "prediction_agreement":float(np.mean((p>=.5)==(r>=.5))),
        "max_probability_difference":float(np.max(np.abs(p-r))),
        "average_precision_bootstrap_95_ci":bootstrap_ci(yte,p,average_precision_score),
        "decision_study":bankruptcy_decision_study(policies,yte,p),
        "evaluation_curves":{"roc":{"fpr":fpr.tolist(),"tpr":tpr.tolist()},
                             "precision_recall":{"recall":recall.tolist(),"precision":precision.tolist()}},
    }, {"truth":yte,"custom":p,"reference":r}


def temporal_indices(month):
    """Hold out the last three distinct months as a group; no month overlap."""
    ordered=np.unique(month)
    cutoff=ordered[-3]
    tr=np.flatnonzero(month<cutoff)
    te=np.flatnonzero(month>=cutoff)
    train_month=month[tr]
    groups=np.unique(train_month)
    folds=[]
    for group_tr,group_va in TimeSeriesSplit(n_splits=4).split(groups):
        a=np.flatnonzero(np.isin(train_month,groups[group_tr]))
        b=np.flatnonzero(np.isin(train_month,groups[group_va]))
        assert train_month[a].max()<train_month[b].min()
        folds.append((a,b))
    assert month[tr].max()<month[te].min()
    return tr,te,folds


def format_month(value):
    # Retain the source numeric transaction-month code rather than imposing a calendar convention.
    return round(float(value)/12, 6)


def estate_experiment(data_dir, smoke=False):
    if smoke:
        X,y=make_regression(n_samples=240,n_features=5,noise=10,random_state=SEED)
        tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=SEED)
        folds=list(KFold(n_splits=4,shuffle=True,random_state=SEED).split(X[tr]))
        names=[f"x{i}" for i in range(X.shape[1])]
        meta={"dataset":"Synthetic regression smoke test","split":"Random holdout, synthetic",
              "cv":"4-fold training only","target_units":"synthetic units"}
    else:
        X,y,month,names=load_estate(data_dir)
        tr,te,folds=temporal_indices(month)
        meta={"dataset":"UCI Real Estate Valuation","split":"Final three transaction-month groups held out",
              "cv":"4 expanding-window splits by transaction-month group",
              "training_month_groups":[format_month(v) for v in np.unique(month[tr])],
              "holdout_month_groups":[format_month(v) for v in np.unique(month[te])],
              "target_units":"10,000 NTD per ping"}
    parameter,cv=choose_parameter("linear",X[tr],y[tr],folds,L2_GRID)
    scaler=Standardizer()
    xtr,xte=scaler.fit_transform(X[tr]),scaler.transform(X[te])
    model=LinearRegressor(l2=parameter).fit(xtr,y[tr])
    # scikit-learn minimizes sum of squared errors + alpha ||w||².
    ref=Ridge(alpha=parameter*len(tr),fit_intercept=True).fit(xtr,y[tr])
    p,r=model.predict(xte),ref.predict(xte)
    baseline=np.repeat(y[tr].mean(),len(te))
    result={**meta,"rows":len(X),"features":X.shape[1],"feature_names":names,
            "training_rows":len(tr),"holdout_rows":len(te),"selected_l2":parameter,
            "selection_metric":"rmse","cv_scores":cv,"custom_metrics":regression_metrics(y[te],p),
            "reference_metrics":regression_metrics(y[te],r),"dummy_metrics":regression_metrics(y[te],baseline),
            "max_prediction_difference":float(np.max(np.abs(p-r))),
            "optimization":model.optimization_,"rmse_bootstrap_95_ci":bootstrap_ci(y[te],p,rmse),
            "standardized_coefficients":dict(zip(names,model.coef_.tolist()))}
    return result,{"truth":y[te],"custom":p,"reference":r,"loss":model.loss_history_}


def credit_experiment(data_dir,smoke=False):
    if smoke:
        X,y=make_classification(n_samples=600,n_features=8,n_informative=5,
                                weights=[.78,.22],random_state=SEED)
        names=[f"x{i}" for i in range(X.shape[1])]
        meta={"dataset":"Synthetic classification smoke test"}
    else:
        X,y,names=load_credit(data_dir)
        meta={"dataset":"UCI Default of Credit Card Clients",
              "excluded_variables":["ID","SEX","EDUCATION","MARRIAGE","AGE"]}
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=SEED,stratify=y)
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(X[tr],y[tr]))
    parameter,cv=choose_parameter("logistic",X[tr],y[tr],folds,L2_GRID)
    scaler=Standardizer()
    xtr,xte=scaler.fit_transform(X[tr]),scaler.transform(X[te])
    model=LogisticClassifier(l2=parameter,max_iter=2500,tol=1e-8).fit(xtr,y[tr])
    # scikit-learn's mean NLL penalty equals 1/(C*n); use the same fitted objective.
    ref=LogisticRegression(C=1/(parameter*len(tr)),solver="lbfgs",tol=1e-11,max_iter=3000).fit(xtr,y[tr])
    p,r=model.predict_proba(xte)[:,1],ref.predict_proba(xte)[:,1]
    baseline=np.repeat(y[tr].mean(),len(te))
    result={**meta,"rows":len(X),"features":X.shape[1],"feature_names":names,
            "training_rows":len(tr),"holdout_rows":len(te),"split":"Stratified 80/20, seed 42",
            "cv":"5-fold stratified, training only","training_default_rate":float(y[tr].mean()),
            "holdout_default_rate":float(y[te].mean()),"selected_l2":parameter,
            "selection_metric":"log loss","cv_scores":cv,
            "custom_metrics":binary_metrics(y[te],p),"reference_metrics":binary_metrics(y[te],r),
            "dummy_metrics":binary_metrics(y[te],baseline),
            "max_probability_difference":float(np.max(np.abs(p-r))),
            "optimization":model.optimization_,
            "roc_auc_bootstrap_95_ci":bootstrap_ci(y[te],p,roc_auc_score),
            "standardized_coefficients":dict(zip(names,model.coef_.tolist()))}
    return result,{"truth":y[te],"custom":p,"reference":r,"loss": model.loss_history_}


def make_figures(report,estate,credit,out_dir,knn=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold","text.color":"#172b41",
                         "axes.labelcolor":"#334155","xtick.color":"#475569","ytick.color":"#475569"})
    green,gray,orange="#09796c","#687d90","#bb6b36"
    fig,ax=plt.subplots(2,2,figsize=(12,8.1),layout="constrained")
    p=estate["custom"]; y=estate["truth"]; metrics=report["estate"]["custom_metrics"]
    ax[0,0].scatter(y,p,s=18,c=green,alpha=.65,edgecolors="none")
    low,high=min(y.min(),p.min()),max(y.max(),p.max())
    ax[0,0].plot([low,high],[low,high],"--",c=gray,lw=1)
    ax[0,0].set(title=f"Property valuation | R² = {metrics['r2']:.3f}",
                xlabel="Observed value (10,000 NTD/ping)",ylabel="Predicted value (10,000 NTD/ping)")
    ax[0,1].scatter(p,y-p,s=18,c=green,alpha=.65,edgecolors="none")
    ax[0,1].axhline(0,c=gray,ls="--")
    ax[0,1].set(title=f"Property residuals | RMSE = {metrics['rmse']:.2f}",
                xlabel="Predicted value (10,000 NTD/ping)",ylabel="Observed − predicted")
    y=credit["truth"]
    for key,label,color in [("reference","scikit-learn",gray),("custom","NumPy model",green)]:
        p=credit[key]
        fpr,tpr,_=roc_curve(y,p)
        ax[1,0].plot(fpr,tpr,c=color,lw=2,label=f"{label}: {roc_auc_score(y,p):.3f}",
                     ls="--" if key=="reference" else "-")
        prec,rec,_=precision_recall_curve(y,p)
        ax[1,1].plot(rec,prec,c=color,lw=2,label=f"{label}: {average_precision_score(y,p):.3f}",
                     ls="--" if key=="reference" else "-")
    ax[1,0].plot([0,1],[0,1],"--",c="#b5c0cb");ax[1,1].axhline(y.mean(),c="#b5c0cb",ls="--",label="Default prevalence")
    ax[1,0].set(title="Credit default | ROC-AUC",xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.02))
    ax[1,1].set(title="Credit default | Average precision",xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    for a in ax.ravel(): a.grid(alpha=.17);a.set_axisbelow(True)
    for a in ax[1]:a.legend(loc="best",frameon=False)
    fig.suptitle("ModelCore | Independent finance holdout evaluation",fontsize=17,fontweight="bold",x=.02,ha="left")
    fig.savefig(out_dir/"finance_evaluation.png",dpi=170,bbox_inches="tight",facecolor="white");plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for a,series,title in [(ax[0],estate["loss"],"Ridge | Training loss"),(ax[1],credit["loss"],"Logistic | Training loss")]:
        improvement=np.maximum(series-series[-1],1e-15)
        a.semilogy(np.arange(len(series)),improvement,c=green,lw=1.8)
        a.set(title=title,xlabel="Gradient descent iteration",ylabel="Objective minus final objective (log scale)")
    y=credit["truth"]
    for key,label,color in [("reference","scikit-learn",gray),("custom","NumPy model",green)]:
        obs,forecast=calibration_curve(y,credit[key],n_bins=10,strategy="quantile")
        ax[2].plot(forecast,obs,"o-",c=color,label=label,ms=5,lw=1.8)
    ax[2].plot([0,1],[0,1],"--",c="#b5c0cb")
    ax[2].set(title="Credit probability calibration",xlabel="Mean predicted probability",ylabel="Observed default rate",xlim=(0,1),ylim=(0,1))
    ax[2].legend(frameon=False,fontsize=9)
    for a in ax: a.grid(alpha=.17);a.set_axisbelow(True)
    fig.suptitle("ModelCore | Optimization and probability diagnostics",fontsize=17,fontweight="bold",x=.02,ha="left")
    fig.savefig(out_dir/"optimization_diagnostics.png",dpi=170,bbox_inches="tight",facecolor="white");plt.close(fig)
    if knn is not None:
        fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
        y=knn["truth"]
        for key,label,color in [("reference","scikit-learn",gray),("custom","NumPy KNN",green)]:
            p=knn[key]
            fpr,tpr,_=roc_curve(y,p)
            precision,recall,_=precision_recall_curve(y,p)
            ax[0].plot(fpr,tpr,c=color,label=f"{label}: {roc_auc_score(y,p):.3f}")
            ax[1].plot(recall,precision,c=color,label=f"{label}: {average_precision_score(y,p):.3f}")
        ax[0].plot([0,1],[0,1],"--",c=gray)
        ax[1].axhline(y.mean(),c=gray,ls="--",label="Bankruptcy prevalence")
        ax[0].set(title="Corporate bankruptcy | ROC-AUC",xlabel="False positive rate",ylabel="True positive rate")
        ax[1].set(title="Corporate bankruptcy | Average precision",xlabel="Recall",ylabel="Precision")
        for a in ax:
            a.legend(frameon=False);a.grid(alpha=.17)
        fig.savefig(out_dir/"bankruptcy_evaluation.png",dpi=170,bbox_inches="tight",facecolor="white")
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir",type=Path,default=ROOT/"data")
    ap.add_argument("--report", type=Path,default=ROOT/"metrics.json")
    ap.add_argument("--plots",action="store_true")
    ap.add_argument("--plot-dir",type=Path,default=ROOT)
    ap.add_argument("--smoke",action="store_true",help="Offline synthetic finance smoke cases; not published result reproduction.")
    a=ap.parse_args()
    if a.smoke and a.plots:
        ap.error("Plots are reserved for the real UCI finance evaluation.")
    if a.smoke and a.report==ROOT/"metrics.json":
        ap.error("Pass --report out/smoke.json to avoid overwriting the real-data report.")
    t=time.perf_counter()
    knn,knn_plot=knn_experiment(a.data_dir,a.smoke)
    estate,estate_plot=estate_experiment(a.data_dir,a.smoke)
    credit,credit_plot=credit_experiment(a.data_dir,a.smoke)
    result={"purpose":"Educational retrospective validation; not deployable lending or valuation advice.",
            "smoke":a.smoke,"seed":SEED,
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                           "scipy":scipy.__version__,"scikit-learn":sklearn.__version__,"threads":1},
            "knn":knn,"estate":estate,"credit":credit,"wall_seconds":round(time.perf_counter()-t,2)}
    if not a.smoke:
        result["datasets"]={k:{"source":v["doi"],"source_file_sha256":checksum(require_dataset(k,a.data_dir).read_bytes())} for k,v in DATASETS.items()}
    a.report.parent.mkdir(exist_ok=True,parents=True)
    a.report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if a.plots:
        a.plot_dir.mkdir(exist_ok=True,parents=True)
        make_figures(result,estate_plot,credit_plot,a.plot_dir,knn_plot)
    print(json.dumps({key:result[key]["custom_metrics"] for key in ("knn","estate","credit")},indent=2))
    print("Report:",a.report,"runtime",result["wall_seconds"],"s",flush=True)


if __name__=="__main__":
    main()
