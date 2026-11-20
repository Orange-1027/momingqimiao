"""Derive paired effects, shadow gates and a PCA figure from the completed R5 run."""
import argparse
import hashlib
from pathlib import Path

from r5_batch9_incremental import (OUT, ROOT, INDEPENDENT, Model, SUBDIR, arrays,
                                   as_rows, count, frozen, load_unit, read, write, sha)
import numpy as np


def paired_intervals(y, predictions, pairs):
    rng = np.random.Generator(np.random.PCG64(20261118))
    classes = [np.flatnonzero(y == i) for i in range(1, 7)]
    samples = np.concatenate([rng.choice(group, (2000, len(group))) for group in classes], axis=1)
    offset = np.arange(len(samples))[:, None] * 36
    numbers = {}
    for name, pred in predictions.items():
        joint = offset + (y[samples] - 1)*6 + pred[samples] - 1
        cm = np.bincount(joint.ravel(), minlength=len(samples)*36).reshape(-1,6,6)
        tp = np.diagonal(cm,axis1=1,axis2=2)
        truth, guessed = cm.sum(axis=2), cm.sum(axis=1)
        f1 = np.divide(2*tp, truth+guessed,out=np.zeros_like(tp,dtype=float),where=truth+guessed>0)
        numbers[name] = np.column_stack((f1.mean(1), tp.sum(1)/len(y),tp[:,3]/truth[:,3],tp[:,5]/truth[:,5]))
    return {f"{a}-{b}":{metric:np.quantile((numbers[a]-numbers[b])[:,i],[.025,.975]).tolist()
             for i,metric in enumerate(("fixed6_macro_f1","accuracy","recall_4","recall_6"))}
            for a,b in pairs}


def effects(group, pairs, calibration):
    def subset(m):
        return dict(macro=m["fixed6_macro_f1"], accuracy=m["accuracy"], recall4=m["recall"][3],
                    precision4=m["precision"][3],recall6=m["recall"][5],precision6=m["precision"][5])
    return {f"{a}-{b}": {k: v-subset(group[b][calibration])[k] for k,v in subset(group[a][calibration]).items()}
            for a,b in pairs}


def plot(h, reports):
    import matplotlib.pyplot as plt
    settings=[("Batch 1",[1]),("Batch 2",[2]),("Batches 3–5",[3,4,5]),
              ("Batch 6",[6]),("Batches 7–8",[7,8]),("Batch 9 · post hoc",[9])]
    fig,axes=plt.subplots(2,3,sharex=True,sharey=True,figsize=(11.8,7.1),layout="constrained")
    for ax,(label,batches) in zip(axes.flat,settings):
        sizes=[]
        for cls,color,marker in ((4,"#0072B2","o"),(6,"#D55E00","^")):
            xy=np.asarray([p for b in batches for p in h["pca_scores"][f"{b}-{cls}"]])
            sizes.append(len(xy))
            if len(xy):
                ax.scatter(xy[:,0],xy[:,1],s=13,alpha=.58,marker=marker,c=color,linewidths=0)
        ax.set_title(label,loc="left",fontsize=12,fontweight="bold")
        for xpos, label_, n, color in ((.03,"● Acetaldehyde",sizes[0],"#0072B2"),
                                       (.52,"▲ Toluene",sizes[1],"#D55E00")):
            ax.text(xpos,.04,f"{label_} n={n}",transform=ax.transAxes,fontsize=8,color=color,
                    bbox={"facecolor":"white","alpha":.9,"linewidth":0,"pad":2})
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
    fig.suptitle("Acetaldehyde and toluene across observed batches",fontsize=16,fontweight="bold")
    ratio=h["pca_variance_ratio"]
    fig.supxlabel(f"PC1 ({ratio[0]:.1%} of fitting variance)")
    fig.supylabel(f"PC2 ({ratio[1]:.1%} of fitting variance)")
    fig.savefig(reports/"acetaldehyde-toluene-pca.png",dpi=170,facecolor="white")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True,type=Path)
    ap.add_argument("--figure-dir",required=True,type=Path)
    ns=ap.parse_args()
    e=read(OUT/"development-evaluation.json")["groups"]
    hist=read(OUT/"data-audit.json")
    h=read(OUT/"post-hoc-mechanism.json")
    config=read(ROOT/"configs/r3/batch9.json")
    orig=read(INDEPENDENT/"evaluation.json")
    pairs=[("E2_holdout","E1"),("E4_holdout","E3"),("E3","E1"),
           ("E4_holdout","E2_holdout"),("E2_holdout","E0"),("E4_holdout","E0")]
    full_pairs=[("E2","E1"),("E4","E3"),("E3","E1"),("E4","E2"),("E2","E0"),("E4","E0")]
    split=read(OUT/"batch9-dev-split.json")
    raw=load_unit(ns.data_root,SUBDIR,"gas.batch9")
    assert raw.file_sha256==hist["batch_class_counts"]["9"]["sha256"]
    rows=as_rows(9,raw.features,raw.labels)
    hold=set(split["holdout_ids"])
    x,y=arrays([r for r in rows if r[0] in hold])
    cal=config["models"]["R6"]["calibration"]
    paths={"E0":ROOT/config["models"]["R6"]["checkpoint"],
           **{n:OUT/n/"checkpoint.npz" for n in ("E1","E3")},
           **{n:OUT/f"{n}-matched-step.npz" for n in ("E2_holdout","E4_holdout")}}
    predictions={}
    for n,path in paths.items():
        m=Model.load(path)
        m.meta["predict_calibration"]=cal
        predictions[n]=m.predict(x).argmax(1)+1
        verify=frozen.metrics(y,predictions[n])
        reference=e["batch9_dev_holdout_matched_steps"][n]["common_parent_calibration"]
        assert verify["confusion"]==reference["confusion"]
    high={}
    hold_rows=[r for r in rows if r[0] in hold]
    for n in ("E2_holdout","E4_holdout"):
        m=Model.load(OUT/n/"checkpoint.npz")
        p=m.predict(x)
        bad=(p.argmax(1)+1!=y)&(p.max(1)>=.8)
        high[n]=[{"id":hold_rows[i][0],"truth":int(y[i]),"predicted":int(p[i].argmax()+1),
                  "probability":float(p[i].max())} for i in np.flatnonzero(bad)]
    views={}
    for g,pick,calibration in [
        ("batch9_dev_holdout_matched_steps",pairs,"common_parent_calibration"),
        ("batch9_dev_holdout_unseen_by_split_arms",pairs,"native"),
        ("old_domain_audit",full_pairs+pairs,"native"),
        ("old_domain_audit_matched_steps",full_pairs+pairs,"common_parent_calibration"),
        ("batch9_train_seen_for_full_arms",full_pairs,"common_parent_calibration"),
    ]:
        views[g]=effects(e[g],list(dict.fromkeys(pick)),calibration)
    views["batch9_dev_holdout_matched_steps"]["paired_95_percentile_2000"] = paired_intervals(y,predictions,pairs)
    id_use={}
    for n in ("E1","E2","E3","E4","E2_holdout","E4_holdout"):
        f=read(OUT/n/"actual-fit-order.json")
        t=read(OUT/n/"training.json")
        labels={id_:label for id_,_,label in rows}
        new=[v for v in f["optimization_ids"] if v in labels]
        unique=list(set(new))
        id_use[n]={"b9_unique_per_class":count([labels[id_] for id_ in unique]),
            "b9_occurrences_per_class_per_epoch":count([labels[id_] for id_ in new]),
            "checkpoint_sha256":sha(OUT/n/"checkpoint.npz"),"actual_steps":t["final_steps"]}
    hold_group=e["batch9_dev_holdout_unseen_by_split_arms"]
    old_group=e["old_domain_audit"]
    thresholds=config["decision"]["min_true_support"]
    support={}
    for key,group in (("holdout",hold_group),("old_domain",old_group)):
        parent=group["E0"]["native"]
        support[key]={"r3_support_gaps":[i+1 for i,(a,b) in enumerate(zip(parent["actual_support"],thresholds)) if a<b],
            "development_guard_vs_E0":{n:{"class4_recall_delta":m["native"]["recall"][3]-parent["recall"][3],
            "class4_recall_5pp_gate": m["native"]["recall"][3]>=parent["recall"][3]-.05}
            for n,m in group.items() if n!="E0"}}
    old_seal=read(INDEPENDENT/"predictions.json")
    y9=arrays(rows)[1]
    toluene={}
    for arm,pred in old_seal["arms"].items():
        p=np.asarray(pred["probabilities"])[y9==6]
        ranks=(p>p[:,5:6]).sum(1)+1
        toluene[arm]={"median_true_class_rank":float(np.median(ranks)),"mean_true_class_score":float(p[:,5].mean()),
             "predicted_counts":count(p.argmax(1)+1),
             "high_confidence_wrong_toluene":int(((p.max(1)>=.8)&(p.argmax(1)!=5)).sum())}
    write(OUT/"paired-mechanism-review.json",{"evidence_classes":["POST_HOC_BATCH9_ANALYSIS","DEVELOPMENT_EVALUATION"],
        "paired_effects":views,"batch9_usage_by_arm":id_use,"holdout_high_confidence_errors":high,
        "frozen_toluene_score_ranks":toluene,"shadow_support_and_recall_gate":support,
        "original_independent_verdict":orig["verdict"],
        "candidate":{"arm":"E2_holdout","status":"RESEARCH_KEEP_ONLY","deployment":"WAIT",
            "reason":"Retrospective holdout score and paired-step CE strength with smaller old-domain recall loss; no new independent evidence.",
            "checkpoint_sha256":id_use["E2_holdout"]["checkpoint_sha256"]},
        "ci_design":"Paired row bootstrap stratified on observed class, seed 20261118; descriptive post-hoc dev intervals, n=120."})
    ns.figure_dir.mkdir(parents=True,exist_ok=True)
    plot(h,ns.figure_dir)


if __name__=="__main__":
    main()
