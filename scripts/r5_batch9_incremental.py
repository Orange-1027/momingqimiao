"""Offline gas R5 study. The raw loader allowlists only batches 1 through 9."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / v) for v in ("platform_sdk", "platform_sdk/sdk", "src")]
import numpy as np
import psutil
from baselines import history, train
from baselines.data import read_dataset
from baselines.model import Model
from lineage import optimizer_sha256
import r3_history_guard as guard
import r3_batch9 as frozen
from zhixun_engine.tasks.gas.dataset import load_unit

HIST = ROOT / "outputs/experiments/d5r13/gas-perf/runs"
R6 = HIST / "r13-gas-R6-boundary-hard"
INDEPENDENT = ROOT / "outputs/experiments/batch9-independent-20261118"
FREEZE = "b8e2afbce6de1160c9661f03f260dabae3f1e7858a00ec3271d844a9070c43ee"
OUT = ROOT / "outputs/experiments/r5-batch9-incremental"
SUBDIR = "gas+sensor+array+drift+dataset/Dataset"
CAMPAIGN = "A_SIMULATED_R5_LOCAL_RECONSTRUCTION"
SEED = "R5-B9-holdout-20261118"
LABELS = [1, 2, 3, 4, 5, 6]
RECIPE = "r6_boundary_hard"
MIN_GAP = 0.25
HIGH_CONFIDENCE = 0.8


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count(y):
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=7)[1:].tolist()


def sample_digest(row):
    return history.row_digest(row[2] - 1, row[1])


def as_rows(unit, x, y):
    return [(f"gas.batch{unit}#row{i:05}", x_i, int(y_i)) for i, (x_i, y_i) in enumerate(zip(x, y))]


def produce_jsonl(path, rows, classes):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for id_, x, y in rows:
            f.write(json.dumps({"id": id_, "inputs": {"features": list(x)}, "answer": classes[y - 1]},
                               separators=(",", ":"), allow_nan=False) + "\n")


def arrays(rows):
    return np.asarray([r[1] for r in rows]), np.asarray([r[2] for r in rows], dtype=np.int64)


def audit(raw, raw_sha, baseline, artifacts, init, old, released):
    baseline_hist = {}
    indices = {sample_digest(r): r[0] for rows in raw.values() for r in rows}
    for split in ("train", "validation"):
        path = baseline / "public" / f"{split}.jsonl"
        p = read_dataset(path, "classification", artifacts["class_order"], artifacts["feature_paths"])
        matched = [indices.get(history.row_digest(int(y), x)) for x, y in zip(p["x"], p["y"])]
        baseline_hist[split] = {"counts": count(p["y"] + 1), "file_sha256": sha(path),
            "rows": len(matched), "matched_raw_batches": dict(Counter(id_.split("#")[0] if id_ else "unmatched" for id_ in matched))}
    baseline_hist["initial_checkpoint"] = {"sha256": sha(baseline / "checkpoint.npz"),
        "steps": Model.load(baseline / "checkpoint.npz").meta["steps"]}
    assert baseline_hist["initial_checkpoint"]["sha256"] == read(R6 / "result.json")["initial_arm_sha256"]
    trials = {}
    for name in ("r13-gas-R6-boundary-hard", "r13-gas-A0-control-S1"):
        run = HIST / name
        ledger = read(run / "result.json")
        table = {}
        for id_, candidate in ledger["candidates"].items():
            manifest_path = run / "work/fit_manifests" / f"{id_}.json"
            manifest = read(manifest_path)
            authorized = init + [r for event in manifest["eligible_event_ids"] for r in released[event]]
            assert len(authorized) == manifest["total_rows"]
            assert hashlib.sha256(json.dumps([r[0] for r in authorized], ensure_ascii=False,
                separators=(",", ":")).encode()).hexdigest() == manifest["sample_ids_sha256"]
            replay = run / "candidates" / id_
            y = np.load(replay / "fit_y.npy", allow_pickle=False)
            x = np.load(replay / "fit_x.npy", allow_pickle=False)
            worker = read(replay / "worker_report.json")
            assert set(np.unique(y)) <= set(range(6)) and len(x) == len(y) == len(authorized)
            authorized_digests = {sample_digest(r) for r in authorized}
            sampled = [history.row_digest(int(label), row) for row, label in zip(x, y)]
            assert set(sampled) <= authorized_digests
            unique = [len({d for d, c in zip(sampled, y) if c == i}) for i in range(6)]
            counts = count(y + 1)
            w = worker["class_weights"]
            table[id_] = {"manifest_sha256": sha(manifest_path), "worker_fit_x_sha256": sha(replay / "fit_x.npy"),
                "worker_fit_y_sha256": sha(replay / "fit_y.npy"), "base_counts": count([r[2] for r in authorized]),
                "weighted_fit_occurrences_per_epoch": counts, "unique_sample_contents_selected": unique,
                "repeat_occurrences": [a - b for a, b in zip(counts, unique)],
                "class_loss_weights": w, "nominal_loss_mass_share": (np.asarray(counts)*w / np.dot(counts,w)).tolist(),
                "gate": candidate["gate_decision"], "report": worker}
        trials[name] = {"candidates": table, "promotions": ledger["promotions"],
                        "effective_recall": [{"batch": e["unit_id"], "checkpoint": e["E2_model_sha256"],
                            "recall": [e["E2_metrics"]["classes"][str(c)]["recall"] for c in LABELS]}
                            for e in ledger["per_event"]]}
    fair = ROOT / "outputs/experiments/r2b-20261118/replay/fair-arms-results.json"
    h1 = read(fair)["arms"]["H1"]
    all_rows = [r for rows in raw.values() for r in rows]
    signatures = Counter(sample_digest(r) for r in all_rows)
    feature_labels = {}
    for _, x, y in all_rows:
        feature_labels.setdefault(history.row_digest(0, x), set()).add(y)
    batch_rows = {}
    for b, rows in raw.items():
        y = [r[2] for r in rows]
        batch_rows[b] = {"rows": len(y), "counts": count(y), "share": (np.asarray(count(y))/len(y)).tolist(),
            "sha256": raw_sha[b], "within_batch_duplicate_content": len(rows) - len({sample_digest(r) for r in rows})}
    return {"evidence_class": "HISTORICAL_DEV_REPLAY", "batch_class_counts": batch_rows,
            "first_raw_batch": {c: next(b for b, rows in raw.items() if any(r[2] == c for r in rows)) for c in LABELS},
            "official_baseline": baseline_hist,
            "raw_cross_id_duplicate_rows": sum(n-1 for n in signatures.values()),
            "raw_identical_features_with_different_labels": sum(len(v)>1 for v in feature_labels.values()),
            "init_fit_by_batch": {str(b): count([r[2] for r in init if r[0].startswith(f"gas.batch{b}#")]) for b in (1,2)},
            "old_domain_validation_counts": count([r[2] for r in old]),
            "eligibility": {"1/2": "init_fit sectors only, at genesis; old_domain_audit stays validation",
                **{str(i): f"release after dev event {i-2}" for i in range(3,9)},
                "9": "released for R5 after original Batch9 independent prediction and score"},
            "historical_candidate_support": trials, "H1_fair_arms_evidence_sha256": sha(fair),
            "H1_historical_candidates": h1["candidates"], "H1_final_incumbent": h1["final_incumbent"]}


def summary(y, probabilities):
    p = probabilities.argmax(axis=1) + 1
    m = frozen.metrics(y, p)
    m["class4_to_class6"] = int(np.sum((y==4)&(p==6)))
    m["class6_to_class4"] = int(np.sum((y==6)&(p==4)))
    m["high_confidence_errors_p_ge_0_8"] = int(np.sum((p!=y)&(probabilities.max(axis=1)>=HIGH_CONFIDENCE)))
    return m


def posthoc(raw, model, calibration):
    x, y = arrays(raw[9])
    logits = model.forward(model.normalized(x))[1]
    p0 = model.predict(x)
    model.meta["predict_calibration"] = calibration
    p1 = model.predict(x)
    extra = deepcopy(calibration)
    extra["boost"][5] /= calibration["extra_boost"]["6"]
    model.meta["predict_calibration"] = extra
    p2 = model.predict(x)
    model.meta["predict_calibration"] = calibration
    sealed = read(INDEPENDENT / "predictions.json")
    np.testing.assert_allclose(p1, sealed["arms"]["R6"]["probabilities"], rtol=0, atol=1e-13)
    pre, post = p0.argmax(1)+1, p1.argmax(1)+1
    sel = (y==4)&(post==6)
    shift = np.log(calibration["boost"])
    pre_gap = logits[:,3]-logits[:,5]
    post_gap = pre_gap+shift[3]-shift[5]
    rows = [{"id": sealed["ids"][i], "before_class": int(pre[i]), "after_class": int(post[i]),
             "before_probabilities": p0[i].tolist(), "after_probabilities": p1[i].tolist(),
             "before_logits": logits[i].tolist(), "after_equivalent_logits": (logits[i]+shift).tolist(),
             "class4_minus_6_before": float(pre_gap[i]), "class4_minus_6_after": float(post_gap[i]),
             "true_rank_before": int(1+np.sum(p0[i]>p0[i,3])),
             "true_rank_after": int(1+np.sum(p1[i]>p1[i,3])),
             "prediction_confidence_before": float(p0[i].max()), "prediction_confidence_after": float(p1[i].max())}
            for i in np.flatnonzero(sel)]
    normalized = {b: model.normalized(arrays(rs)[0]) for b,rs in raw.items()}
    labels = {b: arrays(rs)[1] for b,rs in raw.items()}
    clouds = {(b,c): normalized[b][labels[b]==c] for b in raw for c in (4,6)}
    geometry = {}
    for (b,c), values in clouds.items():
        z0, z9, other = clouds[1,c], clouds[9,c], clouds[b,10-c]
        if not len(values):
            geometry[f"batch{b}_class{c}"] = {"n":0}
            continue
        cov = np.cov(values, rowvar=False) if len(values)>1 else None
        center = values.mean(0)
        geometry[f"batch{b}_class{c}"] = {"n":len(values), "covariance_trace": float(np.trace(cov)) if cov is not None else None,
            "centroid_shift_from_B1": float(np.linalg.norm(center-z0.mean(0))) if len(z0) else None,
            "centroid_shift_from_B9": float(np.linalg.norm(center-z9.mean(0))),
            "covariance_frobenius_shift_from_B9": float(np.linalg.norm(cov-np.cov(z9,rowvar=False))) if cov is not None else None,
            "same_batch_interclass_centroid_distance": float(np.linalg.norm(center-other.mean(0))) if len(other) else None}
    distances = {}
    for k, idx in {"4_to_6":sel, "4_correct":(y==4)&(post==4), "4_other_error":(y==4)&(post!=4)&(post!=6)}.items():
        v = normalized[9][idx]
        d6 = np.linalg.norm(v-clouds[9,6].mean(0), axis=1)
        # Leave each class-4 row out when computing its own centroid distance.
        d4 = np.linalg.norm(v-clouds[9,4].mean(0),axis=1)*len(clouds[9,4])/(len(clouds[9,4])-1)
        distances[k] = {"n":len(v),"median_distance_to_B9_toluene":float(np.median(d6)),
            "median_leave_one_out_distance_to_B9_acetaldehyde":float(np.median(d4)),
            "n_closer_to_toluene":int(np.sum(d6<d4))}
    matrix = np.concatenate([clouds[b,c] for b in range(1,9) for c in (4,6)])
    center = matrix.mean(0)
    _, spectrum, axes = np.linalg.svd(matrix-center, full_matrices=False)
    pc = {f"{b}-{c}":((cloud-center)@axes[:2].T).tolist() for (b,c),cloud in clouds.items()}
    return {"evidence_class":"POST_HOC_BATCH9_ANALYSIS", "pre":summary(y,p0), "frozen":summary(y,p1),
        "counterfactual_without_extra_1_5_toluene_boost":summary(y,p2), "boost":calibration,
        "pre_class_counts_among_43":count(pre[sel]),"pre_wrong_and_post_wrong_among_43":int(np.sum(sel&(pre!=4))),
        "acetaldehyde_wrong_before_and_after_all":int(np.sum((y==4)&(pre!=4)&(post!=4))),
        "acetaldehyde_newly_wrong_after_count":int(np.sum((y==4)&(pre==4)&(post!=4))),
        "small_abs_4_6_score_gap_threshold":MIN_GAP,"small_gap_before_among_43":int(np.sum(sel&(abs(pre_gap)<=MIN_GAP))),
        "small_gap_after_among_43":int(np.sum(sel&(abs(post_gap)<=MIN_GAP))),"errors_4_to_6":rows,
        "geometry_parent_standardization_and_clip":geometry,"batch9_class4_subgroups":distances,
        "pca_fit":"parent-normalized, clip ±10, classes 4/6 from B1–8, centered SVD",
        "pca_variance_ratio":(spectrum[:2]**2/(spectrum**2).sum()).tolist(),"pca_scores":pc}


def local_plan(parent, classes, profile, root, rows, validation, round_, prior=None):
    root.mkdir()
    projection = root / "public-train.jsonl"
    produce_jsonl(projection, rows, classes)
    state, records = prior if prior else (root/"empty", [])
    rnd = SimpleNamespace(frame={"run_id":CAMPAIGN}, dataset_key="A", round_index=round_,
        data=SimpleNamespace(train_path=projection, validation_path=validation),
        parent=SimpleNamespace(path=lambda name: (_ for _ in ()).throw(FileNotFoundError(name))))
    block = {"artifact_id":"R6-Batch8-frozen", "checkpoint_sha256":parent["original_sha256"],
             "steps":parent["steps"],"optimizer_sha256":parent["optimizer_sha256"]}
    plan, status = guard.prepare(rnd,state=state,root=root,parent=block,parent_model=parent["model"],
        records=records,config=history.pool_config(profile),mode="incremental")
    write(root/"guard.json",status)
    if plan is None: raise RuntimeError(status)
    state = root/"local-state"
    history.save_pool(state, plan["pool"], plan["pool"].record)
    (state/guard.REGISTRY).write_bytes(plan["registry"])
    commit = guard.commitment(plan,rnd,selected_parent=block,previous_parent=block,
        candidate_id=None,outcome={"action":"LOCAL_AUTHORIZED_IMPORT"},snapshot=None)
    write(root/"local-commit.json",{"source":"offline evidence reconstruction, no host ACK",
                                  "projection_sha256":sha(projection),"history_commit":commit})
    record={"id":f"local-authorization-{round_}","selected_artifact_id":block["artifact_id"],
            "configuration":{guard.COMMIT_KEY:commit}}
    return plan,(state, records+[record])


def train_arm(name, plan, profile_path, validation, parent, recipe, snapshot_steps=None):
    path = OUT/name
    gradient, sampled = [], []
    p = psutil.Process()
    clocks=(time.perf_counter(),time.process_time(),p.memory_info().rss)
    original = train.boundary_hard_fit_indices
    def record_sample(*args):
        idx, evidence = original(*args)
        sampled.extend(idx)
        return idx,evidence
    method = Model.fit_recipe if recipe else Model.fit
    source,start=inspect.getsourcelines(method)
    norm_line=next(start+i for i,l in enumerate(source) if 'if not math.isfinite(norm)' in l)
    end_line=next(start+i for i,l in enumerate(source) if 'if not all(np.all(np.isfinite(p))' in l)
    def trace(frame,event,_):
        if event=="call":
            return trace if frame.f_code is method.__code__ else None
        if event=="line" and frame.f_lineno==norm_line:
            gradient.append(float(frame.f_locals["norm"]))
        if event=="line" and frame.f_lineno==end_line and snapshot_steps is not None:
            m=frame.f_locals["self"]
            if m.meta["steps"]==snapshot_steps:
                m.save(OUT/f"{name}-matched-step.npz")
        return trace
    try:
        with patch.object(train,"boundary_hard_fit_indices",record_sample):
            sys.settrace(trace)
            opt={"recipe_id":RECIPE} if recipe else {"epochs":5,"learning_rate":.003}
            result=train.train_run(str(profile_path),None,validation,path,resume=parent["bridge"],
                stage_id=f"R5-{name}",canonical_history=plan,**opt)
    finally:
        sys.settrace(None)
    assert len(gradient)==result["final_steps"]-parent["steps"]
    child=Model.load(path/"checkpoint.npz")
    assert result["initial_steps"]==parent["steps"] and result["parent_checkpoint_sha256"]=="sha256:"+sha(parent["bridge"])
    assert np.array_equal(child.mean,parent["model"].mean) and np.array_equal(child.scale,parent["model"].scale)
    pool=plan["pool"]
    assert result["history_fit"]["n_merged"]==len(pool)
    ids=pool.ids_list()
    selected=sampled if recipe else list(range(len(pool)))
    assert len(selected)==len(ids)
    yi=pool.y[selected]
    per_class=[len({ids[i] for i in selected if pool.y[i]==c}) for c in range(6)]
    write(path/"actual-fit-order.json",{"canonical_ids":ids,"optimization_ids":[ids[i] for i in selected],
        "class_counts_before": count(pool.y+1),"occurrences_per_epoch":count(yi+1),"unique_ids_selected":per_class})
    write(path/"instrumentation.json",{"wall_seconds_instrumented":time.perf_counter()-clocks[0],
        "cpu_seconds_instrumented":time.process_time()-clocks[1],"rss_before_bytes":clocks[2],
        "rss_end_bytes":p.memory_info().rss,"process_peak_wset_bytes":getattr(p.memory_info(),"peak_wset",None),
        "pre_clip_gradient_l2_by_update":gradient, "gradient_clip_count":sum(g>5 for g in gradient),
        "gradient_quantiles_0_50_95_100":np.quantile(gradient,[0,.5,.95,1]).tolist(),
        "loaded_parent_adam_sha256":parent["optimizer_sha256"],"child_adam_sha256":optimizer_sha256(child),
        "parent_original_checkpoint_sha256":parent["original_sha256"],"checkpoint_sha256":sha(path/"checkpoint.npz"),
        "mean_and_scale_byte_equal":True,"matched_steps_checkpoint":snapshot_steps})
    return child


def dev_metrics(models, group, cal):
    x,y=arrays(group)
    output={}
    for n,m in models.items():
        native=m.meta.get("predict_calibration")
        native_metrics=summary(y,m.predict(x))
        m.meta["predict_calibration"]=cal
        shared=summary(y,m.predict(x))
        m.meta["predict_calibration"]=native
        output[n]={"native":native_metrics,"common_parent_calibration":shared}
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True,type=Path)
    ap.add_argument("--official-a",required=True,type=Path)
    args=ap.parse_args()
    config=frozen.load_freeze(FREEZE)
    evidence=read(INDEPENDENT/"evidence-manifest.json")
    for name,h in evidence["artifact_sha256"].items(): assert sha(INDEPENDENT/name)==h
    assert read(INDEPENDENT/"evaluation.json")["verdict"]=="FAIL"
    OUT.mkdir()
    write(OUT/"experiment-contract.json",{"scope":"BATCH9_INCREMENTAL_TRAINING / DEVELOPMENT_EVALUATION",
        "previous_scope":"BATCH9_ORIGINAL_INDEPENDENT_FAIL","future_scope":"FUTURE_BATCH10_INDEPENDENT_TEST",
        "batches_read":list(range(1,10)), "epochs":5,"learning_rate":.003,"batch_size":128,"seed":42,
        "primary_exposure_budget":"5 full epochs; data changes requested updates",
        "sensitivity":"evaluate both incremental variants also at exact historical-only update count under shared parent calibration",
        "development_holdout_policy":"For each class retain ceil(25%) of content groups sorted by SHA256(seed|content hash); group members move together",
        "holdout_seed":SEED, "small_logit_gap":MIN_GAP,"high_confidence":HIGH_CONFIDENCE,
        "history_source":"reconstruct all 8 eligible early batches with R4 local guard, reserve old-domain audit; no pruning",
        "base_scope":"A_SIMULATED; no real host ACK, Gateway, deployment, or Batch10 access",
        "frozen_preregistration_sha256":FREEZE,"original_evaluation_sha256":sha(INDEPENDENT/"evaluation.json"),
        "driver_sha256":sha(Path(__file__)), "r4_history_guard_sha256":sha(ROOT/"platform_sdk/r3_history_guard.py")})
    raw, raw_sha = {}, {}
    for b in range(1,10):
        u=load_unit(args.data_root,SUBDIR,f"gas.batch{b}")
        raw[b]=as_rows(b,u.features,u.labels)
        raw_sha[b]=u.file_sha256
    assert raw_sha[9]==evidence["source_sha256"]
    lookup={r[0]:r for rows in raw.values() for r in rows}
    def check(id_,x,y):
        row=lookup[id_]
        assert row[2]==y and np.array_equal(row[1],x)
        return row
    original=read(R6/"work/init_fit.json")
    init,old=([check(r["sample_id"],r["features"],r["label"]) for r in original[k]]
              for k in ("init_fit","old_domain_audit"))
    released={}
    for i in range(1,7):
        event=f"gas-mlp-dev-{i:02}"
        release=read(R6/"work/released"/(event+".json"))
        assert release["training_use"]=="allowed_after_round_rule" and release["fit_eligible_from_round"]==i
        released[event]=[check(*r) for r in zip(release["sample_ids"],release["features"],release["labels"])]
        assert released[event]==raw[i+2]
    audit_result=audit(raw,raw_sha,args.official_a,config,init,old,released)
    write(OUT/"data-audit.json",audit_result)
    print("Historical audit written",flush=True)
    spec=config["models"]["R6"]; path=ROOT/spec["checkpoint"]; model=Model.load(path)
    cal=spec["calibration"]
    assert spec["steps"]==model.meta["steps"]==415 and model.meta.get("predict_calibration") is None
    assert sha(path)=="4b5ae595c9757f23bd3ea790b27d0c8f6cb751f2ffa7ba864b455a9e8dcf72dd"
    write(OUT/"post-hoc-mechanism.json",posthoc(raw,model,cal))
    print("Frozen post-hoc mechanism analysis written",flush=True)
    classes=config["class_order"]
    val=OUT/"old-domain-validation.jsonl"
    produce_jsonl(val,old,classes)
    base_profile=ROOT/"platform_sdk/baselines/configs/A.json"
    profile=read(base_profile)
    profile["history_replay"].update(max_samples=10500,
        caps_note="R5 local-only max_samples=10500 preserves the complete authorized frontier; state-byte and per-class caps unchanged")
    profile_path=OUT/"local-profile-A.json"
    write(profile_path,profile)
    assert profile["training_recipes"]==read(base_profile)["training_recipes"]
    bridge=OUT/"parent-calibration-bound.npz"
    model.save(bridge)
    reloaded=Model.load(bridge)
    original_model=Model.load(path)
    assert all(np.array_equal(reloaded.params[k],original_model.params[k]) for k in model.params)
    assert np.array_equal(reloaded.mean,original_model.mean) and np.array_equal(reloaded.scale,original_model.scale)
    assert optimizer_sha256(reloaded)==optimizer_sha256(original_model)
    parent={"model":model,"bridge":bridge,"steps":415,"optimizer_sha256":optimizer_sha256(model),
            "original_sha256":sha(path)}
    write(OUT/"parent-lineage.json",{"original_checkpoint":str(path.relative_to(ROOT)),"original_sha256":sha(path),
        "calibration_bound_checkpoint_sha256":sha(bridge),"calibration":cal,"weights_adam_steps_normalization_identical":True,
        "steps":415,"optimizer_sha256":parent["optimizer_sha256"],"reason":"Bind frozen research-side calibration in SDK metadata exactly once"})
    prior=None
    for i,(event,rows) in enumerate(released.items(),1):
        historical,prior=local_plan(parent,classes,profile,OUT/f"frontier-{i}",(init if i==1 else [])+rows,val,i,prior)
    assert len(historical["pool"])==sum(len(v) for v in released.values())+len(init)
    # Keep exact-content groups together and screen cross-batch matches before labeling any row held out.
    earlier={sample_digest(r) for b in range(1,9) for r in raw[b]}
    groups={}
    for r in raw[9]: groups.setdefault(sample_digest(r),[]).append(r)
    held=set()
    for cls in LABELS:
        options=[h for h,rows in groups.items() if rows[0][2]==cls and h not in earlier]
        ranked=sorted(options,key=lambda h:hashlib.sha256(f"{SEED}|{h}".encode()).hexdigest())
        held.update(ranked[:math.ceil(.25*len(ranked))])
    fit9=[r for r in raw[9] if sample_digest(r) not in held]
    hold9=[r for r in raw[9] if sample_digest(r) in held]
    assert {sample_digest(r) for r in fit9}.isdisjoint(sample_digest(r) for r in hold9)
    assert {sample_digest(r) for r in hold9}.isdisjoint(earlier)
    write(OUT/"batch9-dev-split.json",{"fit_ids":[r[0] for r in fit9],"holdout_ids":[r[0] for r in hold9],
        "fit_counts":count([r[2] for r in fit9]),"holdout_counts":count([r[2] for r in hold9]),
        "cross_historical_duplicate_batch9_content_groups":len(set(groups)&earlier)})
    full,_=local_plan(parent,classes,profile,OUT/"frontier-7-full",raw[9],val,7,prior)
    partial,_=local_plan(parent,classes,profile,OUT/"frontier-7-holdout",fit9,val,7,prior)
    assert len(full["pool"])>=len(historical["pool"]) and len(partial["pool"])<len(full["pool"])
    floor_steps=415+5*math.ceil(len(historical["pool"])/128)
    models={"E0":model}
    for n,plan,recipe in (("E1",historical,False),("E2",full,False),("E3",historical,True),
                          ("E4",full,True),("E2_holdout",partial,False),("E4_holdout",partial,True)):
        models[n]=train_arm(n,plan,profile_path,val,parent,recipe,
                            floor_steps if plan is not historical else None)
        print(n,"complete",flush=True)
    groups={"batch9_train_seen_for_full_arms":raw[9],"old_domain_audit":old,
            **{f"batch{b}_historical":raw[b] for b in range(3,9)}}
    fit_evaluations={g:dev_metrics(models,rs,cal) for g,rs in groups.items()}
    hold_models={n:models[n] for n in ("E0","E1","E3","E2_holdout","E4_holdout")}
    fit_evaluations["batch9_dev_holdout_unseen_by_split_arms"]=dev_metrics(hold_models,hold9,cal)
    matched={n:Model.load(OUT/f"{n}-matched-step.npz") for n in ("E2","E4","E2_holdout","E4_holdout")}
    assert all(m.meta["steps"]==floor_steps for m in matched.values())
    fit_evaluations["batch9_dev_holdout_matched_steps"] = dev_metrics(
        {**{n:models[n] for n in ("E0","E1","E3")}, **{n:matched[n] for n in ("E2_holdout","E4_holdout")}},hold9,cal)
    fit_evaluations["old_domain_audit_matched_steps"] = dev_metrics({**{n:models[n] for n in ("E0","E1","E3")},**matched},old,cal)
    write(OUT/"development-evaluation.json",{"evidence_class":"DEVELOPMENT_EVALUATION","groups":fit_evaluations,
        "matched_snapshot_warning":"mid-epoch inference-only, before native recipe calibration; compare only common-calibration column",
        "exact_matched_steps_after":floor_steps})
    assert sha(INDEPENDENT/"evaluation.json")==evidence["artifact_sha256"]["evaluation.json"]
    assert sha(path)==parent["original_sha256"]
    print("R5 study complete",flush=True)


if __name__=="__main__":
    main()
