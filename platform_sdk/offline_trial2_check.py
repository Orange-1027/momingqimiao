"""Run the final SDK 1.0.4 archive in a local chunked-upload host stub."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

from offline_smoke import (PACKAGES, BASE_RUN, RUN_LIMITS, Model, read_dataset, round_trip,
                           initial_artifact, predict_consistency, validation_matching,
                           docker_image_identity, execute, count_rows, expected_r17_tokens)
import numpy as np


def plan(action):
    def reply(payload):
        assert not isinstance(payload["evidence"], str)
        evidence = payload["evidence"]
        drift = "LABEL_SHIFT" if "LABEL_SHIFT" in payload["allowed_drift_types"] else "INSUFFICIENT_EVIDENCE"
        ids = ["labels", "support"] if drift == "LABEL_SHIFT" else ["support"]
        assert all(k in evidence for k in ids)
        return json.dumps({"drift_type":drift,"evidence_ids":ids,"action":action,
            "reason":"本地 UTF-8 协议夹具证据", "comparisons":{"TRAIN":"进行公开候选比较","WAIT":"保留当前父产物"}},
            ensure_ascii=False)
    return reply


def balanced_for(candidate, parent, reference, destination):
    """Synthetic labels from the learned candidate; verifies a reachable guard."""
    model, rival = Model.load(candidate), Model.load(parent)
    rows = [json.loads(line) for line in reference.read_text(encoding="utf-8").splitlines() if line.strip()]
    view = read_dataset(reference,"classification",model.meta["classes"],model.meta["paths"])
    pred = model.predict(view["x"]).argmax(1)
    previous = rival.predict(view["x"]).argmax(1)
    with destination.open("x",encoding="utf-8") as f:
        for cl in range(6):
            ix = np.flatnonzero(pred==cl).tolist()
            assert ix, (cl,np.bincount(pred,minlength=6).tolist())
            ix.sort(key=lambda i: previous[i]==cl)
            for k in range(24):
                row=rows[ix[k%len(ix)]]
                f.write(json.dumps({"id":f"synthetic-gate-{cl}-{k}","inputs":row["inputs"],
                    "answer":model.meta["classes"][cl]},ensure_ascii=False)+"\n")
    return destination


def subset(source, target, n):
    with source.open(encoding="utf-8") as src, target.open("x",encoding="utf-8") as dst:
        for _,row in zip(range(n),(v for v in src if v.strip())):
            dst.write(row)
    return target


def check(image, root, dataset, baseline, log_dir):
    package=baseline/PACKAGES[dataset]
    valid, train=[package/"public"/f"{n}.jsonl" for n in ("validation","train")]
    parent0, assets=initial_artifact(package,root,dataset)
    checkpoint0=assets[parent0][0]
    history, state, rows=[], (None,""), []
    # R17 layered gate: the evidence-adequacy layer needs the real per-regime /
    # per-stage support, so the fixture uses the full official public projection
    # for every dataset instead of the old 128-row B/C subset (that subset cannot
    # support a regime-level claim and would now be INSUFFICIENT_EVIDENCE).
    val = valid
    segments=[train,train,train,train]
    if dataset=="A":
        all_rows=train.read_text(encoding="utf-8").splitlines(keepends=True)
        left,right=root/"increment-a.jsonl",root/"increment-b.jsonl"
        left.write_text("".join(all_rows[:220]),encoding="utf-8")
        right.write_text("".join(all_rows[220:]),encoding="utf-8")
        segments=[left,right,train,train]

    def run(n,parent,x,projection,analysis,reply,expected,*,train=True,wall=None,retain=True,ack=True):
        nonlocal state
        stage=root/f"round-{n}"
        stage.mkdir()
        value,state=round_trip(image,dataset,n,512,projection,x,stage,parent,assets,history,state,
            reply,expected,None,log_dir/f"{dataset}-{n:02}.jsonl",score_via_prediction=True,
            strategy_reply=analysis,should_train=train,trial2=True,wall_seconds=wall,save_state=retain,accept_ack=ack)
        rows.append(value)
        (log_dir/f"{dataset}-{n:02}-round.json").write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
        if train:
            # R17 contract: the selection request follows the shared adaptive
            # budget instead of the frozen 256-token soft cap.
            assert value["model_request_options"]["selection"]["max_tokens"] == expected_r17_tokens(
                512, "decision", "offline-stub")
            assert value["model_request_options"]["selection"]["response_format_present"] is False
        return value

    first=run(1,parent0,segments[0],val,lambda _:"reasoning_only",'',parent0,train=False)
    assert first["training_decision"]["origin"]=="rules_fallback"
    second=run(2,parent0,segments[1],val,plan("TRAIN"),"reasoning_only",parent0)
    assert not second["candidate_artifact_id"] is None and second["parse_error"]=="output_truncated"
    assert second["lineage"]["candidate"]["optimizer_sha256"] != second["lineage"]["parent"]["optimizer_sha256"]
    if dataset=="A":
        assert second["history"]["training_fit"]["n_merged"]==count_rows(train)
        assert second["history"]["training_fit"]["n_history"]==count_rows(segments[0])
    seed_candidate=assets[second["candidate_artifact_id"]][0]
    if dataset=="A":
        # The initial public validation contains no candidate predictions of
        # acetaldehyde. Include public training inputs in this synthetic gate
        # fixture to exercise the full-support protocol branch.
        reference = root/"synthetic-promote-features.jsonl"
        with reference.open("x",encoding="utf-8") as f:
            for split,path in (("train",train),("validation",valid)):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row=json.loads(line)
                        row["id"]=split+"-"+row["id"]
                        f.write(json.dumps(row,ensure_ascii=False)+"\n")
        gate_val=balanced_for(seed_candidate,checkpoint0,reference,root/"synthetic-promote.jsonl")
    else:
        gate_val=validation_matching(seed_candidate,val,root/"synthetic-promote.jsonl",rival=checkpoint0)
    promoted=f"local-{dataset}-candidate-3"
    third=run(3,parent0,segments[2],gate_val,plan("TRAIN"),'{"action":"PROMOTE"}',promoted)
    assert third["deterministic_guard_passed"] and third["acknowledged"]
    if dataset=="A":
        assert third["gas_key_class_risk"]["passed"]
        assert third["history"]["merge"]["dedupe"]["duplicate_id"]==count_rows(train)
    pivot=assets[promoted][0]
    rollback_val=validation_matching(checkpoint0,val,root/"synthetic-rollback.jsonl",rival=pivot)
    fourth=run(4,promoted,segments[3],rollback_val,plan("TRAIN"),'{"action":"ROLLBACK"}',parent0)
    assert fourth["lineage"]["inheritance"]["status"]=="MATCH"
    for k in ("checkpoint_sha256","optimizer_sha256","steps"):
        assert fourth["lineage"]["parent"][k]==third["lineage"]["expected_next_parent"][k]
        assert fourth["lineage"]["expected_next_parent"][k]==first["lineage"]["parent"][k]
    fifth=run(5,parent0,train,val,plan("TRAIN"),'',parent0,train=False,wall=1)
    assert fifth["training_decision"]["origin"]=="deterministic_safety_fallback"
    if dataset=="A":
        # Cover 1.0.4 hosts that return checkpoint IDs without a usable commit.
        history[-1]={"id":history[-1]["id"]}
        sixth=run(6,parent0,train,val,None,'',parent0,train=False,retain=False)
        assert sixth["acknowledged"] and sixth["frames"]==["history_request","model_request","round_complete"]
    chosen,receipt=assets[parent0]
    _, consistency=predict_consistency(image,dataset,chosen,val,parent0,receipt["artifact"],limit=12)
    assert consistency["passed"]
    return {"rounds":len(rows),"wait_fallback":True,"train":True,"host_score":True,"keep":True,
            "promote":True,"rollback":True,"adam_inheritance":True,"budget_wait":True,"prediction":consistency,
            "parent_checkpoint_sha256":first["lineage"]["parent"]["checkpoint_sha256"],
            "metric_policy":third["primary_metric"],"a_history_checks":dataset=="A",
            "fixture_labels_scope":"Public baseline inputs, synthetic labels for controlled selection/rollback only"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",required=True,type=Path)
    parser.add_argument("--image",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    descriptor,=execute([args.image,"describe"])
    assert descriptor["sdk_version"]=="1.0.4" and descriptor["model_access"]=="host_gateway_rpc"
    with tempfile.TemporaryDirectory(prefix="trial2-offline-") as tmp, ThreadPoolExecutor(max_workers=3) as pool:
        futures={}
        for dataset in "ABC":
            root=Path(tmp)/dataset
            log=args.output/dataset
            log.mkdir()
            futures[dataset]=pool.submit(check,args.image,root,dataset,args.baseline.resolve(),log)
        tasks={dataset:job.result() for dataset,job in futures.items()}
    report={"status":"PASS","evidence_class":"OFFLINE_HOST_STUB_CHUNKED_V1","sdk":descriptor,
            "image":docker_image_identity(args.image),"limits":RUN_LIMITS,"docker_command":BASE_RUN,
            "real_gateway_calls":0,"official_trial":False,"tasks":tasks}
    (args.output/"acceptance.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))


if __name__=="__main__":
    main()
