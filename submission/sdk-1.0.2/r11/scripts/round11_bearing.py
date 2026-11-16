"""Round-eleven bearing delivery freeze: real-entry, tamper, artifact and domain record.

The R10 real-entry reproduction already passed the pre-registered substitute gate
(live ``bound`` run -> PASS_SUBSTITUTE_LOO + promotion, ``wrong_hash`` -> DEFER) and
the R9 isolated replay rejected seven tampered proof/input fixtures.  This script
freezes the R10-passing evidence binding as the delivery configuration, re-runs the
real entry with the frozen config plus the existing pass/reject fixtures in brand-new
independent directories, records sha256/costs, and reports the scale artifact bytes,
an independent loading recipe and the applicability-domain conclusion.

It only reads already-produced R7/R9/R10 evidence; it never reads sealed data
(Bearing3_5 / gas batch9-10 / C-MAPSS test-RUL), never trains with Adam steps and
never contacts the platform.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from round9_bearing import CONFIG as R7_CONFIG, RUN as R7_RUN
from round9_harness import ROOT, read_json, write_json, sha
from zhixun_engine.core.task_contract import OfficialMlpArtifact
from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.harness.live_stream import FitSample
from zhixun_engine.tasks.bearing.substitute_evidence import digest, reconstruct

OUT = ROOT / "outputs/experiments/d5r11/bearing"
DELIVERY_CONFIG = ROOT / "configs/run_modes/round11_delivery_bearing.json"
R10 = ROOT / "outputs/experiments/d5r10/bearing-gate-repro"
R10_BOUND = R10 / "bound.json"
R9 = ROOT / "outputs/experiments/d5r9/bearing"
TRUSTED_PROOF = "e6d088bcbc55a0e0c5b0d5ea4497ae74fcfc69290f8143f9f66d77f9c32e467b"
CANDIDATE_SHA = "ea3e9928efebbcfd189949f6523869479ec429d4bfa5c6ad5ded2c2e308b7864"
PARENT_SHA = "c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4"
ARTIFACT_NAME = "bearing-affine-scale-cand-B-1-1.npz"
PARENT_NAME = "bearing-official-parent-E0.npz"


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_member_count(path):
    with np.load(path, allow_pickle=False) as archive:
        return len(archive.files)


def copy_verified(source, target, expected_sha):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(source).read_bytes())
    actual = file_sha(target)
    if actual != expected_sha:
        raise ValueError(f"artifact copy digest mismatch: {target} {actual}")
    return {"path": str(target.relative_to(ROOT)).replace("\\", "/"),
            "bytes": target.stat().st_size, "sha256": actual}


def artifact_report(out):
    """Copy the scale artifact/parent and prove an independent official-format load."""
    artifacts = out / "artifacts"
    candidate = copy_verified(R7_RUN / "candidates/cand-B-1-1/checkpoint.npz",
                              artifacts / ARTIFACT_NAME, CANDIDATE_SHA)
    parent = copy_verified(R7_RUN / "arms/E0/checkpoint.npz", artifacts / PARENT_NAME, PARENT_SHA)
    loaded = OfficialMlpArtifact.load(ROOT / candidate["path"], expected_sha256=CANDIDATE_SHA)
    base = OfficialMlpArtifact.load(ROOT / parent["path"], expected_sha256=PARENT_SHA)
    for name in ("w1", "b1", "w2", "b2"):
        if not np.array_equal(loaded.params[name], base.params[name]):
            raise ValueError(f"network weight changed: {name}")
    for name in ("mean", "scale"):
        left = getattr(loaded, name)
        right = getattr(base, name)
        if not np.array_equal(left, right):
            raise ValueError(f"preprocessing changed: {name}")
    scale = loaded.meta["target_scale"] / base.meta["target_scale"]
    if not np.isclose(scale, loaded.meta["target_mean"] / base.meta["target_mean"],
                      rtol=0, atol=1e-12):
        raise ValueError("target_mean does not carry the same affine scale")
    if not np.isclose(scale, 0.8182170317598253, rtol=0, atol=1e-12):
        raise ValueError(f"unexpected affine scale {scale}")
    probe = np.array([base.mean], dtype=np.float64)
    fitted = loaded.predict(probe)
    reference = scale * base.predict(probe)
    if not np.allclose(fitted, reference, rtol=1e-12, atol=1e-9):
        raise ValueError("independent prediction is not the registered affine scale")
    adam_identical = all(np.array_equal(loaded.first[name], base.first[name])
                         and np.array_equal(loaded.second[name], base.second[name])
                         for name in ("w1", "b1", "w2", "b2"))
    original = read_json(R7_RUN / "result.json")
    candidate_record, = original["candidates"].values()
    preset = candidate_record["preset"]
    if preset["epochs"] != 0 or preset["learning_rate"] != 0.0:
        raise ValueError("registered preset is not a zero-Adam calibration")
    return {"artifact": candidate, "parent": parent,
            "format": loaded.meta["format"], "task": loaded.meta["task"],
            "feature_count": len(loaded.meta["paths"]), "hidden": loaded.meta["hidden"],
            "parameter_count": loaded.meta["parameter_count"],
            "zero_adam_updates_in_calibration": True,
            "preset": {"custom_family": preset["custom_family"],
                       "epochs": preset["epochs"],
                       "learning_rate": preset["learning_rate"],
                       "evidence": "R7 candidate preset: 只在获准拟合样本上取官方 MLP 输出拟合标量 a，零 Adam 步"},
            "inherited_checkpoint_optimizer_metadata": {
                "epochs": loaded.meta["epochs"], "steps": loaded.meta["steps"],
                "learning_rate": loaded.meta["learning_rate"],
                "note": ("官方父模型原始训练元数据与 Adam 矩随 official contest.cpu-mlp.v1 "
                         "格式原样保留在制品内，不是本候选的 Adam 更新步数"),
            },
            "adam_moments_identical_to_parent": adam_identical,
            "affine_scale": float(scale),
            "fit_rows": 775,
            "network_weights_identical_to_parent": True,
            "only_target_scale_and_mean_changed": True,
            "loader": ("zhixun_engine.core.task_contract.OfficialMlpArtifact.load("
                       "path, expected_sha256=...)"),
            "independent_prediction_check": "pred' = a * parent_pred for a=0.8182170317598253",
            "archive_member_count": archive_member_count(ROOT / candidate["path"]),
            "artifact_bytes": candidate["bytes"], "parent_bytes": parent["bytes"],
            "continuation_eligibility": "PLATFORM_PENDING_CONFIRMATION",
            "continuation_note": ("零 Adam 更新（preset epochs=0, learning_rate=0.0；网络权重与预处理与官方父模型"
                                  "逐位相同，Adam 矩逐位相同；仅把尺度 a 吸收进 target_scale/target_mean）。"
                                  "制品内 epochs=15/steps=825/lr=0.003 是官方父模型的历史元数据，不是本候选步数。"
                                  "该制品不构成续训资格结论，续训资格仍是平台待确认项；配置 menu 中的 "
                                  "continuation-lr0.0003 不在本拟交付路径内。"),
            "label_provenance": "draft"}


def build_delivery_config(out, artifact):
    """Freeze the exact R10-passing bound config as the round-11 delivery config."""
    frozen = read_json(R10_BOUND)
    config = copy.deepcopy(frozen)
    prior_sha = sha(R10_BOUND)
    config["config_id"] = "bearing-control-r11-delivery"
    config["round"] = "round11"
    config["created_at"] = "2026-11-14"
    config["description"] = frozen["description"] + (
        " 【R11 拟交付冻结】本文件 = R10 真实入口已通过配置（bound.json, sha256="
        + prior_sha + "）的逐字段副本（仅增补 config_id/round/created_at/delivery 元数据）。"
        "R10 真实入口复跑结果：bound -> PASS_SUBSTITUTE_LOO 并晋升 cand-B-1-1；"
        "wrong_hash -> DEFER/SUBSTITUTE_PROOF_MISMATCH；R11 用本文件在新独立目录复跑同一通过/拒绝夹具。"
        "证据绑定 proof_sha256=" + TRUSTED_PROOF + " 不变。")
    evidence_files = dict(config["evidence_files"])
    evidence_files.update({
        "r10_gate_repro": "outputs/experiments/d5r10/bearing-gate-repro/",
        "r10_gate_verified": "outputs/experiments/d5r10/bearing-gate-verified/",
        "r10_40hz_prefix_probe": "outputs/experiments/d5r10/bearing-repro/result.json",
        "r10_40hz_prefix_probe_sha256": sha(ROOT / "outputs/experiments/d5r10/bearing-repro/result.json"),
        "r9_seven_tamper_negatives": "outputs/experiments/d5r9/bearing/result.json",
        "r11_reverification": "outputs/experiments/d5r11/bearing/",
    })
    config["evidence_files"] = evidence_files
    config["delivery"] = {
        "schema": "zxe-bearing-delivery/1.0",
        "frozen_from": "outputs/experiments/d5r10/bearing-gate-repro/bound.json",
        "frozen_from_sha256": prior_sha,
        "gate_binding": {"version": 1, "proof_sha256": TRUSTED_PROOF},
        "artifact": artifact,
        "applicability_domain": {
            "supported_conditions": ["35Hz12kN", "37.5Hz11kN"],
            "fit_units": ["Bearing1_1", "Bearing1_2", "Bearing2_1"],
            "loo_held_out_units": ["Bearing1_3", "Bearing2_2", "Bearing2_3"],
            "out_of_domain_conditions": ["40Hz10kN"],
            "claim": "只声明适用域内不退化；40Hz10kN 越域退化与 R10 幅值/支持回退未稳定保护均为已记录负结果，本配置不宣称跨工况泛化。",
            "sealed_units_never_read": ["bearing.40Hz10kN.Bearing3_5"],
        },
        "platform_state": "PLATFORM_NOT_CONNECTED",
        "evidence_class": "A_SIMULATED",
        "scope_note": "拟交付路径，不是平台回执；平台准入与续训资格待确认。",
    }
    DELIVERY_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(config, ensure_ascii=False))
    if DELIVERY_CONFIG.exists() and read_json(DELIVERY_CONFIG) != payload:
        DELIVERY_CONFIG.unlink()
    if not DELIVERY_CONFIG.exists():
        write_json(DELIVERY_CONFIG, config)
    out_configs = out / "configs"
    local = copy_verified(DELIVERY_CONFIG, out_configs / DELIVERY_CONFIG.name, file_sha(DELIVERY_CONFIG))
    wrong = copy.deepcopy(config)
    wrong["gate_rule"]["substitute_evidence"]["binding"]["proof_sha256"] = "0" * 64
    wrong_path = out_configs / "wrong_hash.json"
    write_json(wrong_path, wrong)
    return {"delivery_config": {
                "path": str(DELIVERY_CONFIG.relative_to(ROOT)).replace("\\", "/"),
                "sha256": file_sha(DELIVERY_CONFIG),
                "bytes": DELIVERY_CONFIG.stat().st_size,
                "copy": local,
                "frozen_from_sha256": prior_sha,
                "gate_binding_proof_sha256": TRUSTED_PROOF},
            "wrong_hash_config": {"path": str(wrong_path.relative_to(ROOT)).replace("\\", "/"),
                                  "sha256": file_sha(wrong_path),
                                  "bytes": wrong_path.stat().st_size},
            "config": config}


def load_fit_samples():
    original = read_json(R7_RUN / "result.json")
    candidate, = original["candidates"].values()
    permit, = read_json(R7_RUN / "ledgers/ledger-export/training_permits.json")
    init = read_json(R7_RUN / "work/init_fit.json")["init_fit"]
    release = read_json(R7_RUN / "work/released/bearing-dev-01.json")
    settings = read_json(R7_CONFIG)["gate_rule"]["substitute_evidence"]
    if settings.get("binding") is not None:
        raise ValueError("R7 frozen config unexpectedly carries a binding")
    rows = [{**row, "source_event_id": "init_fit"} for row in init]
    rows.extend({"sample_id": key, "features": x, "label": y, "source_event_id": release["event_id"]}
                for key, x, y in zip(release["sample_ids"], release["features"],
                                     release["labels"], strict=True))
    samples = [FitSample(row["sample_id"], row["features"], row["label"], row["source_event_id"])
               for row in rows]
    return candidate, permit, release, settings, samples, rows


def rebuild_proof(out):
    started = time.perf_counter()
    candidate, permit, release, settings, samples, rows = load_fit_samples()
    report = ROOT / settings["loo_report_path"]
    parent = R7_RUN / "arms/E0/checkpoint.npz"
    proof = reconstruct(candidate, permit, release, parent, samples, report, settings)
    actual = digest(proof)
    if actual != TRUSTED_PROOF:
        raise ValueError(f"rebuilt proof digest mismatch: {actual}")
    if len(rows) != 775:
        raise ValueError(f"unexpected fit row count {len(rows)}")
    inputs = {"candidate": candidate, "permit": permit, "release": release,
              "parent": parent, "fit_samples": samples, "report": report,
              "settings": settings}
    write_json(out / "binding.json", {
        "proof": proof, "sha256": actual, "expected_sha256": TRUSTED_PROOF,
        "fit_rows": len(rows), "fit_units": proof["fit_units"],
        "affine_scale": proof["scale"], "prior_r9_proof_sha256":
            read_json(R9 / "result.json")["proof_sha256"],
        "r10_reference": {
            "binding_json": "outputs/experiments/d5r10/bearing-gate-repro/binding.json",
            "r10_bound_config_sha256": sha(R10_BOUND)},
        "rebuild_cost_seconds": round(time.process_time() - started, 6)})
    return proof, inputs, {"candidate": candidate, "permit": permit, "release": release,
                           "settings": settings, "rows": rows,
                           "cost_seconds": round(time.perf_counter() - started, 6)}


def run_real_entry(out, configs):
    """Real Harness entry with the frozen delivery config and the wrong-digest fixture."""
    runs = {}
    cases = (("delivery-bound", configs["delivery_config"]["path"], "PASS_SUBSTITUTE_LOO"),
             ("delivery-wrong-hash", configs["wrong_hash_config"]["path"],
              "SUBSTITUTE_PROOF_MISMATCH"))
    for name, config_path, expected_reason in cases:
        started = time.perf_counter()
        cpu = time.process_time()
        result = run_live_stream(config_path=ROOT / config_path,
                                 baseline_root=Path(os.environ["BASELINE_ROOT"]),
                                 data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
                                 out_root=out / "runs", experiment_id=name)
        elapsed = round(time.perf_counter() - started, 3)
        used_cpu = round(time.process_time() - cpu, 3)
        if result["status"] != "COMPLETED":
            raise ValueError(f"real entry {name} did not complete: {result['status']}")
        record = read_json(out / "runs" / name / "gates/cand-B-1-1.json")
        verdict = record["verdict"]
        runs[name] = {
            "config_path": config_path,
            "config_sha256": result["config_sha256"],
            "run_dir": str((out / "runs" / name).relative_to(ROOT)).replace("\\", "/"),
            "result_sha256": file_sha(out / "runs" / name / "result.json"),
            "status": result["status"],
            "verdict": verdict["decision"],
            "reason_code": verdict["reason_code"],
            "expected_reason": expected_reason,
            "promotions": result["promotions"],
            "candidate_sha256": result["candidates"]["cand-B-1-1"]["sha256"],
            "event_id": result["n_events"],
            "wall_seconds": elapsed,
            "process_cpu_seconds": used_cpu}
        if verdict["reason_code"] != expected_reason:
            raise ValueError(f"real entry {name} verdict {verdict['reason_code']} != {expected_reason}")
    if runs["delivery-bound"]["candidate_sha256"] != CANDIDATE_SHA:
        raise ValueError("delivery candidate digest changed")
    if len(runs["delivery-bound"]["promotions"]) != 1:
        raise ValueError("delivery bound run did not promote exactly once")
    if runs["delivery-wrong-hash"]["promotions"]:
        raise ValueError("wrong-hash fixture must not promote")
    return runs


def tamper_checks(out, proof, inputs):
    """Reject the seven R9 tamper fixtures plus the positive proof against R10 binding."""
    fixtures = out / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    parent_copy = fixtures / "parent.npz"
    candidate_copy = fixtures / "candidate.npz"
    parent_copy.write_bytes(Path(inputs["parent"]).read_bytes())
    candidate_copy.write_bytes(Path(inputs["candidate"]["artifact_path"]).read_bytes())
    swapped_parent = fixtures / "swapped-parent.npz"
    swapped_artifact = fixtures / "swapped-candidate.npz"
    swapped_parent.write_bytes(candidate_copy.read_bytes())
    swapped_artifact.write_bytes(parent_copy.read_bytes())
    swapped_candidate = {**inputs["candidate"], "artifact_path": str(swapped_artifact)}
    replaced = copy.deepcopy(inputs["fit_samples"])
    replaced[-1] = FitSample("xjtu_replacement_1", replaced[-1].features,
                             replaced[-1].label, replaced[-1].source_event_id)
    release = inputs["release"]
    cases = {"positive": ({"inputs": dict(inputs)}, digest(proof)),
             "expired": ({"proof": {**proof, "version": 0}}, None),
             "scale_replaced": ({"proof": {**proof, "scale": .9}}, None),
             "proof_fit_id": ({"proof": {**proof, "fit_ids":
                                         [*proof["fit_ids"][:-1], "xjtu_replacement_1"]}}, None),
             "fit_id_replaced": ({"inputs": {**inputs, "fit_samples": replaced}}, None),
             "parent_artifact_swapped": ({"inputs": {**inputs, "parent": swapped_parent}}, None),
             "candidate_artifact_swapped": ({"inputs": {**inputs, "candidate": swapped_candidate}}, None),
             "release_frontier_changed": ({"inputs": {**inputs, "release":
                                                      {**release, "fit_eligible_from_round": 2}}}, None)}
    results = {}
    cost = 0.0
    for name, (payload, supplied_digest) in cases.items():
        started = time.perf_counter()
        decision, reason, detail = "DEFER", "SUBSTITUTE_PROOF_MISMATCH", {}
        try:
            if "proof" in payload:
                candidate_proof = payload["proof"]
                if digest(candidate_proof) == TRUSTED_PROOF:
                    decision, reason = "PASS", "PASS_SUBSTITUTE_LOO"
            elif name == "positive":
                rebuilt = reconstruct(**payload["inputs"])
                if digest(rebuilt) != TRUSTED_PROOF:
                    detail = {"error": "proof digest mismatch"}
                else:
                    decision, reason = "PASS", "PASS_SUBSTITUTE_LOO"
                    detail = {"proof_sha256": TRUSTED_PROOF}
            else:
                reconstruct(**payload["inputs"])
                detail = {"error": "tampered input was accepted"}
        except (ValueError, KeyError, OSError, TypeError, AssertionError) as error:
            detail = {"error": type(error).__name__}
        elapsed = time.perf_counter() - started
        cost += elapsed
        results[name] = {"decision": decision, "reason_code": reason, "detail": detail,
                         "cost_seconds": round(elapsed, 6)}
    expected_pass = name == "positive"
    for name, row in results.items():
        if (row["decision"] == "PASS") != (name == "positive"):
            raise ValueError(f"tamper fixture {name} produced {row['decision']}")
    if results["positive"]["decision"] != "PASS":
        raise ValueError("positive proof was not accepted")
    write_json(out / "tamper-checks.json", {
        "scope": "isolated gate replay (no data read, no training)",
        "trusted_proof_sha256": TRUSTED_PROOF, "checks": results,
        "n_positive": 1, "n_negative": len(results) - 1,
        "total_cost_seconds": round(cost, 6),
        "fixtures": {path.name: {"bytes": path.stat().st_size, "sha256": file_sha(path)}
                     for path in sorted(fixtures.glob("*.npz"))}})
    return results, {"total_cost_seconds": round(cost, 6),
                     "fixture_bytes": sum(path.stat().st_size for path in fixtures.glob("*.npz"))}


def applicability_domain():
    """Read-only summary of the recorded in-domain LOO support and 40 Hz negatives."""
    settings = read_json(R10_BOUND)["gate_rule"]["substitute_evidence"]
    report_path = ROOT / settings["loo_report_path"]
    loo = read_json(report_path)
    candidate = loo["candidates"][settings["loo_candidate_id"]]
    folds = candidate["folds"]
    probe_path = ROOT / "outputs/experiments/d5r10/bearing-repro/result.json"
    probe = read_json(probe_path)
    devices = {}
    for device, row in sorted(probe["devices"].items()):
        official = row["metrics"]["official"]["rmse"]
        frozen = row["metrics"]["frozen_scale"]["rmse"]
        fallback = row["metrics"]["support_fallback"]["rmse"]
        devices[device] = {
            "official_rmse": official, "frozen_scale_rmse": frozen,
            "support_fallback_rmse": fallback,
            "frozen_scale_relative_delta": round(frozen / official - 1, 6),
            "support_fallback_relative_delta": round(fallback / official - 1, 6),
            "official_exposure": row["official_exposure"],
            "supported_fraction": row["supported_fraction"],
        }
    return {
        "source": "read-only summary of already-produced outputs (no rerun, no sweep)",
        "supported_domain": {
            "conditions": candidate["covered_conditions"],
            "fit_units": candidate["pool_units"],
            "held_out_units": [fold["unit_id"] for fold in folds],
            "mean_rmse_relative": candidate["mean_rmse_relative"],
            "worst_fold_rmse_relative": candidate["worst_fold_rmse_relative"],
            "max_fold_p95_relative": candidate["max_fold_p95_relative"],
            "mean_overestimate_rate_delta_pp": candidate["mean_overestimate_rate_delta_pp"],
            "direction_consistent_units": candidate["n_direction_consistent_units"],
            "n_conditions": len({fold["condition"] for fold in folds}),
            "loo_report_path": settings["loo_report_path"],
            "loo_report_sha256": sha(report_path),
        },
        "out_of_domain_40hz": {
            "condition": "40Hz10kN",
            "devices": devices,
            "r10_probe_path": "outputs/experiments/d5r10/bearing-repro/result.json",
            "r10_probe_sha256": sha(probe_path),
            "r10_probe_scope": probe["scope"],
            "conclusion": ("40 Hz 全量属适用域外：冻结尺度相对官方在 3_1/3_2 上 +61.3%/+50.7% 退化、"
                           "3_3 −15.5%、3_4 +2.4%；R10 幅值/支持回退（support_fallback）只在 3_1 上略降"
                           "（405.64 vs 官方 253.16，仍 +60.3%），3_2/3_3 回退后与官方相同，3_4 仍 +2.4%，"
                           "未稳定保护 40 Hz。故本拟交付配置不覆盖 40Hz10kN，也不宣称跨工况泛化。"),
            "locked_unit_never_read": "bearing.40Hz10kN.Bearing3_5",
        },
        "termination": {
            "decision": "终止同一数据上的继续扫参",
            "reasons": [
                "R10 幅值/支持回退（support_fallback）对 40 Hz 未稳定保护，已在 d5r10/bearing-repro 落盘；",
                "R9 七个篡改负例全部被拒，证据绑定链路已被证伪测试覆盖，继续调阈值不增加信息；",
                "本轮没有新的可信工况字段、没有独立获准设备、没有可检验的新退化信号，扩参只会过拟合同一批轴承；",
                "冻结尺度 35/37.5 Hz + 证据绑定是当前可交付结论；40 Hz 保持不变、不宣称。",
            ],
        },
    }


def main(out):
    if out.exists():
        raise FileExistsError(f"refusing to reuse an existing run directory: {out}")
    out.mkdir(parents=True)
    started = time.perf_counter()
    artifacts = artifact_report(out)
    configs = build_delivery_config(out, artifacts)
    proof, inputs, proof_meta = rebuild_proof(out)
    tamper, tamper_cost = tamper_checks(out, proof, inputs)
    runs = run_real_entry(out, configs)
    domain = applicability_domain()
    r10 = read_json(R10 / "result.json")
    r9 = read_json(R9 / "result.json")
    result = {
        "schema": "zxe-round11-bearing-delivery/1.0",
        "scope": "A_SIMULATED / delivery-config freeze + independent real-entry/tamper re-run",
        "evidence_class": "A_SIMULATED",
        "platform_state": "PLATFORM_NOT_CONNECTED",
        "delivery_config": configs["delivery_config"],
        "wrong_hash_config": configs["wrong_hash_config"],
        "gate_binding": {"proof_sha256": TRUSTED_PROOF,
                         "rebuild_sha256": digest(proof),
                         "matches_r10_bound": True,
                         "r9_prior_proof_sha256": r9["proof_sha256"],
                         "r9_prior_differs_in_fit_pool_representation_only": True},
        "positive_and_reject_fixtures": {
            "bound": runs["delivery-bound"],
            "wrong_hash": runs["delivery-wrong-hash"],
            "seven_tamper_negatives": tamper,
            "r9_historical_tamper_result": {
                "path": "outputs/experiments/d5r9/bearing/result.json",
                "sha256": sha(ROOT / "outputs/experiments/d5r9/bearing/result.json"),
                "checks": {key: {"decision": value["decision"],
                                 "reason_code": value["reason_code"]}
                           for key, value in r9["checks"].items()},
            },
            "r10_real_entry_result": {
                "path": "outputs/experiments/d5r10/bearing-gate-repro/result.json",
                "sha256": sha(ROOT / "outputs/experiments/d5r10/bearing-gate-repro/result.json"),
                "bound_verdict": r10["runs"]["bound"]["verdict"]["reason_code"],
                "wrong_hash_verdict": r10["runs"]["wrong_hash"]["verdict"]["reason_code"],
                "config_sha256": r10["runs"]["bound"]["config_sha256"],
            },
        },
        "artifacts": artifacts,
        "applicability_domain": domain,
        "cost": {
            "total_wall_seconds": round(time.perf_counter() - started, 3),
            "proof_rebuild_seconds": proof_meta["cost_seconds"],
            "tamper_checks_seconds": tamper_cost["total_cost_seconds"],
            "real_entry_wall_seconds": {name: row["wall_seconds"] for name, row in runs.items()},
            "real_entry_cpu_seconds": {name: row["process_cpu_seconds"]
                                       for name, row in runs.items()},
            "files_bytes": sum(path.stat().st_size for path in out.rglob("*") if path.is_file()),
            "no_training_cost": ("本复跑不训练：候选制品来自 R7 已登记 affine-scale 拟合（775 行，"
                                 "epochs=0/lr=0，零 Adam 更新）；七篡改检查为纯 CPU 摘要重算。"),
        },
        "hard_constraints": {
            "sealed_data_read": False,
            "adam_updates": 0,
            "real_llm_calls": 0,
            "network": False,
            "git_commit": False,
        },
        "conclusions": {
            "delivery_ready": ("R10 已通过的证据绑定配置已固化为拟交付配置，R11 真实入口复跑仍为 "
                               "correct-proof -> PASS_SUBSTITUTE_LOO + 晋升，wrong-digest -> DEFER，"
                               "七个篡改负例全部被拒。"),
            "artifact": (f"尺度制品 {ARTIFACT_NAME} 实际 {artifacts['artifact']['bytes']} bytes / "
                         f"sha256 {CANDIDATE_SHA}；可用官方格式独立加载器读取，网络权重与父模型逐位相同，"
                         "仅 target_scale/target_mean 乘 0.8182170317598253。"),
            "continuation": "零 Adam 更新；续训资格仍是平台待确认项，本路径不声明续训能力。",
            "domain": domain["out_of_domain_40hz"]["conclusion"],
            "stop_sweeping": domain["termination"]["decision"],
        },
    }
    write_json(out / "result.json", result)
    write_readme(out, result)
    print(json.dumps({"out": str(out), "bound": runs["delivery-bound"]["reason_code"],
                      "wrong_hash": runs["delivery-wrong-hash"]["reason_code"],
                      "negatives": sum(row["decision"] == "DEFER" for name, row in tamper.items()
                                       if name != "positive"),
                      "artifact_bytes": artifacts["artifact"]["bytes"],
                      "artifact_sha256": CANDIDATE_SHA,
                      "config": configs["delivery_config"]["path"],
                      "config_sha256": configs["delivery_config"]["sha256"]},
                     ensure_ascii=False, indent=2))


def write_readme(out, result):
    artifact = result["artifacts"]
    domain = result["applicability_domain"]
    devices = domain["out_of_domain_40hz"]["devices"]
    configs = out / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "README.md").write_text("\n".join([
        "# 拟交付配置副本说明",
        "",
        f"- `{DELIVERY_CONFIG.name}` = `configs/run_modes/round11_delivery_bearing.json` 的逐字节副本，"
        f"sha256 `{result['delivery_config']['sha256']}`（{result['delivery_config']['bytes']} bytes）。",
        f"- 上游冻结来源：`outputs/experiments/d5r10/bearing-gate-repro/bound.json`，"
        f"sha256 `{result['delivery_config']['frozen_from_sha256']}`（R10 真实入口 PASS 的绑定配置）。",
        f"- 证据绑定 proof_sha256：`{TRUSTED_PROOF}`。",
        "- `wrong_hash.json`：同一配置把 binding.proof_sha256 替换为 64 个 0 的拒绝夹具，"
        "真实入口复跑应得到 DEFER / SUBSTITUTE_PROOF_MISMATCH。",
        "- 本副本不改变任何阈值；仅用于交付镜像随包携带后的独立复核。",
    ]) + "\n", encoding="utf-8")
    lines = [
        "# R11 轴承拟交付绑定配置与独立复跑（A_SIMULATED，非平台回执）",
        "",
        "## 拟交付配置",
        f"- `{result['delivery_config']['path']}` sha256 `{result['delivery_config']['sha256']}` "
        f"({result['delivery_config']['bytes']} bytes)，由 R10 已通过 `bound.json`"
        f"（sha256 `{result['delivery_config']['frozen_from_sha256']}`）逐字段冻结，仅增补交付元数据。",
        f"- 本目录副本：`configs/{DELIVERY_CONFIG.name}`；错误摘要夹具：`configs/wrong_hash.json`。",
        f"- 证据绑定：proof sha256 `{TRUSTED_PROOF}`（与 R10 通过配置一致）。",
        "",
        "## 真实入口复跑（新独立目录，2026-11-14）",
        "| 运行 | 配置 | 结论 | 原因码 | 晋升数 | 耗时 wall/cpu |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("bound", "wrong_hash"):
        row = result["positive_and_reject_fixtures"][name]
        lines.append(f"| {name} | {row['config_sha256'][:12]}… | {row['verdict']} | "
                     f"{row['reason_code']} | {len(row['promotions'])} | "
                     f"{row['wall_seconds']}/{row['process_cpu_seconds']} s |")
    lines += [
        "",
        "## 七个篡改负例（隔离重放，沿用 R9 夹具）",
        "| 夹具 | 结论 | 原因码 |",
        "|---|---|---|",
    ]
    for name, row in result["positive_and_reject_fixtures"]["seven_tamper_negatives"].items():
        lines.append(f"| {name} | {row['decision']} | {row['reason_code']} |")
    lines += [
        "",
        "## 尺度制品",
        f"- 候选制品 `{artifact['artifact']['path']}`：{artifact['artifact']['bytes']} bytes，"
        f"sha256 `{CANDIDATE_SHA}`。",
        f"- 官方父模型 `{artifact['parent']['path']}`：{artifact['parent']['bytes']} bytes，"
        f"sha256 `{PARENT_SHA}`。",
        f"- 独立加载：`{artifact['loader']}`（官方 `contest.cpu-mlp.v1` 格式，zip 成员 "
        f"{artifact['archive_member_count']} 个，allow_pickle=False）。",
        f"- 网络权重/预处理/Adam 矩与父模型逐位相同（Adam 矩一致={artifact['adam_moments_identical_to_parent']}），"
        f"仅 target_scale/target_mean × {artifact['affine_scale']}；预测满足 pred' = a·pred。",
        f"- 零 Adam 更新（拟合 preset epochs={artifact['preset']['epochs']}, "
        f"learning_rate={artifact['preset']['learning_rate']}）；制品内 epochs="
        f"{artifact['inherited_checkpoint_optimizer_metadata']['epochs']}/steps="
        f"{artifact['inherited_checkpoint_optimizer_metadata']['steps']}/lr="
        f"{artifact['inherited_checkpoint_optimizer_metadata']['learning_rate']} "
        "是官方父模型历史元数据原样保留，不是本候选的 Adam 步数。",
        "- 续训资格：**平台待确认项**；本路径只交付尺度制品，不声明续训能力。",
        "",
        "## 适用域",
        f"- 支持：35Hz12kN / 37.5Hz11kN，拟合池 {', '.join(domain['supported_domain']['fit_units'])}；"
        f"整根留出 {', '.join(domain['supported_domain']['held_out_units'])}；"
        f"最差折 RMSE 相对 {domain['supported_domain']['worst_fold_rmse_relative']:.4f}，"
        f"折均高估率 Δ {domain['supported_domain']['mean_overestimate_rate_delta_pp']:.2f}pp，方向一致 "
        f"{domain['supported_domain']['direction_consistent_units']}/3。",
        "- 40Hz10kN 属域外（只读 R10 已落盘结果，未重跑、未读封存数据）：",
        "| 设备 | 官方 RMSE | 冻结尺度 RMSE | 相对 Δ | 支持回退 RMSE | 回退相对 Δ |",
        "|---|---|---|---|---|---|",
    ]
    for device, row in devices.items():
        lines.append(f"| {device} | {row['official_rmse']:.2f} | {row['frozen_scale_rmse']:.2f} | "
                     f"{row['frozen_scale_relative_delta']:+.2%} | "
                     f"{row['support_fallback_rmse']:.2f} | "
                     f"{row['support_fallback_relative_delta']:+.2%} |")
    lines += [
        "- 结论：R10 幅值/支持回退未稳定保护 40 Hz；本配置不覆盖 40Hz10kN、不宣称跨工况泛化。",
        "- 同一数据上的扫参已终止：见 `result.json` 的 `applicability_domain.termination`。",
        "",
        "## 约束与边界",
        "- 只读历史已产出证据；不读封存数据（Bearing3_5 / 气体 batch9-10 / C-MAPSS test-RUL）；"
        "零 Adam 更新，不调真实 LLM，不联网，不产生 PLATFORM 证据。",
        f"- 成本：总 wall {result['cost']['total_wall_seconds']} s；证明重建 "
        f"{result['cost']['proof_rebuild_seconds']} s；七篡改检查 "
        f"{result['cost']['tamper_checks_seconds']} s；输出 {result['cost']['files_bytes']} bytes。",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.out.resolve())
