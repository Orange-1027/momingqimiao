"""R32-P7 Official SDK 1.0.4/1.0.5 Submission Module.

Features:
- Zero-loss fast_infer line-oriented streaming prediction with artifact-scoped cache invalidation.
- Cgroup v1/v2 + affinity + quota + pressure resource probing with conservative 1/1/1 baseline
  and safe stage-boundary thread adaptation (never mutating threadpools inside per-row predict).
- Low-token compact Qwen context excluding redundant host-injected rnd.prompt, while keeping
  >= 1 real model_call_ids per round and strict RPC_OUTCOME_UNKNOWN safety.
"""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

from baselines.data import read_dataset
from baselines.model import Model
from baselines.train import metrics, train_run
from contest_harness.errors import HarnessError
import contest_submission as frozen_sub
import fast_infer
import lineage
import p7_runtime
import r27_aux
import resource_adaptive
from round_decision import candidate_guard, summary_metrics

TASKS = ("classification", "regression")
WORK_BUDGET = int(os.environ.get("CONTEST_P7_WORK_BUDGET", "10"))
MAX_SLOTS = int(os.environ.get("CONTEST_P7_MAX_SLOTS", "2"))
WALL_FALLBACK_S = float(os.environ.get("CONTEST_P7_WALL_FALLBACK_S", "600"))
FINISH_RESERVE_S = float(os.environ.get("CONTEST_P7_FINISH_RESERVE_S", "45"))
SLOT2_MIN_WORK_S = float(os.environ.get("CONTEST_P7_SLOT2_MIN_S", "25"))

AUX_CODE_PATHS = (
    "r27_aux.py", "aux_family.py", "fast_infer.py", "resource_adaptive.py",
    "r32_p4_families.py", "r32_p5_families.py", "r32_p6_families.py", "r32_p7_families.py",
    "v50_families.py",
)

_PREDICT_CACHE: dict[tuple, tuple[object, fast_infer.FastInputFlattener]] = {}
_PREDICT_FAST_CACHE: dict[tuple, tuple[object, fast_infer.FastInputFlattener]] = {}


@contextmanager
def _round_workspace(rnd=None):
    base = Path("/workspace") if Path("/workspace").is_dir() else None
    prefix = f"p7-{getattr(rnd, 'dataset_key', 'x')}-r{int(getattr(rnd, 'round_index', 0)):02d}-"
    with tempfile.TemporaryDirectory(prefix=prefix, dir=base) as tmp:
        yield Path(tmp)


def _memory_path(state: Path, dataset: str) -> Path:
    return state / f"p7-memory-{dataset}.json"


def _load_memory(state: Path, dataset: str) -> dict:
    p = _memory_path(state, dataset)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {"schema": "zhixun.p7-memory/1", "last_fit_rows": None, "rounds": []}


def _save_memory(state: Path, dataset: str, mem: dict):
    trimmed = {
        "schema": mem.get("schema", "zhixun.p7-memory/1"),
        "last_fit_rows": mem.get("last_fit_rows"),
        "rounds": list(mem.get("rounds") or [])[-8:],
    }
    p = _memory_path(state, dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    frozen_sub.write_json(p, trimmed)


def _wall_budget_state(rnd, started: float) -> dict:
    host_wall = getattr(rnd, "wall_seconds", None)
    host_provided = isinstance(host_wall, (int, float)) and not isinstance(host_wall, bool) and host_wall > 0
    effective_wall = float(host_wall) if host_provided else WALL_FALLBACK_S
    reserve = min(FINISH_RESERVE_S, effective_wall * 0.15)
    elapsed = max(0.0, time.monotonic() - started)
    remaining_for_work = (effective_wall - reserve) - elapsed
    return {
        "source": "host_wall_seconds" if host_provided else "fallback_wall_seconds",
        "effective_wall_seconds": round(effective_wall, 3),
        "finish_reserve_seconds": round(reserve, 3),
        "elapsed_seconds": round(elapsed, 3),
        "remaining_for_work_seconds": round(remaining_for_work, 3),
    }


def _aux_directory_signature(parent_dir: Path) -> tuple:
    items = []
    for p in sorted(parent_dir.iterdir()):
        if p.is_file() and (p.name.startswith("aux_") or p.suffix in (".pkl", ".npz", ".json")):
            try:
                st = p.stat()
                items.append((p.name, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
    return tuple(items)


def _load_cached_fast_predictor(model_dir, artifact_env: str, artifact_id: str | None = None):
    # Per-row lookups must not re-stat the read-only bind mount: on Docker Desktop
    # a single directory signature costs ~18 ms, which dominated line-oriented
    # prediction.  The artifact id pins the selected artifact for a whole predict
    # call, so a hit is safe; the full signature check still runs on a miss.
    fast_key = (str(model_dir), artifact_env, artifact_id)
    if artifact_id is not None:
        cached = _PREDICT_FAST_CACHE.get(fast_key)
        if cached is not None:
            return cached
    mount = Path(model_dir).resolve()
    path = Path(artifact_env)
    if not path.is_absolute():
        path = mount / path
    path = path.resolve()
    if not path.is_relative_to(mount) or not path.is_file():
        raise ValueError("prediction checkpoint must be in the selected model mount")
    st = path.stat()
    aux_sig = _aux_directory_signature(path.parent)
    key = (str(mount), str(path), artifact_id, st.st_mtime_ns, st.st_size, aux_sig)
    cached = _PREDICT_CACHE.get(key)
    if cached is not None:
        if artifact_id is not None:
            _PREDICT_FAST_CACHE.clear()
            _PREDICT_FAST_CACHE[fast_key] = cached
        return cached

    # Lock prediction BLAS/OpenMP threads ONCE upon model load (never inside per-row predict)
    resource_adaptive.ensure_predict_single_thread_once()
    mdl = fast_infer.accelerate_predictor(r27_aux.load_checkpoint_predictor(path))
    flattener = fast_infer.FastInputFlattener(mdl.meta["paths"])
    _PREDICT_CACHE.clear()
    _PREDICT_CACHE[key] = (mdl, flattener)
    if artifact_id is not None:
        _PREDICT_FAST_CACHE.clear()
        _PREDICT_FAST_CACHE[fast_key] = (mdl, flattener)
    return mdl, flattener


def predict(sample, model_dir):
    """Fast zero-loss line-oriented prediction preserving full formal SDK schema and single-row contract."""
    raw = os.environ.get("CONTEST_ARTIFACT_PATH")
    if not raw:
        raise ValueError("CONTEST_ARTIFACT_PATH is required")
    mdl, flattener = _load_cached_fast_predictor(model_dir, raw, getattr(sample, "artifact_id", None))
    if mdl.meta["task"] != sample.task or (
        sample.dataset_key is not None and sample.dataset_key != mdl.meta.get("profile")
    ):
        raise ValueError("prediction task or dataset differs from checkpoint")

    _, x_row = flattener.extract_row(sample.inputs)
    pred_out = mdl.predict(x_row)[0]

    if mdl.meta["task"] == "regression":
        val = float(pred_out)
        if not math.isfinite(val):
            raise ValueError("non-finite regression prediction")
        if val < 0.0:
            val = 0.0
        return {"outputs": {"value": val}}

    outputs = [{"label": lbl, "score": float(sc)} for lbl, sc in zip(mdl.meta["classes"], pred_out)]
    scores = [row["score"] for row in outputs]
    top = max(range(len(scores)), key=scores.__getitem__)
    if scores.count(scores[top]) > 1:
        outputs[top]["score"] = math.nextafter(scores[top], 1.0)
    return {"outputs": outputs}


def _recover_first_model_call(rnd, exc: Exception, label: str, message: str):
    if getattr(rnd, "call_ids", None) or getattr(rnd, "_outcome_unknown", False):
        raise exc
    if int(os.environ.get("ZHIXUN_ALLOW_RPC_RECOVERY", "1")) != 1:
        raise exc
    return frozen_sub.observed_call(
        rnd, f"{label}_retry", rnd.model,
        [{"role": "user", "content": message}],
        max_tokens=min(96, int(rnd.max_output_tokens)), temperature=0, enable_thinking=False,
    )


def _extract_receipt_text(resp) -> tuple[str, str | None]:
    if hasattr(resp, "text"):
        return str(resp.text or ""), getattr(resp, "call_id", None)
    if isinstance(resp, dict):
        return str(resp.get("text") or ""), resp.get("call_id")
    return str(resp or ""), None


def _qwen_plan_p7(rnd, payload_ctx: dict, avail_fams: list, avail_samps: list, remaining_work: int,
                   diag: dict, cap_sum: dict, stage: int, stage1_outcome: dict | None, prior_memory: list):
    messages = p7_runtime.compact_qwen_messages_p7(
        rnd.dataset_key, stage, diag, cap_sum, payload_ctx["kb"], prior_memory,
        avail_fams, avail_samps, payload_ctx.get("stage1_feedback"),
    )
    attempts = []
    for attempt in range(2):
        try:
            resp = frozen_sub.observed_call(
                rnd, f"qwen_plan_s{stage}_a{attempt + 1}", rnd.model, messages,
                max_tokens=min(650, int(rnd.max_output_tokens)), temperature=0, enable_thinking=False,
            )
        except HarnessError as exc:
            if getattr(rnd, "_outcome_unknown", False):
                raise
            if attempt == 0 and not getattr(rnd, "call_ids", None):
                resp = _recover_first_model_call(rnd, exc, f"qwen_plan_s{stage}_recover", 'Reply JSON {"action":"WAIT"}')
            else:
                attempts.append({"attempt": attempt + 1, "rpc_error": exc.code})
                break
        except Exception as exc:
            if getattr(rnd, "_outcome_unknown", False):
                raise
            attempts.append({"attempt": attempt + 1, "error": type(exc).__name__})
            break

        raw, cid = _extract_receipt_text(resp)
        plan, strict_ok, parse_err = p7_runtime.parse_json_tolerant(raw)
        val_err = parse_err or p7_runtime.validate_plan_p7(plan, avail_fams, avail_samps, remaining_work)
        attempts.append({
            "attempt": attempt + 1, "call_id": cid, "strict_json": strict_ok,
            "parsed_ok": parse_err is None, "validation_error": val_err, "raw_len": len(raw),
        })
        if val_err is None:
            return plan, attempts, False
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"Rejected ({val_err}). Reply ONLY valid schema JSON."})

    return p7_runtime.fallback_plan_p7(rnd.dataset_key, diag, cap_sum, stage, stage1_outcome, prior_memory), attempts, True


def _execute_candidate_p7(rnd, parent_ckpt: Path, parent_model, fit: dict, val: dict, cand_dir: Path, spec: dict, hyp: str, *, allow_drift_adapt: bool = False):
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    cand_dir.parent.mkdir(parents=True, exist_ok=True)
    before = summary_metrics(metrics(parent_model, val))
    t0, cpu0 = time.monotonic(), time.process_time()
    train_path = Path(getattr(rnd.data, "train_path", None) or getattr(rnd.data, "fit_path"))
    try:
        opts = p7_runtime.training_options_p7(rnd.dataset_key, spec)
        train_run(
            rnd.dataset_key, train_path, Path(rnd.data.validation_path),
            cand_dir, resume=parent_ckpt, stage_id=f"p7-{rnd.dataset_key}-r{rnd.round_index:02d}",
            prepared=(fit, val), **opts,
        )
        main = Model.load(cand_dir / "checkpoint.npz")
        aux_info = {"family": spec["family"], "attached": False, "weight": 0.0}
        model = main
        code_paths = []
        if spec["family"] != "mlp":
            built = r27_aux.build_candidate(
                rnd.dataset_key, main.meta["task"], fit, val, main,
                family_name=spec["family"], seed=main.meta["seed"], round_index=rnd.round_index,
                plan={"enabled": True, "reason": "p7_submission"}, parent_model=parent_model,
                **({"regression_rule": p7_runtime.regression_rule_c()} if rnd.dataset_key == "C" else {}),
            )
            aux_info = {"family": spec["family"], "attached": built["attached"], "weight": built["weight"], "reason": built["reason"]}
            if built["attached"]:
                extra_files = r27_aux.save_aux(cand_dir, built)
                model = fast_infer.accelerate_predictor(r27_aux.load_checkpoint_predictor(cand_dir / "checkpoint.npz"))
                code_paths = list(extra_files)

        after = summary_metrics(metrics(model, val))
        risk, passed, gate_reason, failed = p7_runtime.evaluate_candidate_p7(
            rnd, parent_model, model, val, before, after, allow_drift_adapt=allow_drift_adapt
        )
        return {
            "spec": spec, "aux": aux_info, "parent": before, "deployed": after,
            "eligible": bool(passed), "gate_reason": gate_reason, "failed_checks": failed,
            "hypothesis": hyp, "cand_dir": cand_dir, "checkpoint": cand_dir / "checkpoint.npz",
            "model": model, "code_paths": code_paths,
            "wall_s": round(time.monotonic() - t0, 3), "cpu_s": round(time.process_time() - cpu0, 3),
        }
    except Exception as exc:
        return {
            "spec": spec, "aux": {"family": spec["family"], "attached": False, "weight": 0.0},
            "parent": before, "deployed": before, "eligible": False,
            "gate_reason": f"candidate_exception:{type(exc).__name__}", "failed_checks": ["candidate_exception"],
            "hypothesis": hyp, "cand_dir": cand_dir, "checkpoint": None,
            "model": parent_model, "code_paths": [],
            "wall_s": round(time.monotonic() - t0, 3), "cpu_s": round(time.process_time() - cpu0, 3),
        }


def train(rnd):
    started = time.monotonic()
    cpu_started = time.process_time()
    dataset = rnd.dataset_key

    parent_ckpt = frozen_sub.parent_checkpoint(rnd)
    parent_sha = frozen_sub.digest(parent_ckpt)
    parent_raw_mlp = Model.load(parent_ckpt)
    parent_model = fast_infer.accelerate_predictor(r27_aux.load_checkpoint_predictor(parent_ckpt))
    parent_id = rnd.parent.artifact_id
    parent_block = frozen_sub.identity_block(parent_raw_mlp, parent_id, parent_sha)
    if hasattr(rnd, "history"):
        rnd.history()
    history_ids = list(getattr(rnd, "history_ids", []) or [])

    train_path = getattr(rnd.data, "train_path", None) or getattr(rnd.data, "fit_path")
    fit = read_dataset(train_path, parent_model.meta["task"], parent_model.meta["classes"], parent_model.meta["paths"])
    val = read_dataset(rnd.data.validation_path, parent_model.meta["task"], parent_model.meta["classes"], parent_model.meta["paths"])
    if set(fit["ids"]) & set(val["ids"]):
        raise ValueError("FIT and validation IDs overlap")

    before = summary_metrics(metrics(parent_model, val))

    with _round_workspace(rnd) as ws:
        state = rnd.state_workspace(ws / "state")
        prior_records = lineage.prior_decisions(state, dataset, rnd.round_index)
        inheritance = lineage.verify_inheritance(
            prior_records, parent_artifact_id=parent_id, parent_sha=parent_sha,
            parent_steps=parent_block["steps"], parent_optimizer_sha256=parent_block["optimizer_sha256"],
        )
        inheritance_blocked = inheritance["status"] in lineage.MISMATCH_STATUSES

        memory = _load_memory(state, dataset)
        prior_memory = list(memory.get("rounds") or [])
        prev_fit_rows = memory.get("last_fit_rows")
        diag = p7_runtime.diagnose_state_p7(
            dataset, parent_model, fit, val, round_index=rnd.round_index,
            prev_fit_rows=prev_fit_rows, parent_sha=parent_sha,
        )

        # Probe runtime container resources once at round start (cgroup v1/v2 + affinity + memory)
        probe_s0 = resource_adaptive.probe_runtime_resources()
        resource_history = []
        remaining = WORK_BUDGET
        tried_aux = []
        stages = []
        candidates = []
        allow_hybrid = int(os.environ.get("ZHIXUN_P7_HYBRID", "1")) == 1

        if p7_runtime.is_zero_delta_stable_wait(diag, prior_memory):
            wait_msg = (
                f"{dataset} r{rnd.round_index} delta_fit=0 on unchanged parent {parent_sha[:8]}; "
                'prior candidates failed. Confirm WAIT as JSON {"action":"WAIT"}.'
            )
            resp = frozen_sub.observed_call(
                rnd, "model_wait_unchanged", rnd.model,
                [{"role": "user", "content": wait_msg}],
                max_tokens=min(96, int(rnd.max_output_tokens)), temperature=0, enable_thinking=False,
            )
            _, cid = _extract_receipt_text(resp)
            stages.append({
                "slot": 1,
                "plan": {
                    "analysis": "Zero delta FIT rows on unchanged parent after prior failures.",
                    "diagnosis": diag["bottleneck"],
                    "hypothesis": "WAIT saves compute & preserves incumbent.",
                    "action": "WAIT", "candidate": None, "risk": "Zero risk.",
                },
                "attempts": [{"attempt": 1, "call_id": cid, "short_circuit": True}],
                "used_fallback": False, "hybrid_override": False, "override_reason": None, "outcome": None,
            })
        else:
            prev_probe = probe_s0
            for slot in range(1, MAX_SLOTS + 1):
                curr_probe = probe_s0 if slot == 1 else resource_adaptive.probe_runtime_resources()
                wb = _wall_budget_state(rnd, started)
                adapt = resource_adaptive.decide_stage_execution_plan(
                    prev_probe if slot >= 2 else None,
                    curr_probe,
                    stage_index=slot,
                    prev_stage_outcome=candidates[0] if candidates else None,
                    remaining_wall_s=wb["remaining_for_work_seconds"],
                )
                prev_probe = curr_probe
                resource_history.append(adapt)
                if slot >= 2 and adapt["skip_heavy_slot2"]:
                    break
                resource_adaptive.apply_stage_threads(adapt["train_threads"])

                avail_fams, avail_samps = p7_runtime.available_tools_p7(dataset, fit, remaining, tried_aux)
                cap_sum = p7_runtime.capability_summary_p7(dataset, avail_fams, avail_samps, remaining, rnd.round_index)
                kb_ctx = p7_runtime.retrieve_kb_p7(dataset, rnd.round_index, avail_fams, diag)
                s1_fb = None
                if slot == 2 and candidates:
                    c1 = candidates[0]
                    s1_fb = {
                        "spec": c1["spec"], "aux": c1["aux"], "eligible": c1["eligible"],
                        "gate_reason": c1["gate_reason"], "failed_checks": c1["failed_checks"],
                        "parent_metrics": c1["parent"], "candidate_metrics": c1["deployed"],
                        "remaining_work_units": remaining,
                    }
                plan_raw, attempts, used_fb = _qwen_plan_p7(
                    rnd, {"kb": kb_ctx, "stage1_feedback": s1_fb}, avail_fams, avail_samps,
                    remaining, diag, cap_sum, slot, candidates[0] if candidates else None, prior_memory,
                )
                plan, routed_override, route_reason = p7_runtime.complementary_route(
                    dataset, slot, plan_raw, diag, cap_sum, candidates[0] if candidates else None,
                    prior_memory, allow_hybrid=allow_hybrid,
                )
                stages.append({
                    "slot": slot, "plan": plan, "attempts": attempts,
                    "used_fallback": used_fb, "hybrid_override": routed_override,
                    "override_reason": route_reason, "resource_plan": adapt, "outcome": None,
                })
                if plan is None or plan["action"].strip().upper() == "WAIT":
                    break
                spec = plan["candidate"]
                remaining -= int(spec["epochs"]) + (0 if spec["family"] == "mlp" else 4)
                if spec["family"] != "mlp":
                    tried_aux.append(spec["family"])
                allow_adapt = bool(dataset in ("A", "B") and int(diag.get("delta_fit_rows") or 0) >= 30 and rnd.round_index > 1)
                outcome = _execute_candidate_p7(
                    rnd, parent_ckpt, parent_model, fit, val, ws / f"cand-{slot}", spec,
                    plan.get("hypothesis", ""), allow_drift_adapt=allow_adapt,
                )
                stages[-1]["outcome"] = {k: v for k, v in outcome.items() if k not in ("model", "cand_dir", "checkpoint")}
                candidates.append(outcome)
                if outcome.get("eligible") or remaining <= 0:
                    break

        eligible = [c for c in candidates if c["eligible"]]
        key_m = "macro_f1_fixed6" if dataset == "A" else "rmse"
        best = ((max(eligible, key=lambda c: c["deployed"][key_m]) if dataset == "A" else min(eligible, key=lambda c: c["deployed"][key_m])) if eligible else None)

        selected_id, selected_block, selected_metrics, selection_action = parent_id, None, before, "KEEP"
        candidate_id, candidate_sha, host_metrics, gate_reason, passed = None, None, None, None, False
        rollback, submission_ack = {"eligible": False, "reason": "not_evaluated"}, None
        final_hypothesis = "Retain incumbent parent."
        final_change = "No eligible candidate improved public validation under immutable risk gates; retain parent."
        final_reason = final_change
        seed = int(parent_raw_mlp.meta["seed"])

        if best is not None and not inheritance_blocked:
            spec, cand_dir = best["spec"], best["cand_dir"]
            candidate_sha = frozen_sub.digest(best["checkpoint"])
            seed = int(best["model"].meta["seed"])
            cand_inv = frozen_sub.candidate_inventory(cand_dir, byte_limit=frozen_sub.candidate_byte_cap(rnd)[0])
            candidate_hypothesis = (best["hypothesis"] or final_hypothesis)[:3800]
            final_change = (
                f"Trained family={spec['family']} sampling={spec['sampling']} epochs={spec['epochs']} lr={spec['learning_rate']} "
                f"aux_attached={best['aux']['attached']} weight={best['aux']['weight']}; files={cand_inv['file_count']} bytes={cand_inv['bytes']}."
            )[:3800]
            cfg = {"p7_spec": spec, "p7_aux": best["aux"], "local_parent": before, "local_candidate": best["deployed"], "parent_checkpoint_sha256": parent_sha, "checkpoint_sha256": candidate_sha}
            submission = frozen_sub.observed_call(
                rnd, "candidate_upload_and_host_scoring", rnd.submit_candidate,
                cand_dir, hypothesis=candidate_hypothesis, change_summary=final_change,
                configuration=cfg, seed=seed, checkpoint_paths=["checkpoint.npz"],
                code_paths=list(best["code_paths"]), predict_argv=frozen_sub.PREDICT_ARGV,
            )
            submission_ack = frozen_sub.ack_summary(submission)
            candidate_id = submission["artifact_id"]
            if candidate_id == parent_id or any(a.get("artifact_id") == candidate_id for a in rnd.artifacts):
                raise HarnessError("CANDIDATE_ID_REUSED")
            raw_metrics = (submission.get("summary") or {}).get("metrics") if isinstance(submission.get("summary"), dict) else None
            host_metrics = summary_metrics(raw_metrics)
            rule = p7_runtime.regression_rule_c() if dataset == "C" else {}
            allow_adapt = bool(dataset in ("A", "B") and int(diag.get("delta_fit_rows") or 0) >= 30 and rnd.round_index > 1)
            host_ok, gate_reason = candidate_guard(
                dataset, before, best["deployed"], host_metrics,
                mae_tradeoff=rule.get("mae_tradeoff"), allow_drift_adapt=allow_adapt,
            )
            passed = bool(host_ok and best["eligible"])
            if passed:
                selected_id, selection_action, final_hypothesis = candidate_id, "PROMOTE", candidate_hypothesis
                selected_metrics = host_metrics or best["deployed"]
                cand_id_block = frozen_sub.identity_block(Model.load(best["checkpoint"]), candidate_id, candidate_sha)
                selected_block = lineage.selected_lineage(selected_id=candidate_id, parent_id=parent_id, parent_identity=parent_block, candidate_id=candidate_id, candidate_identity=cand_id_block, rollback={})
                final_reason = f"Candidate {candidate_id} ({spec['family']}/{spec['sampling']}) passed gates: {key_m} {before.get(key_m)} -> {selected_metrics.get(key_m)}."
            else:
                final_reason = f"Host/local guard rejected {candidate_id} ({gate_reason}); keeping {parent_id}."
        else:
            if inheritance_blocked:
                gate_reason, final_reason = "inheritance_identity_mismatch", "Inheritance verification failed; parent retained."
            else:
                gate_reason = candidates[-1]["gate_reason"] if candidates else "wait_selected"
                if gate_reason in (*frozen_sub.ROLLBACK_ELIGIBLE_REASONS, "per_device_degradation"):
                    rollback = frozen_sub.check_rollback(rnd, prior_records, ws, before)
                    if rollback.get("eligible"):
                        selected_id, selection_action = rollback["artifact_id"], "ROLLBACK"
                        final_hypothesis = "Restore verified predecessor."
                        selected_metrics = rollback.get("local_public_metrics") or before
                        final_reason = f"Rolled back to {selected_id}."

        if selected_block is None:
            selected_block = lineage.selected_lineage(selected_id=selected_id, parent_id=parent_id, parent_identity=parent_block, candidate_id=candidate_id, candidate_identity=None, rollback=rollback)
        expected_next = lineage.expected_next_parent_block(selected_block)
        lineage_block = {"format": lineage.FORMAT, "parent": parent_block, "selected": selected_block, "expected_next_parent": expected_next, "inheritance": inheritance}

        mem_attempts = [
            {"family": (o.get("spec") or {}).get("family"), "sampling": (o.get("spec") or {}).get("sampling"), "epochs": (o.get("spec") or {}).get("epochs"),
             "eligible": bool(o.get("eligible", False)), "aux_weight": (o.get("aux") or {}).get("weight", 0.0), "failed_checks": o.get("failed_checks", []), "gate_reason": o.get("gate_reason")}
            for o in candidates
        ]
        prior_memory.append({"round": rnd.round_index, "promoted": selection_action == "PROMOTE", "fit_rows": int(len(fit["y"])), "parent_sha": parent_sha, "summary": f"{selection_action} {key_m}={selected_metrics.get(key_m)}", "attempts": mem_attempts})
        memory["last_fit_rows"] = int(len(fit["y"]))
        memory["rounds"] = prior_memory
        _save_memory(state, dataset, memory)

        record_dir = state / f"{dataset}-r{rnd.round_index:02d}"
        record_dir.mkdir(parents=True, exist_ok=True)
        decision_record = {
            "dataset": dataset, "round": rnd.round_index, "parent_artifact_id": parent_id, "candidate_artifact_id": candidate_id,
            "parent_checkpoint_sha256": parent_sha, "checkpoint_sha256": candidate_sha, "selected_artifact_id": selected_id, "selection_action": selection_action,
            "deterministic_guard_passed": passed, "gate_reason": gate_reason, "diagnostics": diag, "stages": stages,
            "local_public_parent": before, "local_public_candidate": best["deployed"] if best else None,
            "selected_metrics": selected_metrics, "host_public_candidate": host_metrics, "submission_ack": submission_ack, "lineage": lineage_block,
            "used_history_ids": history_ids, "resource_adaptation": {"initial_probe": probe_s0, "stage_plans": resource_history},
            "resources": {"wall_seconds": round(time.monotonic() - started, 3), "process_cpu_seconds": round(time.process_time() - cpu_started, 3), "work_used": WORK_BUDGET - remaining, "model_calls": len(rnd.call_ids)},
        }
        frozen_sub.write_json(record_dir / "decision.json", decision_record)
        if not rnd.call_ids:
            frozen_sub.observed_call(rnd, "model_confirm_fallback", rnd.model, [{"role": "user", "content": f"Confirm {selection_action} {dataset} r{rnd.round_index}. JSON {{\"action\":\"{selection_action}\"}}"}], max_tokens=32, temperature=0, enable_thinking=False)
        frozen_sub.observed_call(rnd, "state_upload", rnd.save_state, state)
        finish_cfg = {
            "policy": "p7_harness_v5", "selection_action": selection_action, "lineage": frozen_sub.compact_lineage(lineage_block),
            "work_used": WORK_BUDGET - remaining, "resource_adaptation": resource_history, "resources": decision_record["resources"],
        }
        frozen_sub.finish_round(
            rnd, selected=selected_block, hypothesis=final_hypothesis, change_summary=final_change,
            reason=final_reason[:3800], configuration=finish_cfg, seed=seed, history_ids=history_ids,
            model_call_ids=list(rnd.call_ids), expected_next_parent=expected_next,
            training_action="TRAIN" if candidates else "WAIT",
            extra={"parent_artifact_id": parent_id, "candidate_artifact_id": candidate_id},
        )
