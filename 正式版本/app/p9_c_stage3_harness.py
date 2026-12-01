"""Stage 3 Safe & Autonomous Harness (Fixes Sol P0/P1 Findings + 5-State Scheduler).

Fixes all Sol independent audit findings without altering frozen P7/P8 files:
1. Moves lineage.verify_inheritance + aux manifest SHA verification BEFORE any WAIT short-circuit;
   WAIT rounds record full decision.json (lineage, parent/aux SHA, projection digest, Qwen call) & save_state.
2. Enforces SHA-256 manifest verification on aux payloads (`save_aux_verified` / `load_verified_predictor`),
   strictly distinguishing no-aux-declaration vs corrupted-aux (veto at candidate gate; explicit telemetry at predict).
3. Implements true `aux_only` (byte-identical parent checkpoint, optimizer_steps_delta=0) with explicit
   planned_config vs effective_config reporting.
4. Supports real同轮 Slot 2 host submission fallback when Slot 1 fails host candidate_guard, plus C7 predecessor rollback.
5. Implements 5-state autonomous scheduler (WAIT / AUX_ONLY / TRAIN / MULTI_CANDIDATE / FALLBACK) with
   optional 1-call compact JSON Qwen drift diagnosis whose advice is gated by empirical evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys
import tempfile
import time

import numpy as np

import aux_family
from baselines.data import read_dataset
from baselines.model import Model
from baselines.train import metrics, train_run
from contest_harness.errors import HarnessError
import contest_submission as frozen_sub
import fast_infer
import lineage
import p7_runtime
import r27_aux
import r32_p9_c_fast_ssm as fast_ssm
import r32_p9_c_stage3_families as s3_fam
import resource_adaptive
from round_decision import candidate_guard, summary_metrics
import stage3_qwen_advisor as qa
import stage31_time as efficiency
import trial2_policy
import v50_families

s3_fam.register()
v50_families.register()

C_PRIMARY_FAMILY = "engine_v50_verified_lin_ssm"
C_FALLBACK_FAMILY = "engine_v50_verified_lin_ssm"
C_PREDICT_ARGV = ("python3", "/app/harness.py", "predict")
MIN_SLOT_WALL_SECONDS = (60.0, 60.0)
BYTE_LIMIT = 64 * 1024 * 1024

_PREDICT_STAGE3_CACHE: dict[tuple, tuple[object, fast_infer.FastInputFlattener, tuple]] = {}
_PREDICT_STAGE3_FAST_CACHE: dict[tuple, tuple[object, fast_infer.FastInputFlattener]] = {}
_PREDICT_ROW_COUNTS: dict[tuple, int] = {}


def clear_predict_cache() -> None:
    _PREDICT_STAGE3_CACHE.clear()
    _PREDICT_STAGE3_FAST_CACHE.clear()
    _PREDICT_ROW_COUNTS.clear()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_aux_verified(directory: Path, built: dict) -> list[str]:
    """Save aux payload + declaration enriched with SHA-256 payload_files manifest."""
    directory = Path(directory)
    written = r27_aux.save_aux(directory, built)
    decl = dict(built["declaration"])
    backend = aux_family.get(decl["family"])
    decl_name = backend.declaration_names[0]
    payload_manifest = {}
    for fname in backend.model_files:
        fp = directory / fname
        if fp.is_file():
            payload_manifest[fname] = {"sha256": _sha256_file(fp), "bytes": int(fp.stat().st_size)}
    decl["payload_files"] = payload_manifest
    decl_path = directory / decl_name
    decl_path.write_text(json.dumps(decl, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return written


def inspect_aux_manifest(directory: Path, *, require_manifest: bool = True) -> dict:
    """Inspect aux declaration and strictly verify payload files, lengths, extra payloads, and SHA-256."""
    directory = Path(directory)
    found = []
    for backend in aux_family.backends():
        for decl_name in backend.declaration_names:
            dp = directory / decl_name
            if dp.is_file():
                found.append((backend, dp))
    if not found:
        # Fail closed if an attached r27-aux declaration exists for an unregistered family
        for jp in sorted(directory.glob("*.json")):
            try:
                raw_decl = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (
                isinstance(raw_decl, dict)
                and raw_decl.get("format") == r27_aux.DECLARATION_FORMAT
                and raw_decl.get("attached")
            ):
                fam_u = str(raw_decl.get("family") or "unknown")
                return {
                    "status": "aux_corrupted",
                    "ok": False,
                    "reason": f"unregistered_aux_family:{fam_u}",
                    "family": fam_u,
                    "files": {},
                }
        if any(p.is_file() and (p.name.startswith("aux_") or p.suffix in (".pkl", ".joblib"))
               for p in directory.iterdir()):
            return {"status": "aux_corrupted", "ok": False, "reason": "orphan_aux_payload", "files": {}}
        return {"status": "no_aux_declaration", "ok": True, "family": None, "files": {}}
    if len(found) > 1:
        return {
            "status": "aux_corrupted",
            "ok": False,
            "reason": "multiple_aux_declarations",
            "family": found[0][0].name,
            "files": {},
        }

    backend, dp = found[0]
    try:
        decl = json.loads(dp.read_text(encoding="utf-8"))
        if decl.get("format") != r27_aux.DECLARATION_FORMAT:
            return {"status": "aux_corrupted", "ok": False, "reason": "bad_declaration_format", "family": backend.name}
        if not decl.get("attached"):
            return {"status": "aux_present_unattached", "ok": True, "family": backend.name, "files": {}}
        if decl.get("family") != backend.name:
            return {"status": "aux_corrupted", "ok": False, "reason": "family_name_mismatch", "family": backend.name}

        # Reject any extra undeclared .pkl / .joblib payload artifacts in the directory
        declared_model_files = set(backend.model_files)
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix in (".pkl", ".joblib") and p.name not in declared_model_files:
                return {
                    "status": "aux_corrupted",
                    "ok": False,
                    "reason": f"extra_undeclared_payload:{p.name}",
                    "family": backend.name,
                }

        manifest = decl.get("payload_files")
        if require_manifest and (not isinstance(manifest, dict) or not manifest):
            return {
                "status": "aux_corrupted",
                "ok": False,
                "reason": "missing_or_empty_payload_manifest",
                "family": backend.name,
            }
        manifest = manifest if isinstance(manifest, dict) else {}
        for mf_name in manifest:
            if mf_name not in declared_model_files:
                return {
                    "status": "aux_corrupted",
                    "ok": False,
                    "reason": f"extra_manifest_entry:{mf_name}",
                    "family": backend.name,
                }

        files_info = {dp.name: {"sha256": _sha256_file(dp), "bytes": int(dp.stat().st_size)}}
        for fname in backend.model_files:
            fp = directory / fname
            if not fp.is_file():
                return {"status": "aux_corrupted", "ok": False, "reason": f"missing_payload:{fname}", "family": backend.name}
            if require_manifest and fname not in manifest:
                return {"status": "aux_corrupted", "ok": False, "reason": f"missing_manifest_entry:{fname}", "family": backend.name}
            actual_bytes = int(fp.stat().st_size)
            actual_sha = _sha256_file(fp)
            if fname in manifest:
                exp = manifest[fname]
                if not isinstance(exp, dict) or int(exp.get("bytes", -1)) != actual_bytes:
                    return {"status": "aux_corrupted", "ok": False, "reason": f"length_mismatch:{fname}", "family": backend.name}
                if exp.get("sha256") != actual_sha:
                    return {"status": "aux_corrupted", "ok": False, "reason": f"sha_mismatch:{fname}", "family": backend.name}
            files_info[fname] = {"sha256": actual_sha, "bytes": actual_bytes}
        return {
            "status": "aux_present_valid",
            "ok": True,
            "family": backend.name,
            "declaration_sha256": files_info[dp.name]["sha256"],
            "blend_weight": float(decl.get("blend_weight") or 0.0),
            "files": files_info,
        }
    except Exception as exc:
        return {"status": "aux_corrupted", "ok": False, "reason": f"manifest_error:{type(exc).__name__}", "family": backend.name}


def load_verified_predictor(checkpoint_path: Path, *, strict_aux: bool = True):
    """Load checkpoint + verified sibling aux with explicit non-silent fallback telemetry."""
    checkpoint_path = Path(checkpoint_path)
    directory = checkpoint_path.parent
    manifest_info = inspect_aux_manifest(directory)
    if not manifest_info["ok"]:
        reason = manifest_info.get("reason", "aux_manifest_invalid")
        if strict_aux:
            raise ValueError(f"aux verification failed: {reason}")
        main = fast_infer.accelerate_predictor(Model.load(checkpoint_path))
        main._stage3_telemetry = {
            "aux_status": manifest_info["status"],
            "active_backend": "fallback_mlp",
            "fallback_count": 1,
            "degraded_reason": reason,
        }
        print(
            json.dumps(
                {"event": "stage3_predict_aux_fallback", "family": manifest_info.get("family"), "reason": reason},
                ensure_ascii=True,
                allow_nan=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return main

    checked_paths: set[Path] = set()

    def _verify_file(p: Path) -> None:
        rp = Path(p).resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"missing aux file: {rp}")
        _ = rp.read_bytes()
        checked_paths.add(rp)

    try:
        raw_pred = r27_aux.load_checkpoint_predictor(checkpoint_path, verify_file=_verify_file)
        if manifest_info["status"] == "aux_present_valid" and not hasattr(raw_pred, "_family"):
            raise ValueError("declared attached aux did not load")
        pred = fast_ssm.accelerate_ssm_predictor(raw_pred)
        pred._stage3_telemetry = {
            "aux_status": manifest_info["status"],
            "active_backend": manifest_info["family"] or "mlp",
            "fallback_count": 0,
            "degraded_reason": None,
            "verified_files": len(checked_paths),
        }
        return pred
    except Exception as exc:
        if strict_aux:
            raise
        main = fast_infer.accelerate_predictor(Model.load(checkpoint_path))
        reason = f"load_error:{type(exc).__name__}:{exc}"
        main._stage3_telemetry = {
            "aux_status": "aux_corrupted",
            "active_backend": "fallback_mlp",
            "fallback_count": 1,
            "degraded_reason": reason[:200],
        }
        print(
            json.dumps(
                {"event": "stage3_predict_aux_fallback", "family": manifest_info.get("family"), "reason": reason[:200]},
                ensure_ascii=True,
                allow_nan=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return main


def _aux_directory_signature(parent_dir: Path) -> tuple:
    items = []
    for p in sorted(parent_dir.iterdir()):
        if p.is_file() and (p.name.startswith("aux_") or p.suffix in (".pkl", ".npz", ".json", ".joblib")):
            st = p.stat()
            items.append((p.name, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size))
    return tuple(items)


def _aux_content_sha_signature(parent_dir: Path) -> tuple:
    items = []
    for p in sorted(parent_dir.iterdir()):
        if p.is_file() and (p.name.startswith("aux_") or p.suffix in (".pkl", ".npz", ".json", ".joblib")):
            items.append((p.name, int(p.stat().st_size), _sha256_file(p)))
    return tuple(items)


def _load_cached_stage3_predictor(
    model_dir,
    artifact_env: str,
    artifact_id: str | None = None,
    *,
    verify_content_sha: bool = False,
):
    mount = Path(model_dir).resolve()
    path = Path(artifact_env)
    if not path.is_absolute():
        path = mount / path
    path = path.resolve()
    if not path.is_relative_to(mount) or not path.is_file():
        raise ValueError("prediction checkpoint must be in the selected model mount")

    # Always check mtime/size; on cold rows (<=16), every 256 rows, or explicit verify_content_sha verify full SHA-256
    # so same-artifact_id + same-byte-length + unchanged-mtime inplace content mutations cannot stay cached.
    st = path.stat()
    sig = _aux_directory_signature(path.parent)
    base_key = (str(mount), str(path), artifact_id, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size, sig)
    if base_key not in _PREDICT_STAGE3_CACHE:
        _PREDICT_ROW_COUNTS.clear()
    row_num = _PREDICT_ROW_COUNTS.get(base_key, 0) + 1
    _PREDICT_ROW_COUNTS[base_key] = row_num

    env_sha = os.environ.get("CONTEST_STAGE3_VERIFY_CONTENT_SHA", "").strip()
    need_sha = verify_content_sha or env_sha == "1" or (env_sha != "0" and (row_num <= 16 or row_num % 256 == 0))
    cached = _PREDICT_STAGE3_CACHE.get(base_key)
    if cached is not None:
        mdl, flattener, cached_content_sig = cached
        if not need_sha:
            return mdl, flattener
        curr_content_sig = _aux_content_sha_signature(path.parent)
        if curr_content_sig == cached_content_sig:
            return mdl, flattener

    resource_adaptive.ensure_predict_single_thread_once()
    content_sig = _aux_content_sha_signature(path.parent)
    mdl = load_verified_predictor(path, strict_aux=False)
    flattener = fast_infer.FastInputFlattener(mdl.meta["paths"])
    _PREDICT_STAGE3_CACHE.clear()
    _PREDICT_STAGE3_CACHE[base_key] = (mdl, flattener, content_sig)
    return mdl, flattener


def predict(sample, model_dir, *, verify_content_sha: bool = False):
    """SDK 1.0.5 compliant line-oriented N=1 prediction with verified aux & fallback telemetry."""
    raw = os.environ.get("CONTEST_ARTIFACT_PATH")
    if not raw:
        raise ValueError("CONTEST_ARTIFACT_PATH is required")
    mdl, flattener = _load_cached_stage3_predictor(
        model_dir,
        raw,
        getattr(sample, "artifact_id", None),
        verify_content_sha=verify_content_sha,
    )
    if mdl.meta["task"] != sample.task or (
        sample.dataset_key is not None and sample.dataset_key != mdl.meta.get("profile")
    ):
        raise ValueError("prediction task or dataset differs from checkpoint")

    _, x_row = flattener.extract_row(sample.inputs)
    pred_out = mdl.predict(x_row)[0]
    val = float(pred_out)
    if not math.isfinite(val):
        raise ValueError("non-finite regression prediction")
    if val < 0.0:
        val = 0.0
    return {"outputs": {"value": val}}


def export_stream_state(predictor) -> bytes | None:
    """Persist causal temporal state explicitly for restart recovery."""
    import pickle

    fam = getattr(predictor, "_family", None)
    if not isinstance(fam, dict) or "_stream_filter" not in fam:
        return None
    return pickle.dumps(fam["_stream_filter"])


def import_stream_state(predictor, raw_bytes: bytes | None) -> bool:
    import pickle

    fam = getattr(predictor, "_family", None)
    if not isinstance(fam, dict) or raw_bytes is None:
        return False
    fam["_stream_filter"] = pickle.loads(raw_bytes)
    return True


def reset_stream_state(predictor) -> None:
    fam = getattr(predictor, "_family", None)
    if isinstance(fam, dict):
        fam.pop("_stream_filter", None)


def decide_round_action_stage3(
    *,
    dataset: str,
    round_index: int,
    diag: dict,
    prior_memory: list[dict],
    inheritance: dict,
    parent_aux_manifest: dict,
    remaining_wall_s: float,
    qwen_advice: dict | None = None,
    primary_family: str = "engine_p9_streamssm_lite_v1",
    fallback_family: str = "engine_p9_lupi_physics_v2",
) -> dict:
    """5-state autonomous scheduler: WAIT | AUX_ONLY | TRAIN | MULTI_CANDIDATE | FALLBACK."""
    if inheritance.get("status") in lineage.MISMATCH_STATUSES:
        return {
            "action": "FALLBACK",
            "reason": f"inheritance_blocked:{inheritance.get('status')}",
            "slots": [],
            "qwen_adopted": False,
        }
    if not parent_aux_manifest.get("ok", True):
        return {
            "action": "FALLBACK",
            "reason": f"parent_aux_corrupted:{parent_aux_manifest.get('reason')}",
            "slots": [],
            "qwen_adopted": False,
        }

    if round_index > 1 and inheritance.get("status") in lineage.UNVERIFIED_STATUSES:
        return {"action": "WAIT", "reason": "unverified_inheritance", "slots": [], "qwen_adopted": False}

    delta_fit = int(diag.get("delta_fit_rows") or 0)
    prev_val_rmse = None
    if prior_memory:
        prev_val_rmse = prior_memory[-1].get("val_rmse")
    curr_rmse = float((diag.get("deployed") or {}).get("rmse") or 0.0)
    drift_delta = (curr_rmse - float(prev_val_rmse)) if prev_val_rmse is not None else 0.0

    # Determine whether primary_family was already tried on identical FIT rows & parent SHA
    parent_sha = diag.get("parent_sha")
    fit_rows = int(diag.get("fit_rows") or 0)
    already_tried_same = False
    for rec in prior_memory:
        if rec.get("fit_rows") == fit_rows and rec.get("parent_sha") == parent_sha:
            for att in rec.get("attempts") or []:
                if att.get("family") == primary_family:
                    already_tried_same = True
                    break

    # Low wall budget protection
    if remaining_wall_s < 15.0:
        return {
            "action": "WAIT",
            "reason": f"low_remaining_wall:{remaining_wall_s:.1f}s",
            "slots": [],
            "qwen_adopted": False,
        }

    # Check if Qwen explicitly suggested WAIT or TRAIN and validate against real evidence
    q_act = (qwen_advice or {}).get("action")
    if isinstance(q_act, str):
        q_act = q_act.strip().upper()
    else:
        q_act = None

    # Rule 1: Round 1 or never promoted primary -> single-slot AUX_ONLY (never hijack to unsafe StreamSSM-Lite!)
    if round_index == 1 or not prior_memory:
        slots = [
            {"family": primary_family, "sampling": "natural", "mode": "aux_only", "epochs": 1, "learning_rate": 0.0},
        ]
        if fallback_family and fallback_family != primary_family and remaining_wall_s >= 60.0:
            slots.append({"family": fallback_family, "sampling": "natural", "mode": "aux_only", "epochs": 1, "learning_rate": 0.0})
        act = "MULTI_CANDIDATE" if len(slots) > 1 else "AUX_ONLY"
        return {
            "action": act,
            "reason": "initial_round_candidate_acquisition",
            "slots": slots,
            "qwen_adopted": (q_act in ("AUX_ONLY", "TRAIN", "MULTI_CANDIDATE")),
        }

    # Rule 2: Zero new FIT rows AND negligible drift AND (incumbent already primary OR already tried) -> WAIT
    if delta_fit == 0 and drift_delta < 0.25 and (
        already_tried_same or parent_aux_manifest.get("family") == primary_family
    ):
        return {
            "action": "WAIT",
            "reason": "zero_delta_fit_and_stable_val_after_prior_eval",
            "slots": [],
            "qwen_adopted": (q_act == "WAIT"),
        }

    # Rule 3: New FIT rows arrived OR visible validation drift >= 0.25 RMSE
    if delta_fit > 0 or drift_delta >= 0.25 or not already_tried_same:
        # Check if parent previously failed to improve with aux_only twice consecutively while drift > 1.5
        recent_fails = sum(1 for r in prior_memory[-2:] if not r.get("promoted"))
        if drift_delta >= 1.5 and recent_fails >= 2 and remaining_wall_s >= 90.0:
            slots = [
                {"family": primary_family, "sampling": "natural", "mode": "train", "epochs": 1, "learning_rate": 0.0002},
            ]
            if fallback_family and fallback_family != primary_family:
                slots.append({"family": fallback_family, "sampling": "natural", "mode": "aux_only", "epochs": 1, "learning_rate": 0.0})
            return {
                "action": "TRAIN",
                "reason": f"severe_drift_after_aux_rejections(drift={drift_delta:.3f})",
                "slots": slots,
                "qwen_adopted": (q_act == "TRAIN"),
            }
        slots = [
            {"family": primary_family, "sampling": "natural", "mode": "aux_only", "epochs": 1, "learning_rate": 0.0},
        ]
        if fallback_family and fallback_family != primary_family and remaining_wall_s >= 60.0:
            slots.append({"family": fallback_family, "sampling": "natural", "mode": "aux_only", "epochs": 1, "learning_rate": 0.0})
        act = "MULTI_CANDIDATE" if len(slots) > 1 else "AUX_ONLY"
        return {
            "action": act,
            "reason": f"new_fit_or_drift(delta_fit={delta_fit},drift={drift_delta:.3f})",
            "slots": slots,
            "qwen_adopted": (q_act in ("AUX_ONLY", "MULTI_CANDIDATE")),
        }

    return {
        "action": "WAIT",
        "reason": "default_stable_wait",
        "slots": [],
        "qwen_adopted": (q_act == "WAIT"),
    }


def merge_rule_and_qwen_decision(
    *,
    rule_decision: dict,
    qwen_advice: dict | None,
    inheritance: dict,
    parent_aux_manifest: dict,
    remaining_wall_s: float,
    primary_family: str,
    fallback_family: str,
    allow_evidence_wait: bool = False,
) -> dict:
    """Safely arbitrate between rule_decision and validated Qwen proposal without weakening safety gates."""
    eff = {
        "action": rule_decision["action"],
        "reason": rule_decision["reason"],
        "slots": [dict(s) for s in (rule_decision.get("slots") or [])],
        "qwen_adopted": False,
        "adoption_reason": "no_qwen_proposal",
        "open_proposal": None,
    }
    if (inheritance.get("status") in lineage.MISMATCH_STATUSES or not parent_aux_manifest.get("ok", True)
            or rule_decision.get("reason") == "unverified_inheritance"):
        eff["adoption_reason"] = "safety_fallback_immutable"
        return eff
    if not isinstance(qwen_advice, dict) or not qwen_advice.get("validation_ok"):
        if isinstance(qwen_advice, dict) and qwen_advice.get("degraded_to_rule"):
            eff["adoption_reason"] = f"degraded_to_rule:{qwen_advice.get('source', 'error')}"
        return eff

    prop = qwen_advice.get("proposal") or {}
    if prop.get("architecture_or_feature_suggestion"):
        eff["open_proposal"] = prop.get("architecture_or_feature_suggestion")

    q_act = prop.get("action")
    if remaining_wall_s < 15.0:
        eff["adoption_reason"] = "budget_protection_overrides_qwen"
        return eff

    # Keep v5.0 primary_family anchored when it is the configured primary; Qwen diagnosis remains recorded.
    chosen_prim = primary_family if primary_family == "engine_v50_verified_lin_ssm" else (prop.get("primary_family_executable") or primary_family)
    chosen_fb = prop.get("fallback_family_executable") or fallback_family
    c_params = {} if chosen_prim == "engine_v50_verified_lin_ssm" else (dict(prop.get("candidate_params") or {}) if chosen_prim in qa.STATEFUL_FAMILIES else {})
    has_evidence = bool(prop.get("evidence_ids"))
    if not has_evidence:
        chosen_prim, chosen_fb, c_params = primary_family, fallback_family, {}
    if chosen_prim == chosen_fb:
        chosen_fb = next(family for family in (fallback_family, "hgb", "engine_p9_lupi_physics_v2")
                         if family != chosen_prim)

    if q_act == rule_decision["action"]:
        eff["qwen_adopted"] = True
        eff["adoption_reason"] = "agreed_with_rule"
        if eff["slots"] and c_params:
            eff["slots"][0]["r27_params_override"] = c_params
        if chosen_prim != primary_family and eff["slots"]:
            eff["slots"][0]["family"] = chosen_prim
        if chosen_fb != fallback_family and len(eff["slots"]) > 1:
            eff["slots"][1]["family"] = chosen_fb
        return eff

    # Allow Qwen to propose TRAIN/AUX_ONLY/MULTI_CANDIDATE/WAIT when consistent with remaining budget
    if q_act == "FALLBACK" and has_evidence:
        eff.update(action="FALLBACK", reason="qwen_requested_guarded_rollback", slots=[],
                   qwen_adopted=True, adoption_reason="rollback_requires_independent_guard")
        return eff
    if q_act == "WAIT" and (remaining_wall_s < 90.0 or (has_evidence and allow_evidence_wait)):
        eff.update({"action": "WAIT", "reason": f"qwen_budget_wait:{prop.get('reason', '')}", "slots": [], "qwen_adopted": True, "adoption_reason": "adopted_supported_wait"})
        return eff
    if has_evidence and q_act in ("AUX_ONLY", "MULTI_CANDIDATE", "TRAIN"):
        mode_str = "train" if (q_act == "TRAIN" and remaining_wall_s >= 90.0) else "aux_only"
        lr_val = 0.0002 if mode_str == "train" else 0.0
        slots = [
            {"family": chosen_prim, "sampling": "natural", "mode": mode_str, "epochs": 1, "learning_rate": lr_val, **({"r27_params_override": c_params} if c_params else {})},
            {"family": chosen_fb, "sampling": "natural", "mode": "aux_only", "epochs": 1, "learning_rate": 0.0},
        ]
        use_multi = (
            q_act == "MULTI_CANDIDATE"
            and remaining_wall_s >= 60.0
            and primary_family != "engine_v50_verified_lin_ssm"
        )
        eff.update({
            "action": ("MULTI_CANDIDATE" if use_multi else ("TRAIN" if mode_str == "train" else "AUX_ONLY")),
            "reason": f"qwen_proposal:{prop.get('reason', q_act)}",
            "slots": slots if use_multi else slots[:1],
            "qwen_adopted": True,
            "adoption_reason": "adopted_executable_proposal",
        })
        return eff

    eff["adoption_reason"] = f"rule_kept_over_qwen({rule_decision['action']} vs {q_act})"
    return eff


def execute_candidate_stage3(
    rnd,
    parent_ckpt: Path,
    parent_model,
    parent_sha: str,
    fit: dict,
    val: dict,
    cand_dir: Path,
    slot_spec: dict,
    hyp: str,
    *,
    reg_rule: dict | None = None,
    parent_metrics: dict | None = None,
    reuse_validation: bool = False,
    allow_drift_adapt: bool = False,
) -> dict:
    """Execute one Stage 3 candidate with explicit planned vs effective config & true aux_only."""
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    cand_dir.parent.mkdir(parents=True, exist_ok=True)
    before = summary_metrics(metrics(parent_model, val)) if parent_metrics is None else parent_metrics
    t0, cpu0 = time.monotonic(), time.process_time()
    mode = str(slot_spec.get("mode", "aux_only")).lower()
    fam = str(slot_spec["family"])
    rule = reg_rule if reg_rule is not None else trial2_policy.regression_rule_for("C", trial2_policy.load_rule())

    planned_cfg = {
        "mode": mode,
        "family": fam,
        "sampling": slot_spec.get("sampling", "natural"),
        "epochs": int(slot_spec.get("epochs", 1)),
        "learning_rate": float(slot_spec.get("learning_rate", 0.0)),
        "r27_params_override": slot_spec.get("r27_params_override"),
    }

    t_main_w, t_main_c = 0.0, 0.0
    t_aux_w, t_aux_c = 0.0, 0.0
    t_ser_w, t_load_w = 0.0, 0.0
    t_pred_w, t_pred_c = 0.0, 0.0

    try:
        if mode == "aux_only":
            tm0, cm0 = time.perf_counter(), time.process_time()
            cand_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent_ckpt, cand_dir / "checkpoint.npz")
            main_sha = _sha256_file(cand_dir / "checkpoint.npz")
            if main_sha != parent_sha:
                raise ValueError("aux_only main checkpoint copy SHA mismatch")
            main = Model.load(cand_dir / "checkpoint.npz")
            t_main_w, t_main_c = time.perf_counter() - tm0, time.process_time() - cm0
            effective_cfg = {
                "mode": "aux_only",
                "main_updated": False,
                "optimizer_steps_delta": 0,
                "learning_rate": 0.0,
                "epochs": 0,
                "main_checkpoint_sha256": main_sha,
            }
        else:
            tm0, cm0 = time.perf_counter(), time.process_time()
            train_path = Path(getattr(rnd.data, "train_path", None) or getattr(rnd.data, "fit_path"))
            opts = p7_runtime.training_options_p7(rnd.dataset_key, slot_spec)
            train_run(
                rnd.dataset_key, train_path, Path(rnd.data.validation_path),
                cand_dir, resume=parent_ckpt, stage_id=f"s3-{rnd.dataset_key}-r{rnd.round_index:02d}",
                prepared=(fit, val), **opts,
            )
            main = Model.load(cand_dir / "checkpoint.npz")
            main_sha = _sha256_file(cand_dir / "checkpoint.npz")
            t_main_w, t_main_c = time.perf_counter() - tm0, time.process_time() - cm0
            parent_steps = int(parent_model.meta.get("steps", 0))
            cand_steps = int(main.meta.get("steps", 0))
            effective_cfg = {
                "mode": mode,
                "main_updated": main_sha != parent_sha or cand_steps != parent_steps,
                "optimizer_steps_delta": cand_steps - parent_steps,
                "learning_rate": float(opts.get("learning_rate", 0.0)),
                "epochs": int(opts.get("epochs", 1)),
                "main_checkpoint_sha256": main_sha,
            }

        aux_info = {"family": fam, "attached": False, "weight": 0.0}
        model = fast_infer.accelerate_predictor(main)
        code_paths = []
        if fam != "mlp":
            orig_p_env = os.environ.get("CONTEST_R27_PARAMS")
            if slot_spec.get("r27_params_override"):
                base_p = json.loads(orig_p_env) if orig_p_env else {}
                base_p.update(slot_spec["r27_params_override"])
                os.environ["CONTEST_R27_PARAMS"] = json.dumps(base_p)
            ta0, ca0 = time.perf_counter(), time.process_time()
            try:
                built = r27_aux.build_candidate(
                    rnd.dataset_key, main.meta["task"], fit, val, main,
                    family_name=fam, seed=main.meta["seed"], round_index=rnd.round_index,
                    plan={"enabled": True, "reason": f"stage3_{mode}"}, parent_model=parent_model,
                    regression_rule=rule,
                )
            finally:
                if slot_spec.get("r27_params_override"):
                    if orig_p_env is None:
                        os.environ.pop("CONTEST_R27_PARAMS", None)
                    else:
                        os.environ["CONTEST_R27_PARAMS"] = orig_p_env
            t_aux_w, t_aux_c = time.perf_counter() - ta0, time.process_time() - ca0
            aux_info = {
                "family": fam,
                "attached": bool(built["attached"]),
                "weight": float(built["weight"]),
                "reason": built.get("reason"),
            }
            if built["attached"]:
                ts0 = time.perf_counter()
                code_paths = list(save_aux_verified(cand_dir, built))
                t_ser_w = time.perf_counter() - ts0
                tl0 = time.perf_counter()
                model = load_verified_predictor(cand_dir / "checkpoint.npz", strict_aux=True)
                t_load_w = time.perf_counter() - tl0

        tp0, cp0 = time.perf_counter(), time.process_time()
        if reuse_validation:
            model = efficiency.ValidationMemo(model, val["x"])
        after = summary_metrics(metrics(model, val))
        t_pred_w, t_pred_c = time.perf_counter() - tp0, time.process_time() - cp0
        gate_started, gate_cpu = time.monotonic(), time.process_time()
        risk, passed, gate_reason, failed = p7_runtime.evaluate_candidate_p7(
            rnd, parent_model, model, val, before, after, allow_drift_adapt=allow_drift_adapt
        )
        manifest = inspect_aux_manifest(cand_dir)
        return {
            "spec": slot_spec,
            "planned_config": planned_cfg,
            "effective_config": effective_cfg,
            "aux": aux_info,
            "aux_manifest": manifest,
            "parent": before,
            "deployed": after,
            "eligible": bool(passed),
            "gate_reason": gate_reason,
            "failed_checks": failed,
            "hypothesis": hyp,
            "cand_dir": cand_dir,
            "checkpoint": cand_dir / "checkpoint.npz",
            "model": model,
            "code_paths": code_paths,
            "wall_s": round(time.monotonic() - t0, 3),
            "cpu_s": round(time.process_time() - cpu0, 3),
            "timing": {
                "risk_audit_wall_s": round(time.monotonic() - gate_started, 3),
                "risk_audit_cpu_s": round(time.process_time() - gate_cpu, 3),
                "main_train_wall_s": round(t_main_w, 3),
                "main_train_cpu_s": round(t_main_c, 3),
                "aux_train_wall_s": round(t_aux_w, 3),
                "aux_train_cpu_s": round(t_aux_c, 3),
                "train_wall_s": round(t_main_w + t_aux_w, 3),
                "train_cpu_s": round(t_main_c + t_aux_c, 3),
                "serialize_wall_s": round(t_ser_w, 3),
                "load_wall_s": round(t_load_w, 3),
                "predict_val_wall_s": round(t_pred_w, 3),
                "predict_val_cpu_s": round(t_pred_c, 3),
            },
        }
    except Exception as exc:
        return {
            "spec": slot_spec,
            "planned_config": planned_cfg,
            "effective_config": {"mode": mode, "error": f"{type(exc).__name__}: {exc}"},
            "aux": {"family": fam, "attached": False, "weight": 0.0},
            "aux_manifest": {"status": "error", "ok": False, "reason": type(exc).__name__},
            "parent": before,
            "deployed": before,
            "eligible": False,
            "gate_reason": f"candidate_exception:{type(exc).__name__}",
            "failed_checks": ["candidate_exception"],
            "hypothesis": hyp,
            "cand_dir": cand_dir,
            "checkpoint": None,
            "model": parent_model,
            "code_paths": [],
            "wall_s": round(time.monotonic() - t0, 3),
            "cpu_s": round(time.process_time() - cpu0, 3),
        }


def public_diagnosis(parent, fit, val):
    """Measure the incumbent once and retain only aggregate public validation diagnostics."""
    predicted = np.asarray(parent.predict(val["x"]), dtype=float)
    expected = val["y"]
    before = summary_metrics(metrics(SimpleNamespace(meta=parent.meta, predict=lambda _: predicted), val))
    error = predicted - expected

    def rmse(mask):
        return round(float(np.sqrt(np.mean(np.square(error[mask])))), 4)

    groups = np.asarray(val.get("groups") or [None] * len(expected))
    fd = {}
    for name in ("FD001", "FD002", "FD003", "FD004"):
        mask = groups == name
        if np.any(mask):
            fd[name] = {"rows": int(np.sum(mask)), "rmse": rmse(mask)}
    stages = [(f"{lo}-{hi}", (expected >= lo) & (expected < hi))
              for lo, hi in ((0, 25), (25, 75), (75, 150), (150, 250))]
    stages.append(("250+", expected >= 250))
    stage_metrics = {name: rmse(mask) for name, mask in stages if np.any(mask)}
    tail = expected < 75

    regime_shift = {}
    for index, feature_path in enumerate(fit.get("paths") or []):
        parts = json.loads(feature_path)
        if not parts or parts[0] != ["key", "settings"]:
            continue
        training = fit["x"][:, index]
        validation = val["x"][:, index]
        scale = max(float(np.std(training)), 1e-6)
        shift = abs(float(np.mean(validation)) - float(np.mean(training))) / scale
        regime_shift[".".join(str(value) for _, value in parts)] = round(shift, 4)
    return before, {
        "by_fd": fd, "worst_stage": (max(stage_metrics.items(), key=lambda item: item[1]) if stage_metrics else None),
        "tail_rmse_75": rmse(tail) if np.any(tail) else None, "regime_shift": regime_shift,
    }


def prior_decision_evidence(records, host_history, dataset, round_index, *, host_mode):
    """Expose sealed preceding decisions, correlated with the host history on official runs."""
    host_ids = {}
    for item in host_history or []:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        cfg = item.get("configuration") or {}
        declared = cfg.get("experiment_round") or {} if isinstance(cfg, dict) else {}
        r = item.get("round_index", item.get("round", declared.get("round")))
        if type(r) is int and 1 <= r < round_index and declared.get("dataset", dataset) == dataset:
            host_ids.setdefault(r, []).append(item)
    feedback = []
    for entry in records[-4:]:
        r = entry["round"]
        if type(r) is not int or not 1 <= r < round_index or entry.get("dataset") != dataset:
            continue
        matched = host_ids.get(r, [])
        if host_mode and (len(matched) != 1 or (
            matched[0].get("selected_artifact_id") is not None
            and matched[0]["selected_artifact_id"] != entry.get("selected_artifact_id")
        )):
            continue
        scheduler = entry.get("scheduler") or {}
        selected = entry.get("selected_metrics") or {}
        feedback.append({
            "round": r, "evidence_id": matched[0]["id"] if len(matched) == 1 else f"state-{dataset}-r{r:02d}",
            "action": scheduler.get("action"), "selection": entry.get("selection_action"),
            "selected_artifact_id": entry.get("selected_artifact_id"), "public_metrics": selected,
            "risk_gate": entry.get("gate_reason"), "candidates": [
                {"family": (attempt.get("aux") or {}).get("family"),
                 "mode": (attempt.get("effective_config") or {}).get("mode"),
                 "result": (attempt.get("aux") or {}).get("reason")}
                for attempt in entry.get("candidate_configs", [])[:2]
            ],
        })
    return feedback


def run_stage3_round(rnd, **options):
    timing = efficiency.RoundTiming(rnd)
    rpc = getattr(rnd, "_rpc", None)
    status = "failed"
    if rpc is not None:
        rnd._rpc = timing.measure_rpc(rpc)
    try:
        outcome = _run_stage3_round(rnd, timing=timing, **options)
        status = "completed"
        return outcome
    finally:
        if rpc is not None:
            rnd._rpc = rpc
        timing.emit(status)


def _run_stage3_round(
    rnd,
    *,
    primary_family: str = "engine_p9_streamssm_lite_v1",
    fallback_family: str = "engine_p9_lupi_physics_v2",
    use_qwen: bool = True,
    decision_mode: str | None = None,
    qwen_advisor=None,
    forced_slot_mode: str | None = None,
    rich_val: dict | None = None,
    timing: efficiency.RoundTiming,
) -> dict:
    """Complete Stage 3 SDK round entrypoint fixing all Sol P0/P1 issues and separating rule/mock/real Qwen."""
    started = time.monotonic()
    cpu_started = time.process_time()
    dataset = rnd.dataset_key
    mode = os.environ.get("CONTEST_STAGE31_MODE", "baseline")
    reuse_wait = mode in ("wait", "combined", "combined-fast-io")
    tune_schedule = mode in ("schedule", "combined", "combined-fast-io")
    reuse_validation = mode in ("combined", "combined-fast-io")
    eff_decision_mode = decision_mode or (qwen_advisor.mode if qwen_advisor is not None else ("mock_model" if use_qwen else "rule_only"))

    # 1. Verify parent checkpoint, raw Model, and aux manifest BEFORE any WAIT branch
    t_load0 = time.perf_counter()
    with timing.phase("checkpoint_and_aux_identity"):
        parent_ckpt = frozen_sub.parent_checkpoint(rnd)
        parent_sha = frozen_sub.digest(parent_ckpt)
        parent_raw_mlp = Model.load(parent_ckpt)
        parent_aux_manifest = inspect_aux_manifest(parent_ckpt.parent)
        parent_id = rnd.parent.artifact_id
        parent_block = frozen_sub.identity_block(parent_raw_mlp, parent_id, parent_sha)

    with timing.phase("sdk_history"):
        host_history = rnd.history() if hasattr(rnd, "history") else []
        history_ids = list(getattr(rnd, "history_ids", []) or [])

    ws_base = Path("/workspace") if Path("/workspace").is_dir() else None
    with tempfile.TemporaryDirectory(prefix=f"s3-{dataset}-r{int(rnd.round_index):02d}-", dir=ws_base) as ws_tmp:
        ws = Path(ws_tmp)
        with timing.phase("state_restore_and_inheritance"):
            state = rnd.state_workspace(ws / "state")
            prior_records = lineage.prior_decisions(state, dataset, rnd.round_index)
            inheritance = lineage.verify_inheritance(
                prior_records,
                parent_artifact_id=parent_id,
                parent_sha=parent_sha,
                parent_steps=parent_block["steps"],
                parent_optimizer_sha256=parent_block["optimizer_sha256"],
            )
            if prior_records:
                previous_aux = prior_records[-1].get("lineage", {}).get("expected_next_parent_aux")
                if previous_aux is not None and (
                    not parent_aux_manifest["ok"] or previous_aux != parent_aux_manifest["files"]
                ):
                    inheritance.update(status="MISMATCH_SHA", reason="parent_aux_identity_mismatch")

        with timing.phase("public_data_load_and_features"):
            train_path = getattr(rnd.data, "train_path", None) or getattr(rnd.data, "fit_path")
            data_options = {}
            if mode == "combined-fast-io":
                flattener = fast_infer.FastInputFlattener(parent_raw_mlp.meta["paths"])

                def extract_features(inputs):
                    paths, matrix = flattener.extract_row(inputs)
                    return paths, matrix[0]

                data_options["feature_extractor"] = extract_features
            fit = read_dataset(train_path, parent_raw_mlp.meta["task"], parent_raw_mlp.meta["classes"], parent_raw_mlp.meta["paths"], **data_options)
            val = read_dataset(rnd.data.validation_path, parent_raw_mlp.meta["task"], parent_raw_mlp.meta["classes"], parent_raw_mlp.meta["paths"], **data_options)
            if set(fit["ids"]) & set(val["ids"]):
                raise ValueError("FIT and validation IDs overlap")

        # Load verified parent predictor (fallback explicitly recorded if parent aux was corrupted)
        with timing.phase("parent_predictor_load"):
            parent_model = load_verified_predictor(parent_ckpt, strict_aux=False)

        parent_load_wall_s = round(time.perf_counter() - t_load0, 4)

        tp_par0, cp_par0 = time.perf_counter(), time.process_time()
        if reuse_validation:
            parent_model = efficiency.ValidationMemo(parent_model, val["x"])
        mem_path = state / f"s3-memory-{dataset}.json"
        memory = json.loads(mem_path.read_text(encoding="utf-8")) if mem_path.is_file() else {"rounds": []}
        prior_memory = list(memory.get("rounds") or [])
        scope = efficiency.scope_digest(parent_id, parent_sha, parent_aux_manifest.get("files"),
                                        fit.get("sha256"), val.get("sha256"))
        snapshot = efficiency.stable_wait_snapshot(
            memory.get("last_snapshot"), scope, rnd.round_index, inheritance["status"],
            parent_aux_manifest["ok"] and getattr(parent_model, "_stage3_telemetry", {}).get("fallback_count") == 0
        ) if reuse_wait else None
        with timing.phase("public_drift_and_risk_diagnosis"):
            before, public_detail = (snapshot["metrics"], snapshot["details"]) if snapshot else public_diagnosis(parent_model, fit, val)
        parent_pred_wall_s = round(time.perf_counter() - tp_par0, 4)
        parent_pred_cpu_s = round(time.process_time() - cp_par0, 4)

        prev_fit_rows = prior_memory[-1].get("fit_rows") if prior_memory else None
        diag = {
            "fit_rows": int(len(fit["y"])),
            "delta_fit_rows": int(len(fit["y"]) - prev_fit_rows) if prev_fit_rows is not None else int(len(fit["y"])),
            "parent_sha": parent_sha,
            "deployed": before,
            "val_sha256": val.get("sha256"),
            "evidence_id": f"public-{dataset}-r{rnd.round_index:02d}-" + str(val.get("sha256") or "").split(":")[-1][:12],
            **public_detail,
        }
        with timing.phase("runtime_resource_probe"):
            probe = resource_adaptive.probe_runtime_resources()
            adapt = resource_adaptive.decide_stage_execution_plan(None, probe, stage_index=1)
            resource_adaptive.apply_stage_threads(adapt["train_threads"])

        host_wall = getattr(rnd, "wall_seconds", None)
        eff_wall = float(host_wall) if isinstance(host_wall, (int, float)) and not isinstance(host_wall, bool) and host_wall > 0 else 600.0
        deadline = started + eff_wall - min(45.0, eff_wall * 0.15)

        def remaining_wall():
            return deadline - time.monotonic()

        def rule_at(remaining):
            return decide_round_action_stage3(
                dataset=dataset,
                round_index=int(rnd.round_index),
                diag=diag,
                prior_memory=prior_memory,
                inheritance=inheritance,
                parent_aux_manifest=parent_aux_manifest,
                remaining_wall_s=remaining,
                qwen_advice=None,
                primary_family=primary_family,
                fallback_family=fallback_family,
            )

        rem_wall = remaining_wall()
        rule_decision = rule_at(rem_wall)
        fast_wait = bool(snapshot and diag["delta_fit_rows"] == 0 and
                         rule_decision["reason"] == "zero_delta_fit_and_stable_val_after_prior_eval")

        qwen_advice = None
        local_pytrio_call_ids: list[str] = []
        advisory_mode = eff_decision_mode in ("host_qwen", "pytrio_qwen_base", "pytrio_qwen_rag")
        if advisory_mode:
            if eff_decision_mode == "host_qwen":
                qwen_advisor = qa.Stage3QwenAdvisor(mode="host_qwen", round_api=rnd)
            feedback = prior_decision_evidence(
                prior_records, host_history, dataset, rnd.round_index, host_mode=eff_decision_mode == "host_qwen"
            )
            if qwen_advisor is not None:
                with timing.phase("qwen_prepare_rpc_and_parse"):
                    qwen_advice = qwen_advisor.advise(
                        dataset=dataset, round_index=rnd.round_index, diag=diag,
                        prior_memory=feedback,
                        lineage_summary={
                            "status": inheritance["status"], "parent_aux_ok": parent_aux_manifest["ok"],
                            "parent_artifact_id": parent_id, "parent_checkpoint_sha256": parent_sha,
                            "parent_steps": parent_block["steps"], "parent_aux_family": parent_aux_manifest.get("family"),
                            "history_ids": history_ids,
                        },
                        remaining_wall_s=rem_wall, primary_family=primary_family,
                        fallback_family=fallback_family, rule_decision=rule_decision, fast_wait=fast_wait,
                    )

                if eff_decision_mode != "host_qwen" and qwen_advice.get("call_id"):
                    local_pytrio_call_ids.append(qwen_advice["call_id"])
            rem_wall = remaining_wall()
            rule_decision = rule_at(rem_wall)
            recent_waits = [row.get("action") for row in prior_memory[-2:]]
            sched = merge_rule_and_qwen_decision(
                rule_decision=rule_decision, qwen_advice=qwen_advice,
                inheritance=inheritance, parent_aux_manifest=parent_aux_manifest,
                remaining_wall_s=rem_wall, primary_family=primary_family, fallback_family=fallback_family,
                allow_evidence_wait=(rnd.round_index > 1 and diag["delta_fit_rows"] == 0 and recent_waits != ["WAIT", "WAIT"]),
            )
        elif eff_decision_mode == "mock_model" and use_qwen and hasattr(rnd, "model"):
            q_msg = json.dumps(
                {
                    "dataset": dataset,
                    "round": int(rnd.round_index),
                    "fit_rows": diag["fit_rows"],
                    "delta_fit": diag["delta_fit_rows"],
                    "parent_rmse": round(float(before.get("rmse") or 0.0), 4),
                    "rem_wall_s": round(rem_wall, 1),
                    "actions": ["WAIT", "AUX_ONLY", "TRAIN", "MULTI_CANDIDATE"],
                },
                separators=(",", ":"),
            )
            try:
                resp = frozen_sub.observed_call(
                    rnd, "stage3_qwen_diag", rnd.model,
                    [{"role": "user", "content": f"Diagnose C round & suggest action JSON {{\"action\":...,\"reason\":...}}: {q_msg}"}],
                    max_tokens=min(96, int(getattr(rnd, "max_output_tokens", 96))),
                    temperature=0, enable_thinking=False,
                )
                raw_txt = getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else "")
                parsed, _, _ = p7_runtime.parse_json_tolerant(str(raw_txt))
                if isinstance(parsed, dict):
                    qwen_advice = {"decision_mode": "mock_model", "source": "MOCK_FIXTURE", **parsed}
            except Exception as exc:
                qwen_advice = {"decision_mode": "mock_model", "source": "MOCK_FIXTURE", "error": type(exc).__name__}
            sched = decide_round_action_stage3(
                dataset=dataset,
                round_index=int(rnd.round_index),
                diag=diag,
                prior_memory=prior_memory,
                inheritance=inheritance,
                parent_aux_manifest=parent_aux_manifest,
                remaining_wall_s=rem_wall,
                qwen_advice=qwen_advice,
                primary_family=primary_family,
                fallback_family=fallback_family,
            )
        else:
            sched = dict(rule_decision)

        if forced_slot_mode and sched.get("slots"):
            for s in sched["slots"]:
                if forced_slot_mode == "near_freeze_lr1e9":
                    s["mode"] = "near_freeze_lr1e9"
                    s["epochs"] = 1
                    s["learning_rate"] = 1e-9
                else:
                    s["mode"] = forced_slot_mode

        candidates = []
        selected_id, selected_block, selected_metrics, selection_action = parent_id, None, before, "KEEP"
        candidate_id, candidate_sha, host_metrics, gate_reason = None, None, None, sched["reason"]
        passed = False
        rollback = {"eligible": False, "reason": "not_evaluated"}
        submission_ack = None
        winning_cand = None
        host_attempts = []
        slot2_skipped_reason = None
        limits_obj = getattr(rnd, "limits", None) or {}

        def cap(default, *keys):
            return min((default, *(limits_obj[key] for key in keys
                                  if type(limits_obj.get(key)) is int and limits_obj[key] >= 0)))

        candidate_count_cap = cap(2, "max_candidates", "max_candidates_per_round", "candidates_per_round", "candidate_count")
        candidate_round_bytes = cap(2 * BYTE_LIMIT, "candidate_upload_bytes_per_round")
        candidate_bytes_used = 0
        schedule_skips = []
        tested_no_gain = {
            attempt["signature"] for entry in prior_memory for attempt in entry.get("attempts", [])
            if attempt.get("signature") and attempt.get("gate_reason") == "public_guard_rejected"
            and not attempt.get("eligible") and attempt.get("deterministic_reject")
        }
        rule = trial2_policy.regression_rule_for("C", trial2_policy.load_rule())

        if sched["action"] in ("AUX_ONLY", "TRAIN", "MULTI_CANDIDATE"):
            for si, slot_spec in enumerate(sched["slots"], start=1):
                if len(host_attempts) >= candidate_count_cap or candidate_bytes_used >= candidate_round_bytes:
                    gate_reason = "candidate_round_limit"
                    if si == 2:
                        slot2_skipped_reason = gate_reason
                    break
                if eff_decision_mode == "host_qwen" and remaining_wall() < MIN_SLOT_WALL_SECONDS[si - 1]:
                    gate_reason = f"insufficient_wall_before_slot_{si}"
                    if si == 2:
                        slot2_skipped_reason = gate_reason
                    break
                if (
                    si == 2
                    and slot2_skipped_reason is None
                    and not host_attempts
                    and slot_spec.get("family") == "engine_p9_lupi_physics_v2"
                    and float(before.get("rmse") or 999.0) < 42.0
                ):
                    slot2_skipped_reason = "stateless_fallback_cannot_beat_strong_local_incumbent"
                    continue
                signature = efficiency.proposal_signature(scope, slot_spec, adapt["train_threads"]) if tune_schedule else None
                if signature and signature in tested_no_gain:
                    schedule_skips.append({"slot": si, "reason": "identical_scope_verified_rejection", "signature": signature})
                    continue
                allow_c_adapt = bool(
                    diag["delta_fit_rows"] >= 500
                    and rnd.round_index > 1
                )
                with timing.phase("candidate_fit_validation_and_risk"):
                    cand = execute_candidate_stage3(
                        rnd, parent_ckpt, parent_model, parent_sha, fit, val,
                        ws / f"cand-{si}", slot_spec, f"Stage3 {sched['action']} slot {si}: {slot_spec['family']}",
                        parent_metrics=before if reuse_validation else None, reuse_validation=reuse_validation,
                        allow_drift_adapt=allow_c_adapt,
                    )

                cand["signature"] = signature
                cand["deterministic_reject"] = (
                    not cand["eligible"] and cand["gate_reason"] == "public_guard_rejected"
                    and cand["effective_config"].get("mode") == "aux_only"
                )
                candidates.append(cand)
                gate_reason = cand["gate_reason"]
                if not cand["eligible"]:
                    continue

                spec, cand_dir = cand["spec"], cand["cand_dir"]
                max_files_lim = cap(64, "artifact_files", "candidate_files")
                max_bytes_lim = min(cap(BYTE_LIMIT, "artifact_bytes"), candidate_round_bytes - candidate_bytes_used)
                cand_files = [fp for fp in cand_dir.rglob("*") if fp.is_file()]
                cand_bytes = sum(int(fp.stat().st_size) for fp in cand_files)
                if len(cand_files) > max_files_lim or cand_bytes > max_bytes_lim:
                    gate_reason = f"artifact_limit_exceeded:files={len(cand_files)}/{max_files_lim},bytes={cand_bytes}/{max_bytes_lim}"
                    cand["eligible"] = False
                    cand["gate_reason"] = gate_reason
                    cand["failed_checks"] = list(cand.get("failed_checks") or []) + ["artifact_limit"]
                    continue
                c_sha = _sha256_file(cand["checkpoint"])
                cfg = {
                    "planned_config": cand["planned_config"],
                    "effective_config": cand["effective_config"],
                    "aux": cand["aux"],
                    "aux_manifest": cand["aux_manifest"],
                    "local_parent": before,
                    "local_candidate": cand["deployed"],
                    "parent_checkpoint_sha256": parent_sha,
                    "checkpoint_sha256": c_sha,
                }
                candidate_bytes_used += cand_bytes
                with timing.phase("candidate_upload_and_host_scoring"):
                    sub = frozen_sub.observed_call(
                        rnd, f"host_submit_{spec['family']}", rnd.submit_candidate,
                        cand_dir, hypothesis=cand["hypothesis"],
                        change_summary=f"Stage3 {cand['effective_config']['mode']} {spec['family']} w={cand['aux']['weight']}",
                        configuration=cfg, seed=int(cand["model"].meta["seed"]),
                        checkpoint_paths=["checkpoint.npz"], code_paths=list(cand["code_paths"]),
                        predict_argv=list(C_PREDICT_ARGV),
                    )

                submission_ack = frozen_sub.ack_summary(sub)
                cid = sub["artifact_id"]
                raw_m = (sub.get("summary") or {}).get("metrics") if isinstance(sub.get("summary"), dict) else None
                h_met = summary_metrics(raw_m)
                host_ok, g_reason = candidate_guard(
                    dataset, before, cand["deployed"], h_met,
                    mae_tradeoff=rule.get("mae_tradeoff"), allow_drift_adapt=allow_c_adapt,
                )
                host_attempts.append({"artifact_id": cid, "family": spec["family"], "host_ok": bool(host_ok), "reason": g_reason, "host_metrics": h_met})
                candidate_id, candidate_sha, host_metrics, gate_reason = cid, c_sha, h_met, g_reason
                if host_ok:
                    passed = True
                    winning_cand = cand
                    selected_id, selection_action = cid, "PROMOTE"
                    selected_metrics = h_met or cand["deployed"]
                    cand_id_block = frozen_sub.identity_block(Model.load(cand["checkpoint"]), cid, c_sha)
                    selected_block = lineage.selected_lineage(
                        selected_id=cid, parent_id=parent_id, parent_identity=parent_block,
                        candidate_id=cid, candidate_identity=cand_id_block, rollback={},
                    )
                    break

        if not passed and (
            sched["action"] == "FALLBACK"
            or gate_reason in (*frozen_sub.ROLLBACK_ELIGIBLE_REASONS, "per_device_degradation", "host_local_metrics_disagree")
        ):
            with timing.phase("rollback_restore_and_validation"):
                rollback = frozen_sub.check_rollback(rnd, prior_records, ws, before)

            if rollback.get("eligible"):
                restored_aux = inspect_aux_manifest(ws / "rollback")
                rollback["aux_manifest"] = restored_aux
                predecessor = next((record for record in reversed(prior_records)
                                    if record.get("candidate_artifact_id") == record.get("selected_artifact_id") == parent_id), {})
                recorded_aux = predecessor.get("lineage", {}).get("parent_aux_manifest", {}).get("files")
                if not restored_aux["ok"] or (recorded_aux is not None and recorded_aux != restored_aux["files"]):
                    rollback.update(eligible=False, reason="rollback_aux_identity_mismatch")
                else:
                    selected_id, selection_action = rollback["artifact_id"], "ROLLBACK"
                    selected_metrics = rollback.get("local_public_metrics") or before

        if selected_block is None:
            selected_block = lineage.selected_lineage(
                selected_id=selected_id, parent_id=parent_id, parent_identity=parent_block,
                candidate_id=candidate_id, candidate_identity=None, rollback=rollback,
            )
        expected_next = lineage.expected_next_parent_block(selected_block)
        selected_aux = parent_aux_manifest
        if winning_cand is not None:
            selected_aux = inspect_aux_manifest(winning_cand["cand_dir"])
        elif selection_action == "ROLLBACK":
            selected_aux = rollback["aux_manifest"]
        if not selected_aux["ok"] or inheritance.get("reason") == "parent_aux_identity_mismatch":
            if selection_action == "KEEP":
                previous_aux = prior_records[-1].get("lineage", {}).get("expected_next_parent_aux") if prior_records else None
                if previous_aux is not None:
                    selected_aux = {"files": previous_aux}
        lineage_block = {
            "format": lineage.FORMAT,
            "parent": parent_block,
            "parent_aux_manifest": parent_aux_manifest,
            "selected": selected_block,
            "expected_next_parent": expected_next,
            "expected_next_parent_aux": selected_aux.get("files", {}),
            "inheritance": inheritance,
            "rollback": {k: v for k, v in rollback.items() if k != "identity"} if isinstance(rollback, dict) else rollback,
        }

        prior_memory.append({
            "round": int(rnd.round_index),
            "promoted": selection_action == "PROMOTE",
            "fit_rows": diag["fit_rows"],
            "val_rmse": before.get("rmse"),
            "parent_sha": parent_sha,
            "action": sched["action"],
            "attempts": [
                {"family": c["spec"]["family"], "mode": c["effective_config"].get("mode"), "eligible": c["eligible"],
                 "gate_reason": c["gate_reason"], "signature": c["signature"],
                 "deterministic_reject": c["deterministic_reject"]}
                for c in candidates
            ],
        })
        mem_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry = getattr(parent_model, "_stage3_telemetry", {})
        stable = (
            selection_action == "KEEP" and sched["action"] == "WAIT"
            and sched["reason"] == "zero_delta_fit_and_stable_val_after_prior_eval"
            and inheritance["status"] == "MATCH" and not candidates and not schedule_skips
            and parent_aux_manifest["ok"] and telemetry.get("fallback_count") == 0
            and efficiency.agreed_stable_wait(qwen_advice)
            and set(public_detail.get("by_fd", {})) == {"FD001", "FD002", "FD003", "FD004"}
            and public_detail.get("worst_stage") is not None and public_detail.get("tail_rmse_75") is not None
        )
        frozen_sub.write_json(mem_path, {"rounds": prior_memory[-8:], "last_snapshot": {
            "round": rnd.round_index, "scope": scope, "action": sched["action"], "stable": stable,
            "diagnostics": {"metrics": before, "details": public_detail},
        }})

        agg_timing = {
            "parent_load_wall_s": parent_load_wall_s,
            "parent_predict_val_wall_s": parent_pred_wall_s,
            "parent_predict_val_cpu_s": parent_pred_cpu_s,
            "train_wall_s": round(sum((c.get("timing") or {}).get("train_wall_s", 0.0) for c in candidates), 3),
            "train_cpu_s": round(sum((c.get("timing") or {}).get("train_cpu_s", 0.0) for c in candidates), 3),
            "serialize_wall_s": round(sum((c.get("timing") or {}).get("serialize_wall_s", 0.0) for c in candidates), 3),
            "load_wall_s": round(parent_load_wall_s + sum((c.get("timing") or {}).get("load_wall_s", 0.0) for c in candidates), 3),
            "predict_val_wall_s": round(parent_pred_wall_s + sum((c.get("timing") or {}).get("predict_val_wall_s", 0.0) for c in candidates), 3),
            "predict_val_cpu_s": round(parent_pred_cpu_s + sum((c.get("timing") or {}).get("predict_val_cpu_s", 0.0) for c in candidates), 3),
            "round_wall_s": round(time.monotonic() - started, 3),
            "round_cpu_s": round(time.process_time() - cpu_started, 3),
        }

        record_dir = state / f"{dataset}-r{int(rnd.round_index):02d}"
        record_dir.mkdir(parents=True, exist_ok=True)
        decision_record = {
            "dataset": dataset,
            "round": int(rnd.round_index),
            "decision_mode": eff_decision_mode,
            "rule_decision": rule_decision,
            "qwen_advice": qwen_advice,
            "scheduler": sched,
            "degraded_to_rule": bool(qwen_advice.get("degraded_to_rule")) if isinstance(qwen_advice, dict) else False,
            "slot2_skipped_reason": slot2_skipped_reason,
            "efficiency_mode": mode,
            "fast_wait_review": fast_wait,
            "validation_diagnostic_reused": bool(snapshot),
            "validation_memo_hits": getattr(parent_model, "hits", 0) if reuse_validation else 0,
            "schedule_skips": schedule_skips,
            "parent_artifact_id": parent_id,
            "parent_checkpoint_sha256": parent_sha,
            "parent_telemetry": getattr(parent_model, "_stage3_telemetry", {}),
            "candidate_artifact_id": candidate_id,
            "checkpoint_sha256": candidate_sha,
            "selected_artifact_id": selected_id,
            "selection_action": selection_action,
            "rollback": lineage_block["rollback"],
            "deterministic_guard_passed": passed,
            "gate_reason": gate_reason,
            "host_attempts": host_attempts,
            "candidate_configs": [
                {"family": c["spec"]["family"], "planned_config": c["planned_config"], "effective_config": c["effective_config"], "aux": c["aux"], "timing": c.get("timing")}
                for c in candidates
            ],
            "local_public_parent": before,
            "local_public_candidate": winning_cand["deployed"] if winning_cand else None,
            "selected_metrics": selected_metrics,
            "host_public_candidate": host_metrics,
            "submission_ack": submission_ack,
            "lineage": lineage_block,
            "local_pytrio_call_ids": local_pytrio_call_ids,
            "resources": {
                "wall_seconds": agg_timing["round_wall_s"],
                "process_cpu_seconds": agg_timing["round_cpu_s"],
                "model_calls": len(getattr(rnd, "call_ids", []) or []),
                "local_pytrio_calls": len(local_pytrio_call_ids),
                "timing": agg_timing,
            },
        }
        frozen_sub.write_json(record_dir / "decision.json", decision_record)
        if eff_decision_mode == "host_qwen" and not rnd.call_ids:
            raise HarnessError("MODEL_CALL_REQUIRED", "No resolved host model receipt under the round budget")
        state_files = [path for path in state.rglob("*") if path.is_file()]
        state_bytes = sum(path.stat().st_size for path in state_files)
        if len(state_files) > cap(64, "state_files") or state_bytes > cap(
            BYTE_LIMIT, "state_bytes", "state_upload_bytes_per_round"
        ):
            raise HarnessError("ARTIFACT_LIMIT", "Stage 3 lineage state exceeds the round capacity")
        with timing.phase("sdk_state_upload"):
            frozen_sub.observed_call(rnd, "state_upload", rnd.save_state, state)

        with timing.phase("sdk_finish_ack"):
            frozen_sub.finish_round(
                rnd,
                selected=selected_block,
                hypothesis=f"Stage3 {sched['action']} -> {selection_action}",
                change_summary=f"Mode={eff_decision_mode} Action={sched['action']} selection={selection_action} reason={gate_reason}",
                reason=f"Stage3 {sched['action']}: {sched['reason']}; inheritance={inheritance['status']}",
                configuration={
                    "policy": "p9_c_stage3_harness",
                    "decision_mode": eff_decision_mode,
                    "scheduler_action": sched["action"],
                    "selection_action": selection_action,
                    "local_pytrio_call_ids": local_pytrio_call_ids,
                    "lineage": frozen_sub.compact_lineage(lineage_block),
                    "resources": {"wall_seconds": agg_timing["round_wall_s"], "process_cpu_seconds": agg_timing["round_cpu_s"]},
                },
                seed=int(parent_raw_mlp.meta.get("seed", 42)),
                history_ids=history_ids,
                model_call_ids=list(getattr(rnd, "call_ids", []) or []),
                expected_next_parent=expected_next,
                training_action="TRAIN" if candidates else "WAIT",
                extra={"parent_artifact_id": parent_id, "candidate_artifact_id": candidate_id},
            )

        return decision_record
