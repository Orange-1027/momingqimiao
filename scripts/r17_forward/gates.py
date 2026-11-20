"""Production decision/gate contracts for the R17 forward evaluation.

* ``RndShim`` supplies exactly the official SDK 1.0.4 ``Round`` fields that
  ``platform_sdk/training_strategy.py`` and ``platform_sdk/trial2_policy.py``
  read (dataset_key / round_index / data.*_path / parent.checkpoint_sha256 /
  max_output_tokens / model_name / model()).
* The gate always calls the production ``trial2_policy.gas_risk`` (A) or
  ``trial2_policy.regression_risk`` (B/C); no local re-implementation.
* The analysis call always calls the production
  ``training_strategy.recommend_training`` (public_evidence -> evidence_catalog
  -> strategy_prompt -> strategy_response).  No prompt is re-authored here.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from common import (EVIDENCE, MODEL_27B, MODEL_4B, canonical_json,
                    checkpoint_sha256, sha256_text, train_projection_path,
                    validation_path)
import training_strategy
import trial2_policy
from baselines.model import Model


class ShimError(RuntimeError):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code


class ModelReceiptLike:
    """Same duck type as ``contest_harness.round.ModelReceipt``."""

    def __init__(self, call_id: str, response: dict) -> None:
        self.call_id = str(call_id)
        self.response = dict(response)

    @property
    def text(self):
        try:
            content = self.response["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError):
            return None
        return content if isinstance(content, str) else None


class RndShim:
    """Local stand-in exposing only the host fields production code reads."""

    def __init__(self, *, task: str, round_index: int, parent_checkpoint: Path,
                 model_name: str = MODEL_27B, max_output_tokens: int = 65536,
                 train_path: Path | None = None) -> None:
        self.dataset_key = task
        self.round_index = int(round_index)
        self.model_name = model_name
        self.max_output_tokens = int(max_output_tokens)
        self.data = SimpleNamespace(validation_path=str(validation_path(task)),
                                    train_path=str(train_path or validation_path(task)))
        self.parent = SimpleNamespace(checkpoint_sha256=checkpoint_sha256(parent_checkpoint))
        self.limits = {}
        self.frame = {}
        self.wall_seconds = None
        self.calls = []

    def model(self, messages, **options):
        raise ShimError("MODEL_UNAVAILABLE", "offline shim: no gateway in this process")


def bounded_gate(result: dict) -> dict:
    """Keep the gate record bounded but never hide the decision channel."""
    keep = ("passed", "decision", "decision_reason", "decision_failed", "gate_version",
            "projection", "rule_gate_version", "parent", "candidate")
    out = {key: result.get(key) for key in keep if key in result}
    v1 = result.get("v1_compat") or {}
    out["v1_compat"] = {"gate_version": v1.get("gate_version"), "passed": v1.get("passed")}
    layer1 = result.get("layer1_legality") or {}
    out["layer1_legality"] = {"passed": layer1.get("passed"),
                              "failed": layer1.get("failed", [])}
    layer2 = result.get("layer2_adequacy") or {}
    out["layer2_adequacy"] = {"passed": layer2.get("passed"),
                              "verdict": layer2.get("verdict"),
                              "total_support": layer2.get("total_support"),
                              "min_total": layer2.get("min_total"),
                              "insufficient_classes": layer2.get("insufficient_classes", []),
                              "insufficient_strata": layer2.get("insufficient_strata", [])}
    layer3 = result.get("layer3_performance") or {}
    out["layer3_performance"] = {"passed": layer3.get("passed"),
                                 "checks": layer3.get("checks"),
                                 "failed": layer3.get("failed", [])}
    if "legal_layer1" in result:
        out["legal_layer1"] = {"passed": (result["legal_layer1"] or {}).get("passed"),
                               "failed": (result["legal_layer1"] or {}).get("failed", [])}
    out["checks"] = result.get("checks")
    return out


def production_gate(task: str, parent_checkpoint: Path, candidate_checkpoint: Path,
                    round_index: int, train_jsonl: Path) -> dict:
    parent = Model.load(parent_checkpoint)
    candidate = Model.load(candidate_checkpoint)
    rnd = RndShim(task=task, round_index=round_index,
                  parent_checkpoint=parent_checkpoint, train_path=train_jsonl)
    if task == "A":
        result = trial2_policy.gas_risk(rnd, parent, candidate)
    else:
        result = trial2_policy.regression_risk(rnd, parent, candidate)
    return bounded_gate(result)


def public_evidence(task: str, parent_checkpoint: Path, round_index: int,
                    previous: dict | None, recent_outcomes: list) -> dict:
    """Call the production public_evidence + evidence_catalog (no model call)."""
    rnd = RndShim(task=task, round_index=round_index,
                  parent_checkpoint=parent_checkpoint)
    evidence, allowed, snapshot, seed = training_strategy.public_evidence(
        rnd, parent_checkpoint, previous)
    if recent_outcomes:
        evidence["history"] = {"observations": list(recent_outcomes),
                               "paired_counterfactual": False}
    catalog = training_strategy.evidence_catalog(evidence, allowed)
    return {"task": task, "round": round_index, "evidence": evidence,
            "allowed_drift_types": allowed, "evidence_catalog": catalog,
            "snapshot": snapshot, "seed": seed,
            "evidence_sha256": sha256_text(canonical_json(evidence)),
            "catalog_sha256": sha256_text(canonical_json(catalog))}


def decision_prompt(evidence: dict, options_text: list) -> str:
    """Verbatim production selection prompt (contest_submission.py:950-956)."""
    return ("请选择有证据支持的动作。KEEP 保留父模型，PROMOTE 采用本轮候选，"
            "ROLLBACK 采用已验证前任。仅输出以下一个 JSON 对象\n"
            + " 或 ".join(options_text) + "\n"
            + json.dumps(evidence, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def bounded_evidence(task: str, evidence: dict) -> dict:
    """Bounded copy of production evidence for the selection-call prompt.

    contest_submission passes its own bounded ``evidence`` dict; this mirrors the
    same bounded fields (never the full layered gate bodies).
    """
    keep = ("dataset", "round", "primary_metric", "history_records_read",
            "recent_round_outcomes", "local_public_parent", "local_public_candidate",
            "host_public_candidate", "deterministic_guard_passed",
            "candidate_guard_reason", "candidate_guard_reason_raw",
            "inheritance_status", "projection", "training_steps", "rollback")
    out = {key: evidence.get(key) for key in keep if key in evidence}
    return out


def model_paths_sha(task: str) -> dict:
    from common import parent_checkpoint_path

    model = Model.load(parent_checkpoint_path(task))
    return {"paths": list(model.meta["paths"]), "classes": model.meta.get("classes"),
            "task": model.meta["task"]}
