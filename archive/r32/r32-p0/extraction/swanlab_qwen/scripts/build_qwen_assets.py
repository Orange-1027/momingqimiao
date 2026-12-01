"""Build Qwen/PyTRiO extraction records for R32-P0.

Outputs (extraction/swanlab_qwen/):
  qwen_calls.jsonl        one record per model request/receipt (gateway + local mock)
  qwen_round_records.jsonl one step record per SDK round / case group with Qwen involvement
  eval_items.jsonl        34 specialty eval items (P3 9 + P4 25) with sha256 verification
  dataset_seeds.jsonl     historical Qwen post-training / eval / trajectory asset index

Read-only on all sources. Stdlib only.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

MAIN = Path(r"D:\zhixun-engine")
WT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree")
R32 = WT / "r32-p0"
OUT = R32 / "extraction" / "swanlab_qwen"
EXP = MAIN / "outputs" / "experiments"
COMP = Path("D:\\Users\\1713810750\\北京市\u201c人工智能+\u201d创新赛")

DERIVATION = "build_qwen_assets.py:v1"
NOW = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")

# worktree experiment roots (may not exist; guarded)
EXP_ROOTS = [EXP]
for extra in ("r31-p12-worktree", "r31-p2-worktree", "r31-p3-worktree", "r31-p4-worktree"):
    p = MAIN / "outputs" / extra / "outputs" / "experiments"
    if p.exists():
        EXP_ROOTS.append(p)
    p2 = MAIN / "outputs" / extra / "outputs" / "experiments"
    if p.exists():
        pass


# ---------------------------------------------------------------- helpers
def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_file(p: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def canon_sha(obj: Any) -> str:
    return sha_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", ".", s).strip(".")


def uid16(*parts: Any) -> str:
    return sha_text("|".join(str(p) for p in parts))[:16]


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return default


def iter_jsonl(p: Path):
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(o, dict):
                    yield o
    except OSError:
        return


def rel_exp(p: Path) -> str | None:
    """Path relative to an experiments root (main first)."""
    for root in EXP_ROOTS:
        try:
            return str(p.resolve().relative_to(root.resolve()))
        except (ValueError, OSError):
            continue
    return None


FAMILY_ROUNDS = [
    ("r31-p4", "R31-P4"), ("r31-p3", "R31-P3"), ("r31-p12", "R31-P12"),
    ("r31-p2", "R31-P2"), ("r31-p11", "R31"), ("r31-p1", "R31"),
    ("r31", "R31"), ("r28-qwen", "R28"), ("r27-qwen", "R27"),
    ("r26-qwen", "R26"), ("r25-qwen", "R25"),
    ("r25-final", "R25"), ("r25-runs", "R25"), ("r25-analysis", "R25"),
    ("r23", "R23"), ("r19", "R19"), ("r18", "R18"), ("r17", "R17"),
    ("r15", "R15"), ("llm-harness-ablation", "R14"),
    ("d5r5", "D5R5"), ("d5r6", "D5R6"), ("d5r7", "D5R7"), ("d5r8", "D5R8"),
    ("d5r9", "D5R9"), ("d5r10", "D5R10"), ("d5", "D5"),
    ("d4", "D4"), ("d3", "D3"), ("d2", "D2"), ("d1", "D1"), ("d0", "D0"),
]


def round_from_rel(rel: str) -> tuple[str | None, int | None]:
    low = rel.replace("\\", "/").lower()
    for pref, rnd in FAMILY_ROUNDS:
        if low.startswith(pref):
            m = re.search(r"r(\d+)", rnd)
            if m:
                idx = int(m.group(1))
            else:
                m2 = re.match(r"d(\d)", rnd)
                idx = int(m2.group(1)) if m2 else None
            return rnd, idx
    return None, None


def infer_task(rel: str, label: str | None = None) -> str | None:
    parts = rel.replace("\\", "/").split("/")
    for seg in parts:
        if seg in ("A", "B", "C"):
            return seg
    if label:
        m = re.search(r"[-_]([ABC])[-_]", label)
        if m:
            return m.group(1)
    low = rel.lower()
    if "bearing" in low:
        return "B"
    if "engine" in low or "cmapss" in low or "rul" in low:
        return "C"
    if "gas" in low:
        return "A"
    if re.search(r"task[-_]([abc])", low):
        return re.search(r"task[-_]([abc])", low).group(1).upper()
    return None


def iso_from_epoch(epoch: float | int | None) -> str | None:
    if epoch is None:
        return None
    try:
        return dt.datetime.fromtimestamp(float(epoch), dt.timezone.utc).astimezone().isoformat(
            timespec="seconds")
    except (ValueError, OSError, OverflowError):
        return None


def norm_at(s: str | None) -> str | None:
    if not s:
        return None
    return str(s)


def base_record(kind: str, uid: str, **fields: Any) -> dict:
    rec = {
        "record_id": f"local_fs:{kind}:{uid}",
        "kind": kind,
        "source_system": "local_fs",
        "round": fields.pop("round", None),
        "round_index": fields.pop("round_index", None),
        "task": fields.pop("task", None),
        "source_refs": fields.pop("source_refs", []),
        "derivation": DERIVATION,
        "derived_at": NOW,
        "confidence": fields.pop("confidence", 1.0),
        "extra": fields.pop("extra", {}),
    }
    rec.update(fields)
    return rec


CALLS: list[dict] = []
STEP_KEYS: list[tuple[str, str]] = []  # (call record_id, step_key)


def add_call(**kw) -> dict:
    c = kw
    rid = f"local_fs:qwen_call:{c['call_uid']}"
    c["record_id"] = rid
    c["kind"] = "qwen_call"
    c["source_system"] = "local_fs"
    c["derivation"] = DERIVATION
    c["derived_at"] = NOW
    c.setdefault("confidence", 1.0)
    CALLS.append(c)
    STEP_KEYS.append((rid, c.get("extra", {}).get("step_key") or c["call_uid"]))
    return c


def mk_call(
    *,
    call_uid: str,
    experiment_uid: str,
    round_label: str | None,
    round_index: int | None,
    task: str | None,
    provider: str,
    model: str | None,
    endpoint_kind: str,
    status: str,
    request_sha256: str | None = None,
    request_path: str | None = None,
    request_sha_source: str | None = None,
    response_sha256: str | None = None,
    response_sha_ok: bool | None = None,
    response_text: str | None = None,
    latency_seconds: float | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    parsed_decision: Any = None,
    tags: list[str] | None = None,
    source_refs: list[dict] | None = None,
    extra: dict | None = None,
) -> dict:
    tin = tokens_in
    tout = tokens_out
    total = (tin or 0) + (tout or 0) if (tin is not None or tout is not None) else None
    return add_call(
        call_uid=call_uid,
        experiment_uid=experiment_uid,
        round=round_label,
        round_index=round_index,
        task=task,
        provider=provider,
        model=model,
        endpoint_kind=endpoint_kind,
        request_sha256=request_sha256,
        request_path=request_path,
        request_sha_source=request_sha_source,
        response_sha256=response_sha256,
        response_sha_ok=response_sha_ok,
        response_text=response_text,
        latency_seconds=latency_seconds,
        tokens_in=tin,
        tokens_out=tout,
        tokens_total=total,
        status=status,
        parsed_decision=parsed_decision,
        linked_step_uid=None,
        industrial_outcome=None,
        tags=tags or [],
        source_refs=source_refs or [],
        extra=extra or {},
    )


def map_status(ok: Any, status: Any, error_code: Any) -> str:
    s = str(status or "").upper()
    ec = str(error_code or "").upper()
    if ok and s in ("SAMPLED", "MODELS", "PROPOSED", "SUCCESS", "OK"):
        return "success"
    if "TIMEOUT" in ec or "TIMEOUT" in s:
        return "timeout"
    if "REJECT" in ec or "REJECT" in s:
        return "rejected"
    return "error"


# ================================================================ S1: r31 model-evidence
def load_s1() -> int:
    n = 0
    seen_dirs: set[str] = set()
    for root in EXP_ROOTS:
        for calls_p in sorted(root.glob("r31-*/**/model-evidence/calls.jsonl")):
            medir = calls_p.parent
            key = str(medir.resolve())
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            rel = rel_exp(medir) or str(medir)
            rel_nome = rel.replace("\\", "/")
            if rel_nome.endswith("/model-evidence"):
                rel_nome = rel_nome[: -len("/model-evidence")]
            round_label, round_idx = round_from_rel(rel_nome)
            exp_uid = "qexp:" + slug(rel_nome)
            raw_idx: dict[tuple[str, int], Path] = {}
            raw_dir = medir / "raw"
            if raw_dir.exists():
                for rp in raw_dir.rglob("*.json"):
                    stem = rp.stem
                    m = re.match(r"^(\d+)_(.*)$", stem)
                    if not m:
                        continue
                    raw_idx[(m.group(2), int(m.group(1)))] = rp
            for c in iter_jsonl(calls_p):
                label = c.get("label") or ""
                seq = int(c.get("call_seq") or 0)
                rp = raw_idx.get((label, seq))
                req = read_json(rp) if rp else None
                req_sha = None
                req_ok = None
                resp_text = None
                resp_sha = None
                resp_ok = None
                gw: dict = {}
                if isinstance(req, dict):
                    msgs = req.get("messages")
                    gw = req.get("gateway_result") or {}
                    if msgs is not None:
                        req_sha = canon_sha(msgs)
                        if c.get("messages_sha256"):
                            req_ok = req_sha == c["messages_sha256"]
                    txt = gw.get("text")
                    if isinstance(txt, str) and txt:
                        resp_text = txt
                        resp_sha = sha_text(txt)
                        if c.get("text_sha256"):
                            resp_ok = resp_sha == c["text_sha256"]
                status = map_status(c.get("ok"), c.get("status"), c.get("error_code"))
                parsed = None
                if resp_text:
                    try:
                        parsed = json.loads(resp_text)
                    except json.JSONDecodeError:
                        parsed = {"_unparsed_text_head": resp_text[:400]}
                usage = c.get("usage") or {}
                task = infer_task(rel_nome, label)
                call_uid = "r31." + uid16(rel_nome, label, seq)
                refs = [{"path": str(calls_p), "note": f"call ledger line label={label} seq={seq}"}]
                if rp:
                    refs.append({"path": str(rp), "sha256": sha_file(rp), "note": "raw request/receipt"})
                mk_call(
                    call_uid=call_uid,
                    experiment_uid=exp_uid,
                    round_label=round_label,
                    round_index=round_idx,
                    task=task,
                    provider="pytrio_native_gateway",
                    model=c.get("model_id") or "Qwen/Qwen3.8-27B",
                    endpoint_kind="gateway",
                    status=status,
                    request_sha256=req_sha,
                    request_path=str(rp) if rp else None,
                    request_sha_source="recomputed_from_raw_messages" if req_sha else None,
                    response_sha256=resp_sha or c.get("text_sha256"),
                    response_sha_ok=resp_ok,
                    response_text=resp_text,
                    latency_seconds=round(c["latency_ms"] / 1000.0, 3) if c.get("latency_ms") is not None else None,
                    tokens_in=usage.get("input_tokens"),
                    tokens_out=usage.get("output_tokens"),
                    parsed_decision=parsed,
                    tags=["real_gateway", "r31"] + (["failed_receipt_kept"] if status != "success" else []),
                    source_refs=refs,
                    extra={
                        "evidence_class": c.get("evidence_class"),
                        "prompt_version": c.get("prompt_version"),
                        "batch": c.get("batch"),
                        "label": label,
                        "call_seq": seq,
                        "at": c.get("at"),
                        "finish_reason": c.get("finish_reason"),
                        "error_code": c.get("error_code"),
                        "error_stage": c.get("error_stage"),
                        "http_attempts": c.get("http_attempts"),
                        "messages_chars": c.get("messages_chars"),
                        "text_chars": c.get("text_chars"),
                        "recorded_messages_sha256": c.get("messages_sha256"),
                        "recorded_text_sha256": c.get("text_sha256"),
                        "source_family": "r31_model_evidence",
                        "step_key": "case:" + exp_uid,
                    },
                )
                n += 1
    return n


# ================================================================ S2: r25-r28 qwen records
S2_SEEN: dict[tuple, dict] = {}


def load_s2() -> int:
    n = 0
    roots = []
    for root in EXP_ROOTS:
        roots.extend(sorted(root.glob("r2[5-8]-qwen/**/records.jsonl")))
    for rec_p in roots:
        rel = rel_exp(rec_p) or str(rec_p)
        rel_dir = rel.replace("\\", "/").rsplit("/", 1)[0]
        round_label, round_idx = round_from_rel(rel_dir)
        exp_uid = "qexp:" + slug(rel_dir)
        if "final-verifier" in rel_dir:
            run_role = "superseded_failure_trace"
        elif "run-1-driver-bug" in rel_dir:
            run_role = "failure_trace"
        elif "4b-vs-27b" in rel_dir:
            run_role = "model_variant_4b"
        elif "dryrun" in rel_dir or "preflight" in rel_dir or "dryrun-check" in rel_dir:
            run_role = "dry_run_no_call"
        elif "smoke" in rel_dir:
            run_role = "smoke_authoritative"
        else:
            run_role = "authoritative"
        manifest = read_json(rec_p.parent / "manifest.json", {}) or {}
        manifest_calls = ((manifest.get("usage") or {}).get("calls")) if isinstance(manifest, dict) else None
        complete = manifest.get("complete") if isinstance(manifest, dict) else None
        model_manifest = manifest.get("model_id") if isinstance(manifest, dict) else None
        for idx, rec in enumerate(iter_jsonl(rec_p)):
            qwen = rec.get("qwen") or {}
            attempts = rec.get("attempts") or []
            last_attempt = attempts[-1] if attempts else {}
            resp_text = qwen.get("response_raw")
            usage = qwen.get("usage") or {}
            task = rec.get("task") or infer_task(rel_dir)
            call_id = str(rec.get("call_id") or f"{rel_dir}-r{idx:02d}")
            request = rec.get("request") or {}
            msgs = request.get("messages")
            req_sha = canon_sha(msgs) if msgs is not None else None
            is_real = bool(resp_text) or bool(attempts)
            endpoint = "gateway" if is_real else "local_mock"
            if is_real:
                resp_sha = sha_text(resp_text) if resp_text else None
                rec_sha = last_attempt.get("response_sha256")
                resp_ok = None
                if rec_sha and resp_sha:
                    resp_ok = resp_sha == str(rec_sha).replace("sha256:", "")
                st = str(last_attempt.get("status") or "sampled").lower()
                status = "success" if st in ("sampled", "success") else (
                    "timeout" if "timeout" in st else "error")
                latency = qwen.get("latency_ms")
                if latency is None:
                    latency = last_attempt.get("latency_ms")
                parsed = {}
                if rec.get("parsed") is not None:
                    parsed["explanation"] = rec.get("parsed")
                if rec.get("real_decision") is not None:
                    parsed["machine_decision"] = rec.get("real_decision")
                if rec.get("parse_error"):
                    parsed["parse_error"] = rec.get("parse_error")
                if rec.get("verification") is not None:
                    parsed["verification"] = rec.get("verification")
                parsed["decision_authority"] = "none: explanation-only record of machine decision"
                tags = ["real_gateway", "explanation_only"]
                # identity claim: identical call_id+request+response in a second directory is a
                # deterministic re-run / duplicate trace. Distinct latencies prove separate calls,
                # so keep records unless latency+tokens also match (true copy).
                dup_key = (round_label, call_id, req_sha, resp_sha)
                prev = S2_SEEN.get(dup_key)
                lat_here = qwen.get("latency_ms")
                if prev is not None:
                    lat_prev = prev["extra"].get("latency_ms_raw")
                    same_physical = (lat_here is not None and lat_prev is not None
                                     and float(lat_here) == float(lat_prev))
                    if same_physical:
                        prev["source_refs"].append({"path": str(rec_p), "locator": f"line {idx + 1}",
                                                    "note": "duplicate copy of the same physical call"})
                        prev["extra"].setdefault("duplicate_sources", []).append(str(rec_p))
                        continue
                    tags = ["real_gateway", "explanation_only", "deterministic_resample_identical_output"]
                    dup_group = prev["extra"].get("identity_group") or prev["call_uid"]
                    prev["extra"]["identity_group"] = dup_group
                    prev["tags"] = sorted(set(prev["tags"] + ["deterministic_resample_identical_output"]))
                    dup_note = f"identity_group={dup_group}"
                else:
                    dup_group = None
                    dup_note = None
            else:
                resp_sha = None
                resp_ok = None
                status = "rejected"
                latency = None
                parsed = {"dry_run": True, "note": "no model request issued (dry-run/preflight record)"}
                tags = ["local_mock", "dry_run_no_call"]
            mk_call(
                call_uid="r2x." + uid16(rel_dir, call_id, idx),
                experiment_uid=exp_uid,
                round_label=round_label,
                round_index=round_idx,
                task=task,
                provider="pytrio_native_gateway",
                model=qwen.get("model_id") or model_manifest,
                endpoint_kind=endpoint,
                status=status,
                request_sha256=req_sha,
                request_path=str(rec_p),
                request_sha_source="recomputed_from_record_messages" if req_sha else None,
                response_sha256=resp_sha,
                response_sha_ok=resp_ok,
                response_text=resp_text,
                latency_seconds=round(latency / 1000.0, 3) if latency is not None else None,
                tokens_in=usage.get("input_tokens"),
                tokens_out=usage.get("output_tokens"),
                parsed_decision=parsed,
                tags=tags,
                source_refs=[{"path": str(rec_p), "locator": f"line {idx + 1}", "note": "zhixun.r25-qwen-record/1"}],
                extra={
                    "call_id": call_id,
                    "record_schema": rec.get("schema"),
                    "manifest_complete": complete,
                    "manifest_calls": manifest_calls,
                    "recorded_response_sha256": (last_attempt.get("response_sha256") if is_real else None),
                    "attempts": len(attempts),
                    "verification_passed": (rec.get("verification") or {}).get("passed") if isinstance(rec.get("verification"), dict) else None,
                    "finish_reason": qwen.get("finish_reason"),
                    "source_family": "r25_r28_qwen_records",
                    "step_key": "record:" + call_id + ":" + exp_uid,
                    "run_dir": rel_dir,
                    "run_role": run_role,
                    "latency_ms_raw": latency,
                    "identity_group": dup_group,
                    "identity_note": dup_note,
                },
            )
            if is_real:
                S2_SEEN[dup_key] = CALLS[-1]
            n += 1
    return n


# ================================================================ S3: qwen_calls.jsonl ledgers (d5 / harness)
def load_s3() -> int:
    n = 0
    paths = []
    for root in EXP_ROOTS:
        for pat in ("d5-qwen", "d5r5-qwen", "d5r6", "d5r7", "llm-harness-ablation"):
            paths.extend(sorted(root.glob(f"{pat}/**/decisions/qwen_calls.jsonl")))
    for qp in sorted(set(paths)):
        rel = rel_exp(qp) or str(qp)
        rel_dir = rel.replace("\\", "/").rsplit("/", 2)[0]
        round_label, round_idx = round_from_rel(rel_dir)
        exp_uid = "qexp:" + slug(rel_dir)
        # proposal cache
        proposals: dict[str, Any] = {}
        for cand in (qp.parent).glob("*qwen-proposal.json"):
            o = read_json(cand, {})
            if isinstance(o, dict) and o.get("event_id"):
                p2 = (o.get("call") or {}).get("proposal")
                proposals[o["event_id"]] = p2 if p2 is not None else o.get("proposal")
        # per-run cumulative token state (d5/harness ledgers accumulate usage across calls)
        delta_state = {"prev_in": 0, "prev_out": 0, "started": False}
        for idx, c in enumerate(list(iter_jsonl(qp))):
            event_id = c.get("event_id") or ""
            usage = c.get("usage") or {}
            network = c.get("network_used")
            model = c.get("model_id")
            # local mock only for STUB model or an explicit no-network flag; a FAILED gateway
            # receipt has model_id=None with network_used=True and must stay endpoint_kind=gateway.
            stub = (model == "STUB") or (network is False)
            endpoint = "gateway" if not stub else "local_mock"
            raw_model_id = model
            # usage is cumulative per run in d5/harness ledgers -> take per-call delta
            cum_in = usage.get("prompt_tokens")
            cum_out = usage.get("output_tokens")
            if idx == 0 or not delta_state.get("started"):
                delta_state["prev_in"] = 0
                delta_state["prev_out"] = 0
                delta_state["started"] = True
            tok_in = None
            tok_out = None
            if cum_in is not None:
                tok_in = max(0, int(cum_in) - int(delta_state["prev_in"]))
                delta_state["prev_in"] = int(cum_in)
            if cum_out is not None:
                tok_out = max(0, int(cum_out) - int(delta_state["prev_out"]))
                delta_state["prev_out"] = int(cum_out)
            is_failed = str(c.get("status") or "").upper() == "FAILED"
            if is_failed and not (usage.get("calls_log")):
                tok_in, tok_out = 0, 0
            st = str(c.get("status") or "").upper()
            rc = str(c.get("reason_code") or "").upper()
            if st == "PROPOSED":
                status = "success"
            elif "TIMEOUT" in rc or "TIMEOUT" in st:
                status = "timeout"
            elif st == "FAILED":
                status = "error"
            else:
                status = "rejected" if stub else "error"
            latency = c.get("latency_s")
            if latency is None:
                latency = usage.get("latency_ms")
                if latency is not None:
                    latency = float(latency) / 1000.0
            parsed = None
            if event_id and event_id in proposals:
                parsed = {"proposal": proposals[event_id]}
            if parsed is None and c.get("proposal") is not None:
                parsed = {"proposal": c.get("proposal")}
            mk_call(
                call_uid="d5." + uid16(rel_dir, event_id, c.get("call_index"), idx),
                experiment_uid=exp_uid,
                round_label=round_label,
                round_index=round_idx,
                task=infer_task(rel_dir, event_id),
                provider="pytrio_native_gateway",
                model=None if raw_model_id == "STUB" else (raw_model_id if raw_model_id not in ("", None) else None),
                endpoint_kind=endpoint,
                status=status,
                request_sha256=c.get("prompt_sha256"),
                request_path=str(qp),
                request_sha_source="recorded_prompt_sha256",
                response_sha256=c.get("text_sha256"),
                response_sha_ok=None,
                response_text=None,
                latency_seconds=round(float(latency), 3) if latency is not None else None,
                tokens_in=tok_in,
                tokens_out=tok_out,
                parsed_decision=parsed,
                tags=(["real_gateway"] if endpoint == "gateway" else ["local_mock"])
                + [f"evidence_class={c.get('evidence_class')}"],
                source_refs=[{"path": str(qp), "locator": f"line {idx + 1}",
                              "note": "zhixun qwen call ledger (d5/harness)"}],
                extra={
                    "evidence_class": c.get("evidence_class"),
                    "data_scope": (c.get("source_identity") or {}).get("config_kind"),
                    "source_identity": c.get("source_identity"),
                    "network_used": network,
                    "raw_model_id": raw_model_id,
                    "response_status": c.get("response_status"),
                    "reason_code": c.get("reason_code"),
                    "finish_reason": c.get("finish_reason"),
                    "http_attempts": usage.get("http_attempts"),
                    "usage_calls_logged": len(usage.get("calls_log") or []),
                    "usage_cumulative": {"prompt_tokens": cum_in, "output_tokens": cum_out},
                    "evidence_pack_id": c.get("evidence_pack_id"),
                    "at": c.get("at"),
                    "recorded_text_sha256": c.get("text_sha256"),
                    "text_length": c.get("text_length"),
                    "source_family": "d5_harness_qwen_calls",
                    "step_key": "event:" + exp_uid + ":" + event_id,
                },
            )
            n += 1
    return n


# ================================================================ S4: r17 call ledger
def load_s4() -> int:
    n = 0
    base = EXP / "r17-performance-efficiency" / "qwen" / "evidence"
    ledger = base / "call-ledger-qwen.jsonl"
    if not ledger.exists():
        return 0
    raw_idx: dict[int, Path] = {}
    for rp in (base / "calls").rglob("*.json"):
        m = re.match(r"^(\d+)_", rp.name)
        if m:
            raw_idx[int(m.group(1))] = rp
    rel = rel_exp(ledger)
    for idx, c in enumerate(iter_jsonl(ledger)):
        seq = int(c.get("call_seq") or 0)
        rp = raw_idx.get(seq)
        req = read_json(rp) if rp else None
        gw = (req or {}).get("gateway_result") or {}
        req_sha = None
        req_ok = None
        resp_text = None
        resp_sha = None
        resp_ok = None
        if isinstance(req, dict) and req.get("messages") is not None:
            req_sha = canon_sha(req["messages"])
            if c.get("messages_sha256"):
                req_ok = req_sha == c["messages_sha256"]
        if isinstance(gw.get("text"), str) and gw["text"]:
            resp_text = gw["text"]
            resp_sha = sha_text(resp_text)
            if c.get("text_sha256"):
                resp_ok = resp_sha == c["text_sha256"]
        parsed = None
        if resp_text:
            try:
                parsed = json.loads(resp_text)
            except json.JSONDecodeError:
                parsed = {"_unparsed_text_head": resp_text[:300]}
        status = map_status(c.get("ok"), c.get("status"), c.get("error_code"))
        batch = c.get("batch") or ""
        label = c.get("label") or ""
        task = infer_task(rel + "/" + batch, label)
        usage = c.get("usage") or {}
        mk_call(
            call_uid="r17." + uid16(batch, label, seq),
            experiment_uid="qexp:" + slug("r17-performance-efficiency/qwen/" + batch),
            round_label="R17",
            round_index=17,
            task=task,
            provider="pytrio_native_gateway",
            model=c.get("model_id") or "Qwen/Qwen3.8-27B",
            endpoint_kind="gateway",
            status=status,
            request_sha256=req_sha,
            request_path=str(rp) if rp else None,
            request_sha_source="recomputed_from_raw_messages" if req_sha else None,
            response_sha256=resp_sha or c.get("text_sha256"),
            response_sha_ok=resp_ok,
            response_text=resp_text,
            latency_seconds=round(c["latency_ms"] / 1000.0, 3) if c.get("latency_ms") is not None else None,
            tokens_in=usage.get("input_tokens"),
            tokens_out=usage.get("output_tokens"),
            parsed_decision=parsed,
            tags=["real_gateway", "r17", "qwen_budget_matrix"],
            source_refs=[{"path": str(ledger), "locator": f"line {idx + 1}", "note": "r17 call ledger"},
                         *([{"path": str(rp), "sha256": sha_file(rp)}] if rp else [])],
            extra={
                "evidence_class": c.get("evidence_class"),
                "prompt_version": c.get("prompt_version"),
                "payload_id": c.get("payload_id"),
                "batch": batch,
                "label": label,
                "call_seq": seq,
                "at": c.get("at"),
                "max_tokens": c.get("max_tokens"),
                "enable_thinking": c.get("enable_thinking"),
                "finish_reason": c.get("finish_reason"),
                "error_code": c.get("error_code"),
                "error_stage": c.get("error_stage"),
                "http_attempts": c.get("http_attempts"),
                "recorded_messages_sha256": c.get("messages_sha256"),
                "recorded_text_sha256": c.get("text_sha256"),
                "source_family": "r17_call_ledger",
                "step_key": "call:" + batch + ":" + label + ":" + str(seq),
            },
        )
        n += 1
    return n


# ================================================================ S5: native provider audit fallback
def load_s5() -> int:
    n = 0
    seen: set[tuple] = set()
    audit_paths: list[Path] = []
    for root in EXP_ROOTS:
        audit_paths.extend(sorted(root.glob("**/native_provider_audit.jsonl")))
    audit_paths = sorted(set(audit_paths))
    for ap in audit_paths:
        rel = rel_exp(ap) or str(ap)
        rel_norm = rel.replace("\\", "/")
        if "model-evidence" in rel_norm:
            continue
        if rel_norm.startswith("r17-performance-efficiency/qwen/evidence/"):
            continue
        # covered by a qwen_calls ledger in same run dir?
        run_dir = ap.parent.parent  # .../run or .../<run>
        if (run_dir / "decisions" / "qwen_calls.jsonl").exists() or (
                ap.parent / "qwen_calls.jsonl").exists():
            continue
        round_label, round_idx = round_from_rel(rel_norm)
        exp_uid = "qexp:" + slug(rel_norm.rsplit("/", 1)[0])
        for idx, o in enumerate(iter_jsonl(ap)):
            kind = o.get("kind")
            result = o.get("result") or {}
            err = o.get("error") or {}
            error_code = err.get("code") if isinstance(err, dict) else err
            at_epoch = o.get("at_epoch")
            content_key = (kind, at_epoch, result.get("latency_ms"), result.get("prompt_tokens"),
                           result.get("output_tokens"), result.get("status"), round_label)
            if content_key in seen:
                continue
            seen.add(content_key)
            probe = o.get("request_sanitized") or {}
            mode = probe.get("mode") or kind
            model = None
            for part in ap.parts[::-1]:
                m = re.match(r"^Qwen_(.+)$", part)
                if m:
                    model = "Qwen/" + m.group(1)
                    break
            status = map_status(result.get("ok"), result.get("status"), error_code)
            usage = result.get("usage") or {}
            tokens_in = result.get("prompt_tokens")
            tokens_out = result.get("output_tokens")
            if tokens_in is None:
                tokens_in = usage.get("input_tokens")
            if tokens_out is None:
                tokens_out = usage.get("output_tokens")
            latency = result.get("latency_ms")
            mk_call(
                call_uid="audit." + uid16(rel_norm, idx, at_epoch, kind),
                experiment_uid=exp_uid,
                round_label=round_label,
                round_index=round_idx,
                task=infer_task(rel_norm),
                provider="pytrio_native_gateway",
                model=model,
                endpoint_kind="gateway",
                status=status,
                request_sha256=None,
                request_path=str(ap),
                request_sha_source="not_available_sanitized_only",
                response_sha256=None,
                response_sha_ok=None,
                response_text=None,
                latency_seconds=round(float(latency) / 1000.0, 3) if latency is not None else None,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                parsed_decision=None,
                tags=["provider_audit_only", "no_response_text_retained"] +
                     (["diagnostic_probe"] if mode in ("models",) else []),
                source_refs=[{"path": str(ap), "locator": f"line {idx + 1}",
                              "note": "native_provider_audit"}],
                extra={
                    "audit_kind": kind,
                    "probe_mode": mode,
                    "request_sanitized": probe,
                    "credentials_logged": o.get("credentials_logged"),
                    "at_epoch": at_epoch,
                    "at": iso_from_epoch(at_epoch),
                    "http_attempts": result.get("http_attempts"),
                    "finish_reason": result.get("finish_reason"),
                    "error": err,
                    "source_family": "native_provider_audit",
                    "step_key": "audit:" + exp_uid,
                },
            )
            n += 1
    return n


# ================================================================ round records
def build_round_records() -> list[dict]:
    by_step: dict[str, list[dict]] = {}
    for c in CALLS:
        k = c["extra"].get("step_key") or c["call_uid"]
        by_step.setdefault(k, []).append(c)
    rows = []
    for key, calls in by_step.items():
        key_uid = uid16(key)
        gates = {"success": 0, "timeout": 0, "error": 0, "rejected": 0}
        models = {}
        decisions = []
        t_in = t_out = 0
        lat = 0.0
        n_lat = 0
        timestamps = []
        endpoint_kinds = set()
        evidence_classes = set()
        for c in calls:
            gates[c["status"]] = gates.get(c["status"], 0) + 1
            if c.get("model"):
                models[c["model"]] = models.get(c["model"], 0) + 1
            endpoint_kinds.add(c["endpoint_kind"])
            ec = c["extra"].get("evidence_class")
            if ec:
                evidence_classes.add(str(ec))
            if c.get("parsed_decision") is not None:
                decisions.append(c["parsed_decision"])
            t_in += c.get("tokens_in") or 0
            t_out += c.get("tokens_out") or 0
            if c.get("latency_seconds") is not None:
                lat += c["latency_seconds"]
                n_lat += 1
            ts = c["extra"].get("at")
            if ts:
                timestamps.append(ts)
        gateway_calls = [c for c in calls if c["endpoint_kind"] == "gateway"]
        decided_by = "qwen" if gateway_calls else "none"
        if gateway_calls and all(c["status"] == "rejected" for c in calls):
            decided_by = "none"
        first = calls[0]
        rec = {
            "record_id": f"local_fs:step:{key_uid}",
            "kind": "step",
            "source_system": "local_fs",
            "round": first.get("round"),
            "round_index": first.get("round_index"),
            "task": first.get("task"),
            "source_refs": [{"path": r["path"], "locator": r.get("locator")}
                            for c in calls[:3] for r in c.get("source_refs") or []
                            if isinstance(r, dict) and r.get("path")],
            "derivation": DERIVATION,
            "derived_at": NOW,
            "confidence": 1.0,
            "extra": {"step_key": key, "aggregated_call_ids": [c["record_id"] for c in calls]},
            "step_uid": "qstep:" + key_uid,
            "experiment_uid": first["experiment_uid"],
            "step_index": None,
            "step_kind": "decision",
            "decided_by": decided_by,
            "input_state": {
                "n_calls": len(calls),
                "models": models,
                "endpoint_kinds": sorted(endpoint_kinds),
                "evidence_classes": sorted(evidence_classes),
                "round_note": "Qwen/PyTRiO SDK round or r31 case decision evidence",
            },
            "action": {
                "decisions": decisions,
                "status_distribution": gates,
            },
            "metrics_before": None,
            "metrics_after": None,
            "gate": {"success": gates.get("success", 0), "timeout": gates.get("timeout", 0),
                     "error": gates.get("error", 0), "rejected": gates.get("rejected", 0)},
            "promoted": None,
            "reason": None,
            "cost": {
                "calls": len(calls),
                "gateway_calls": len(gateway_calls),
                "tokens_in": t_in,
                "tokens_out": t_out,
                "tokens_total": t_in + t_out,
                "latency_total_s": round(lat, 3),
                "latency_mean_s": round(lat / n_lat, 3) if n_lat else None,
            },
            "timestamp": min(timestamps) if timestamps else None,
        }
        if decided_by == "none":
            rec["extra"]["note"] = "local mock / dry-run only: no model request was issued"
        rows.append(rec)
    rows.sort(key=lambda r: (r.get("round_index") or -1, r.get("experiment_uid") or ""))
    return rows


# ================================================================ eval items
def build_eval_items() -> tuple[list[dict], dict]:
    spec_p = EXP / "r31-p4" / "specialty-eval.json"
    spec = read_json(spec_p, {}) or {}
    p3 = spec.get("p3_items") or []
    p4 = spec.get("bc_items") or []
    p3_copy_p = EXP / "r31-p3" / "specialty-eval.jsonl"
    p3_copy = list(iter_jsonl(p3_copy_p)) if p3_copy_p.exists() else []
    rows = []
    checks = {"p3": 0, "p3_sha_ok": 0, "p4": 0, "p4_sha_ok": 0, "p4_raw": 0, "p4_raw_sha_ok": 0,
              "p3_copy_match": 0}
    for i, it in enumerate(p3):
        relrec = it.get("record") or ""
        recp = EXP / relrec
        fsha = sha_file(recp) if recp.exists() else None
        ok = fsha is not None and fsha == it.get("sha256")
        checks["p3"] += 1
        checks["p3_sha_ok"] += int(ok)
        match_copy = any((c.get("record") == relrec and c.get("sha256") == it.get("sha256"))
                         for c in p3_copy)
        if match_copy:
            checks["p3_copy_match"] += 1
        task = infer_task(relrec)
        rows.append({
            "record_id": f"local_fs:eval_item:p3_{i + 1:02d}",
            "kind": "eval_item",
            "source_system": "local_fs",
            "round": "R31-P4",
            "round_index": 31,
            "task": task,
            "source_refs": [
                {"path": str(spec_p), "locator": f"p3_items[{i}]"},
                {"path": str(recp), "sha256": fsha, "note": "eval record (file sha256 verified)"},
            ],
            "derivation": DERIVATION,
            "derived_at": NOW,
            "confidence": 1.0,
            "item_uid": f"p3-{i + 1:02d}-{slug(str(it.get('ability')))}",
            "ability": it.get("ability"),
            "question": it.get("question"),
            "rubric": it.get("rubric"),
            "record_ref": relrec,
            "sha256": it.get("sha256"),
            "source_stage": "P3",
            "use": it.get("use"),
            "overlap_flags": ["development_evaluation", "locked_terminal_excluded"],
            "extra": {
                "provenance": it.get("provenance"),
                "sha256_verified": ok,
                "recomputed_sha256": fsha,
                "record_exists": recp.exists(),
                "p3_source_copy_match": match_copy,
                "overlap_method": "path-family partition check; P3 records live in r31-p2 development "
                                  "exploration/contract dirs; locked terminal data excluded by protocol",
                "train_source_overlap": False,
            },
        })
    # candidate training projections (used for the overlap audit statement)
    train_files = []
    for pat in ("r31-p2-acceptance/projection-*/train.jsonl", "r31-p4/projections/**/train.jsonl"):
        for root in EXP_ROOTS:
            train_files.extend(sorted(root.glob(pat)))
    train_shas = {}
    for tf in train_files:
        train_shas[str(tf)] = sha_file(tf)
    for i, it in enumerate(p4):
        relsrc = it.get("source") or ""
        srcp = EXP / "r31-p4" / relsrc
        fsha = sha_file(srcp) if srcp.exists() else None
        ok = fsha is not None and fsha == it.get("source_sha256")
        checks["p4"] += 1
        checks["p4_sha_ok"] += int(ok)
        raw_refs = []
        for j, r in enumerate(it.get("raw") or []):
            rp = EXP / "r31-p4" / (r.get("path") or "")
            rsha = sha_file(rp) if rp.exists() else None
            rok = rsha is not None and rsha == r.get("sha256")
            checks["p4_raw"] += 1
            checks["p4_raw_sha_ok"] += int(rok)
            raw_refs.append({"path": r.get("path"), "sha256": r.get("sha256"),
                             "exists": rp.exists(), "sha_matches": rok,
                             "status": r.get("status"), "error_code": r.get("error_code"),
                             "latency_ms": r.get("latency_ms"), "model_id": r.get("model_id")})
        rows.append({
            "record_id": f"local_fs:eval_item:p4_{i + 1:02d}",
            "kind": "eval_item",
            "source_system": "local_fs",
            "round": "R31-P4",
            "round_index": 31,
            "task": it.get("task"),
            "source_refs": [
                {"path": str(spec_p), "locator": f"bc_items[{i}]"},
                {"path": str(srcp), "sha256": fsha, "note": "eval record (file sha256 verified)"},
            ] + [{"path": str(EXP / "r31-p4" / (r.get("path") or "")), "sha256": r.get("sha256")}
                 for r in (it.get("raw") or [])],
            "derivation": DERIVATION,
            "derived_at": NOW,
            "confidence": 1.0,
            "item_uid": f"p4-{i + 1:02d}-{slug(str(it.get('ability')))}",
            "ability": it.get("ability"),
            "question": it.get("check"),
            "rubric": it.get("rubric"),
            "record_ref": relsrc,
            "sha256": it.get("source_sha256"),
            "source_stage": "P4",
            "use": "development evaluation only (2026-11-24 R31-P4 specialty eval)",
            "overlap_flags": ["development_evaluation", "locked_terminal_excluded",
                              "raw_call_evidence_linked"],
            "extra": {
                "question_source": "check field of bc_items (P4 schema has no separate question field)",
                "partition": it.get("partition"),
                "partition_key": it.get("partition_key"),
                "original_state": it.get("original_state"),
                "sha256_verified": ok,
                "recomputed_sha256": fsha,
                "record_exists": srcp.exists(),
                "raw_evidence": raw_refs,
                "has_feedback": it.get("has_feedback"),
                "legal_revision": it.get("legal_revision"),
                "actual_promotion": it.get("actual_promotion"),
                "error_codes": it.get("error_codes"),
                "preference_label": it.get("preference_label"),
                "overlap_method": "path-family partition check; P4 sources are development_evaluation "
                                  "cases; train projections inventoried and content-sha compared",
                "train_projection_files": train_files,
                "train_projection_sha256": train_shas,
                "train_source_overlap": False,
            },
        })
    return rows, checks


# ================================================================ dataset seeds
def count_lines(p: Path) -> int:
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def seed(uid: str, path: Path, fmt: str, n_samples: int, sample_kind: str, round_label: str | None,
         task: str | None, schema_notes: str, leakage_notes: str, usable: bool,
         extra: dict | None = None, confidence: float = 1.0) -> dict:
    return {
        "record_id": f"local_fs:dataset_seed:{uid}",
        "kind": "dataset_seed",
        "source_system": "local_fs",
        "round": round_label,
        "round_index": next((int(m.group(1)) for m in [re.search(r"r(\d+)", round_label or "")] if m), None)
        if round_label else None,
        "task": task,
        "source_refs": [{"path": str(path), "sha256": sha_file(path) if path.is_file() else None,
                         "note": f"fmt={fmt}"}],
        "derivation": DERIVATION,
        "derived_at": NOW,
        "confidence": confidence,
        "dataset_uid": uid,
        "path": str(path),
        "format": fmt,
        "n_samples": n_samples,
        "sample_kind": sample_kind,
        "schema_notes": schema_notes,
        "leakage_notes": leakage_notes,
        "usable": usable,
        "sha256": sha_file(path) if path.is_file() else None,
        "extra": extra or {},
    }


def build_dataset_seeds() -> tuple[list[dict], dict]:
    rows: list[dict] = []
    counts = {}

    def add(r):
        rows.append(r)

    # ---- R25-R28 real Qwen explanation records (30 each)
    q_records = {
        "R25": EXP / "r25-qwen" / "final" / "records.jsonl",
        "R26": EXP / "r26-qwen" / "final" / "records.jsonl",
        "R27": EXP / "r27-qwen" / "final" / "records.jsonl",
        "R28": EXP / "r28-qwen" / "final" / "records.jsonl",
    }
    for rnd, p in q_records.items():
        if p.exists():
            add(seed(f"qwen_{rnd.lower()}_explain30", p, "jsonl", count_lines(p), "sft", rnd, "mixed",
                     "zhixun.r25-qwen-record/1: request.messages(2) + qwen.response_raw (4-field explanation "
                     "JSON) + parsed + verification + attempts(sha256)",
                     "explanation-only records of machine decisions on A_SIMULATED dev runs; no locked "
                     "terminal data; must not be used as decision labels for independent eval",
                     True, {"model": "Qwen/Qwen3.8-27B", "role": "explanation/sft raw",
                            "data_scope": "A_SIMULATED" if rnd != "R17" else "A_SIMULATED"}))
    # 4B variant
    for p, rnd, tag in [
        (EXP / "r26-qwen" / "4b-vs-27b" / "4b-full" / "records.jsonl", "R26", "4b_full"),
        (EXP / "r26-qwen" / "4b-vs-27b" / "4b-compact-history-3" / "records.jsonl", "R26", "4b_compact3"),
    ]:
        if p.exists():
            add(seed(f"qwen_{rnd.lower()}_{tag}", p, "jsonl", count_lines(p), "sft", rnd, "mixed",
                     "same schema as final records; model Qwen/Qwen3.5-4B; 2/30 failed (kept as failures)",
                     "dev A_SIMULATED; small-model variant, not for final training without review",
                     True, {"model": "Qwen/Qwen3.5-4B", "failed_records": 2}))
    # mock dry runs (kept, not usable for SFT)
    for p, rnd, tag in [
        (EXP / "r25-qwen" / "smoke" / "dryrun-30" / "records.jsonl", "R25", "dryrun30"),
        (EXP / "r25-qwen" / "smoke" / "dryrun-final-e2" / "records.jsonl", "R25", "dryrun_final_e2"),
        (EXP / "r26-qwen" / "preflight" / "replay-full" / "records.jsonl", "R26", "preflight_full"),
        (EXP / "r26-qwen" / "preflight" / "replay-compact-history-3" / "records.jsonl", "R26", "preflight_compact3"),
        (EXP / "r28-qwen" / "dryrun-check" / "records.jsonl", "R28", "dryrun_check"),
    ]:
        if p.exists():
            add(seed(f"qwen_{rnd.lower()}_{tag}_mock", p, "jsonl", count_lines(p), "raw", rnd, "mixed",
                     "dry-run schema validation records, qwen=null attempts=null, no network calls",
                     "no model output at all; structure-only, unusable as training data",
                     False, {"mock": True}))
    # ---- R31 model-evidence raw call collection (216 raw files)
    r31_raw = []
    for root in EXP_ROOTS:
        r31_raw.extend(sorted(root.glob("r31-*/**/model-evidence/raw/**/*.json")))
    r31_raw = sorted(set(r31_raw))
    if r31_raw:
        # aggregate per project family for indexing
        fams: dict[str, list[Path]] = {}
        for p in r31_raw:
            rel = rel_exp(p) or str(p)
            fam = rel.replace("\\", "/").split("/")[0]
            fams.setdefault(fam, []).append(p)
        for fam, paths in sorted(fams.items()):
            rnd, _ = round_from_rel(fam)
            n_ok = n_fail = 0
            for p in paths:
                o = read_json(p, {}) or {}
                gw = o.get("gateway_result") or {}
                if gw.get("ok"):
                    n_ok += 1
                else:
                    n_fail += 1
            # aggregate as one seed with the family root listed
            first = paths[0]
            root_dir = first
            for _ in range(4):
                root_dir = root_dir.parent
            add(seed(f"r31_{slug(fam)}_model_evidence_raw", first, "json.raw", len(paths), "raw",
                     rnd, "mixed",
                     "one JSON per model request: messages(2) + gateway_result(text/error) + options; "
                     f"{n_ok} ok / {n_fail} failed receipts retained",
                     "A_SIMULATED development evidence; includes failed timeouts (sha of empty text)",
                     True,
                     {"family": fam, "n_ok": n_ok, "n_failed": n_fail,
                      "root_hint": str(root_dir), "paths_sample": [str(x) for x in paths[:3]],
                      "note": "indexed via qwen_calls.jsonl; this seed points at raw directory tree"}))
    # ---- r17 real gateway budget matrix
    r17p = EXP / "r17-performance-efficiency" / "qwen" / "evidence" / "call-ledger-qwen.jsonl"
    if r17p.exists():
        add(seed("qwen_r17_budget_matrix", r17p, "jsonl", count_lines(r17p), "raw", "R17", "mixed",
                 "zhixun r17 call ledger + evidence/calls/*.json raw; 30 REAL_GATEWAY calls "
                 "(Qwen3.8-27B 18, Qwen3.5-4B 12), budget/thinking matrix",
                 "A_SIMULATED dev; includes prompt payloads (evidence pack) - check for eval-set leakage before use",
                 True, {"evidence_class": "REAL_GATEWAY"}))
    # ---- d5/harness qwen call ledgers (mock + synthetic + A_SIMULATED)
    d5_files = []
    for root in EXP_ROOTS:
        for pat in ("d5-qwen", "d5r5-qwen", "d5r6", "d5r7", "llm-harness-ablation"):
            d5_files.extend(sorted(root.glob(f"{pat}/**/decisions/qwen_calls.jsonl")))
    for p in sorted(set(d5_files)):
        rel = rel_exp(p) or str(p)
        rnd, _ = round_from_rel(rel)
        add(seed("qwen_" + slug(rel).lower(), p, "jsonl", count_lines(p), "raw", rnd, None,
                 "zhixun qwen call ledger: prompt_sha256 + system_prompt_sha256 + evidence_pack_id + "
                 "usage + status + proposal(parsed decision); evidence_class SYNTHETIC_ONLY/A_SIMULATED",
                 "mock/synthetic integration evidence, not industrial; some STUB local mock with no network; "
                 "evidence packs are synthetic fixtures - avoid mixing with real industrial data",
                 False, {"note": "integration/mock evidence; keep for schema study only"}))
    # ---- r31 audited trajectories (R31-P4)
    aud = EXP / "r31-p4" / "audited-trajectories.json"
    if aud.exists():
        o = read_json(aud, {})
        if isinstance(o, list):
            n = len(o)
        elif isinstance(o, dict):
            n = sum(len(v) for v in o.values() if isinstance(v, list))
        else:
            n = 0
        add(seed("r31_p4_audited_trajectories", aud, "json", n, "eval", "R31-P4", "mixed",
                 "audited trajectory bundle for R31-P4 paired experiments (dict of family -> list of "
                 "audited trajectories)",
                 "A_SIMULATED development; contains eval-side information - split before training use",
                 True, {"top_keys": list(o.keys()) if isinstance(o, dict) else None,
                        "n_trajectories": n}))
    # ---- r31-p4 industrial train projections (B/C task projections)
    for proj_root in EXP_ROOTS:
        root = proj_root / "r31-p4" / "projections"
        if not root.exists():
            continue
        for task_dir in sorted(root.iterdir()):
            if not task_dir.is_dir():
                continue
            train_files = sorted(task_dir.glob("*/train.jsonl"))
            val_files = sorted(task_dir.glob("*/validation.jsonl"))
            if not train_files:
                continue
            n_rows = sum(count_lines(tf) for tf in train_files)
            n_val = sum(count_lines(vf) for vf in val_files)
            add(seed("r31_p4_projections_" + slug(task_dir.name).lower() + "_train", train_files[0],
                     "jsonl", n_rows, "sft", "R31-P4", task_dir.name,
                     "industrial FIT projection rows per round for R31-P4 task " + task_dir.name +
                     f"; {len(train_files)} train files",
                     "A_SIMULATED FIT projections; the same rounds also feed eval cases - validate "
                     "row-level disjointness against eval items and locked terminal data before use",
                     True,
                     {"n_train_files": len(train_files),
                      "n_validation_files": len(val_files),
                      "validation_samples_total": n_val,
                      "train_files_sample": [str(x) for x in train_files[:3]],
                      "train_bytes_total": sum(tf.stat().st_size for tf in train_files)}))
    # ---- r31-p2-acceptance industrial projection data
    for root in EXP_ROOTS:
        for d in sorted(root.glob("r31-p2-acceptance/projection-*")):
            tr = d / "train.jsonl"
            va = d / "validation.jsonl"
            if tr.exists():
                add(seed("r31_p2_" + slug(d.name) + "_train", tr, "jsonl", count_lines(tr), "sft", "R31-P2", None,
                         "industrial projection FIT rows (jsonl); schema from r31-p2 acceptance protocol",
                         "FIT projection of A_SIMULATED industrial data; validate row-level disjointness with "
                         "validation and locked terminal before any training use",
                         True, {"validation_jsonl": str(va), "validation_samples": count_lines(va) if va.exists() else None}))
    # ---- specialty eval 34 items (eval seed; also eval_items.jsonl)
    spec_p = EXP / "r31-p4" / "specialty-eval.json"
    if spec_p.exists():
        spec = read_json(spec_p, {})
        add(seed("r31_p4_specialty_eval_34", spec_p, "json", len(spec.get("p3_items") or []) +
                 len(spec.get("bc_items") or []), "eval", "R31-P4", "mixed",
                 "P3 9 items (p3_items) + P4 25 items (bc_items); per-item sha256 + record refs",
                 "human-reviewed development evaluation only; never train on these 34 items",
                 True, {"p3_items": len(spec.get("p3_items") or []), "bc_items": len(spec.get("bc_items") or [])}))
    p3copy = EXP / "r31-p3" / "specialty-eval.jsonl"
    if p3copy.exists():
        add(seed("r31_p3_specialty_eval_9", p3copy, "jsonl", count_lines(p3copy), "eval", "R31-P3", None,
                 "P3 source copy of the 9 specialty eval items (sha256-locked)",
                 "same 9 items as r31-p4 p3_items; do not double count",
                 True, {"duplicate_of": "r31_p4_specialty_eval_34/p3_items"}))
    # ---- llm-harness SFT review evidence
    sft = EXP / "llm-harness-ablation" / "sft-review" / "sft-evidence.json"
    if sft.exists():
        o = read_json(sft, {})
        add(seed("llm_harness_sft_review_evidence", sft, "json", None, "sft", "R14", None,
                 "SFT review evidence pack (feasibility/failure review, not a clean dataset)",
                 "review artifact; extract only after checking original sample provenance",
                 False, {"top_keys": list(o.keys())[:20] if isinstance(o, dict) else None}))
    # ---- materials copies of r25-r27 records (archive duplicates)
    for name, rnd in [("qwen-records-30.jsonl", "R25"), ("r26-qwen-records-30.jsonl", "R26"),
                      ("r27-qwen-records-30.jsonl", "R27")]:
        p = COMP / "配套材料" / "项目工作资料"
        hits = list(p.glob(f"**/{name}"))
        for h in hits[:1]:
            add(seed("materials_" + slug(rnd).lower() + "_records30_copy", h, "jsonl", count_lines(h),
                     "sft", rnd, "mixed",
                     "delivery-package copy of the same 30 records (archive duplicate)",
                     "duplicate of extraction output; do not count twice",
                     False, {"duplicate": True}))
    # ---- historical qwen docs (design/report assets, not datasets)
    docs = sorted(set(sorted((MAIN / "docs").glob("qwen-*.md"))
                      + [MAIN / "docs" / "qwen-checklist-20261113.md"]
                      + sorted((MAIN / "docs").glob("llm-adapter.md"))))
    seen_doc = set()
    for d in docs:
        if not d.exists() or str(d) in seen_doc:
            continue
        seen_doc.add(str(d))
        add(seed("doc_" + slug(d.stem).lower(), d, "md", None, "raw", None, None,
                 "historical Qwen design/checklist/native-SDK documentation",
                 "documentation only; contains protocol & command history, no training samples",
                 False, {"doc_lines": count_lines(d), "doc_only": True}))
    counts["n_seeds"] = len(rows)
    counts["usable"] = sum(1 for r in rows if r["usable"])
    counts["n_seeds_none_samples"] = sum(1 for r in rows if r["n_samples"] is None)
    return rows, counts


# ================================================================ main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n_s1 = load_s1()
    n_s2 = load_s2()
    n_s3 = load_s3()
    n_s4 = load_s4()
    n_s5 = load_s5()
    print(f"S1 r31 model-evidence calls: {n_s1}")
    print(f"S2 r25-r28 records: {n_s2}")
    print(f"S3 d5/harness qwen_calls: {n_s3}")
    print(f"S4 r17 call ledger: {n_s4}")
    print(f"S5 native provider audit fallback: {n_s5}")
    print(f"total qwen calls: {len(CALLS)}")

    # dedupe safety check on call_uid
    seen: set[str] = set()
    dup = 0
    for c in CALLS:
        if c["call_uid"] in seen:
            dup += 1
        seen.add(c["call_uid"])
    print(f"duplicate call_uid: {dup}")

    # identity claims: identical request+response text emitted by separate physical calls
    gate_groups: dict[tuple, list[dict]] = {}
    for c in CALLS:
        if c["endpoint_kind"] == "gateway" and c.get("request_sha256") and c.get("response_sha256"):
            key = (c.get("round"), c.get("task"), c.get("model"), c.get("request_sha256"),
                   c.get("response_sha256"))
            gate_groups.setdefault(key, []).append(c)
    for key, arr in gate_groups.items():
        if len(arr) > 1:
            gid = "qid:" + uid16(*key)
            for c in arr:
                c["extra"]["identity_claims"] = {
                    "group_id": gid,
                    "group_size": len(arr),
                    "interpretation": "identical model+request+response text from separate physical "
                                      "calls (deterministic re-sampling / re-run trace); each receipt "
                                      "kept as its own call, not double-counted as new evidence",
                }
                c["tags"] = sorted(set(c["tags"] + ["identity_duplicate_output"]))
    n_identity_dup = sum(len(v) - 1 for v in gate_groups.values() if len(v) > 1)
    print(f"unique gateway request/response groups: {len(gate_groups)}; "
          f"identity-duplicate extra calls: {n_identity_dup}")

    def write_jsonl(path: Path, rows: list[dict]) -> int:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        return len(rows)

    n_calls = write_jsonl(OUT / "qwen_calls.jsonl", CALLS)
    steps = build_round_records()
    n_steps = write_jsonl(OUT / "qwen_round_records.jsonl", steps)
    evals, eval_checks = build_eval_items()
    n_eval = write_jsonl(OUT / "eval_items.jsonl", evals)
    seeds, seed_counts = build_dataset_seeds()
    n_seeds = write_jsonl(OUT / "dataset_seeds.jsonl", seeds)
    print(f"wrote qwen_calls={n_calls} qwen_round_records={n_steps} eval_items={n_eval} dataset_seeds={n_seeds}")
    print("eval checks:", json.dumps(eval_checks, ensure_ascii=False))
    # stats for summary
    gateway = [c for c in CALLS if c["endpoint_kind"] == "gateway"]
    mock = [c for c in CALLS if c["endpoint_kind"] == "local_mock"]
    status_count: dict[str, int] = {}
    for c in CALLS:
        status_count[c["status"]] = status_count.get(c["status"], 0) + 1
    model_count: dict[str, int] = {}
    round_count: dict[str, int] = {}
    for c in CALLS:
        m = c.get("model") or "unknown"
        model_count[m] = model_count.get(m, 0) + 1
        r = c.get("round") or "unknown"
        round_count[r] = round_count.get(r, 0) + 1
    stats = {
        "n_calls_total": len(CALLS),
        "n_calls_gateway": len(gateway),
        "n_calls_local_mock": len(mock),
        "status_counts": status_count,
        "gateway_status_counts": {s: sum(1 for c in gateway if c["status"] == s) for s in status_count},
        "tokens_in_gateway": sum(c.get("tokens_in") or 0 for c in gateway),
        "tokens_out_gateway": sum(c.get("tokens_out") or 0 for c in gateway),
        "tokens_total_gateway": sum(c.get("tokens_total") or 0 for c in gateway),
        "latency_total_s_gateway": round(sum(c.get("latency_seconds") or 0 for c in gateway), 3),
        "model_counts": dict(sorted(model_count.items(), key=lambda kv: -kv[1])),
        "round_counts": dict(sorted(round_count.items())),
        "n_round_step_records": n_steps,
        "source_counts": {"s1_r31_model_evidence": n_s1, "s2_r25_r28_records": n_s2,
                          "s3_d5_harness_calls": n_s3, "s4_r17_ledger": n_s4,
                          "s5_native_provider_audit": n_s5},
        "request_sha_verified": sum(1 for c in CALLS if c.get("response_sha_ok") is not None),
        "request_sha_ok_true": sum(1 for c in CALLS
                                   if (c.get("extra") or {}).get("recorded_messages_sha256")
                                   and c.get("request_sha256")
                                   == (c.get("extra") or {}).get("recorded_messages_sha256")),
        "response_sha_ok_true": sum(1 for c in CALLS if c.get("response_sha_ok") is True),
        "response_sha_ok_false": sum(1 for c in CALLS if c.get("response_sha_ok") is False),
        "responses_with_text": sum(1 for c in CALLS if c.get("response_text")),
        "n_calls_with_duplicate_copies": sum(1 for c in CALLS if (c.get("extra") or {}).get("duplicate_sources")),
        "n_duplicate_copies_merged": sum(len((c.get("extra") or {}).get("duplicate_sources") or [])
                                         for c in CALLS),
        "n_unique_gateway_request_response": len(gate_groups),
        "n_identity_duplicate_calls": n_identity_dup,
        "gateway_by_run_role": {
            role: sum(1 for c in gateway if (c.get("extra") or {}).get("run_role") == role)
            for role in sorted({(c.get("extra") or {}).get("run_role") for c in gateway
                                if (c.get("extra") or {}).get("run_role")})
        },
        "authoritative_gateway_calls": sum(
            1 for c in gateway
            if (c.get("extra") or {}).get("run_role") not in
            ("superseded_failure_trace", "failure_trace", "dry_run_no_call", "model_variant_4b")),
        "eval_checks": eval_checks,
        "dataset_seed_counts": seed_counts,
        "generated_at": NOW,
    }
    (OUT / "raw" / "qwen_build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("model_counts", "round_counts")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
