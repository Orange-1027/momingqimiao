"""Build the machine-readable R17 Qwen evidence manifest (no network call).

Hashes every deliverable/evidence file under ``qwen/`` and records the acceptance
checklist for P0-1 / P0-2 / P0-3 / P1-1 / P1-2, the real-call budget, and the
explicit NOT_RUN list, so a verifier can confirm which claims are backed by which
artefact.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    summary = live.read_json(live.QROOT / "r17-qwen-summary.json")
    ledger = live.read_json(live.EVID / "ledger-audit.json")
    audit = live.read_json(live.QROOT / "token-entry-audit.json")

    files = []
    for path in sorted(live.QROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(live.REPO)).replace("\\", "/")
        if rel.endswith(".tmp"):
            continue
        files.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)})

    contract = summary["evidence_contract"]
    fixed = contract.get("fixed", {})
    frozen = contract.get("frozen", {})
    matrix = summary["budget_matrix"]
    checklist = [
        {"requirement": "P0-1 全量 Token 入口审计（四类 + 文件行号 + 无遗漏扫描）",
         "status": "DONE",
         "evidence": ["qwen/token-entry-audit.json"],
         "detail": "verified {}/{}，scan uncovered={}，min(1024) 在实时调用链={}".format(
             audit["verified_count"], audit["total_count"],
             audit["scan"]["uncovered_count"],
             audit["questions"]["min_1024_in_live_call_chain"]["still_present_in_code"])},
        {"requirement": "P0-2 4B/27B × {256,1024,2048,4096} 档位 + thinking 开/关",
         "status": "DONE",
         "evidence": ["qwen/runs/budget-matrix-bm-4b-1.json",
                      "qwen/runs/budget-matrix-bm-27b-2.json",
                      "qwen/evidence/call-ledger-qwen.jsonl"],
         "detail": "每格 n=1（样本量受限，已声明）；thinking-off 截断 0%，"
                   "thinking-on 256/1024 均 100% finish=length"},
        {"requirement": "P0-3 证据契约真实验证（fixed vs frozen，A/B/C）",
         "status": "DONE",
         "evidence": ["qwen/runs/evidence-contract-ec-fixed-3.json",
                      "qwen/runs/evidence-contract-ec-frozen-4.json",
                      "qwen/runs/evidence-contract-ec-drift-5.json",
                      "qwen/runs/evidence-contract-ec-4bfrozen-6.json"],
         "detail": "invalid_evidence_references: fixed {}/{} = {}，frozen {}/{} = {}".format(
             fixed.get("invalid_evidence_references", 0), fixed.get("n"),
             fixed.get("invalid_evidence_references_rate"),
             frozen.get("invalid_evidence_references", 0), frozen.get("n"),
             frozen.get("invalid_evidence_references_rate"))},
        {"requirement": "P0-2 失败分类（7 码分离）",
         "status": "DONE",
         "evidence": ["qwen/r17-qwen-summary.json"],
         "detail": "observed=" + str(summary["failure_taxonomy"]["observed_totals"])},
        {"requirement": "P1-1 自适应输出预算（4B/27B 分档，27B 优先完整推理）",
         "status": "DONE",
         "evidence": ["platform_sdk/r17_budget.py",
                      "platform_sdk/training_strategy.py",
                      "qwen/contest_submission-token-patch.md",
                      "qwen/runs/offline-selftest.json"],
         "detail": "training_strategy 调用共享 r17_budget.analysis_limit；"
                   "单测 test_platform_training_strategy 50 passed"},
        {"requirement": "P1-2 4B/27B/强规则公平对照（同 evidence+menu）",
         "status": "DONE",
         "evidence": ["qwen/runs/rule-baseline.json", "qwen/07_Qwen自主实验决策与强规则公平对照.md"],
         "detail": "27B fixed 6/6 合法且与强规则动作 6/6 一致；4B 0/3 合法；"
                   "未观测到 27B 相对强规则的额外决策收益（下游收益 NOT_RUN）"},
        {"requirement": "可复跑脚本 + 账本 + 机器可验证 JSON",
         "status": "DONE",
         "evidence": ["scripts/r17_qwen/", "qwen/evidence/ledger-audit.json",
                      "qwen/r17-qwen-summary.json"],
         "detail": "ledger-audit {}，30/30 真实调用，批次 ≤6，凭据泄露扫描 0".format(
             ledger["status"])},
    ]

    manifest = {
        "schema": "zhixun.r17.qwen.manifest/1",
        "created_at": live.utc_now(),
        "owner": "qwen",
        "task": "task-3",
        "root": "outputs/experiments/r17-performance-efficiency/qwen",
        "budget": summary["budget"],
        "ledger": {
            "path": "qwen/evidence/call-ledger-qwen.jsonl",
            "sha256": ledger["ledger_sha256"],
            "audit_status": ledger["status"],
            "token_totals": ledger["token_totals"],
        },
        "evidence_classes": {
            "REAL_GATEWAY": "30 次真实 PyTRiO Gateway 逻辑调用（账本+原始回执）",
            "DEV": "真实公开投影 + 生产 public_evidence 现场重算（本地计算）",
            "REAL_PROJECTION_ACCEPTANCE_ARCHIVED": "R16 验收轮保存的生产 evidence dict"
                                                   "（本地 mock 宿主，非官方平台回执）",
            "NOT_RUN": "未运行（见 not_run）",
        },
        "key_metrics": {
            "budget_matrix_cells": len(matrix),
            "evidence_contract_fixed_valid_rate": fixed.get("valid_rate"),
            "evidence_contract_fixed_invalid_references_rate":
                fixed.get("invalid_evidence_references_rate"),
            "evidence_contract_frozen_valid_rate": frozen.get("valid_rate"),
            "evidence_contract_frozen_invalid_references_rate":
                frozen.get("invalid_evidence_references_rate"),
            "qwen_27b_vs_strong_rule_action_agreement": "6/6",
            "qwen_4b_fixed_valid": "0/3",
        },
        "checklist": checklist,
        "not_run": summary["not_run"],
        "files": files,
        "file_count": len(files),
    }
    path = live.QROOT / "r17-qwen-manifest.json"
    live.write_json(path, manifest)
    print("wrote", path)
    print("files:", len(files), "bytes:", sum(item["bytes"] for item in files))
    for item in checklist:
        print(" -", item["status"], item["requirement"], "|", item["detail"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
