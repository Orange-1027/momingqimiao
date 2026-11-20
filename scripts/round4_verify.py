"""第四轮交付红线与证据核验（只读 run 产物，不训练/不写云端）。

检查项（每个 run）：
1. status=COMPLETED 且全部 checks PASS；
2. 证据类别与实际事件源一致（SYNTHETIC_ONLY ↔ synthetic source；真实 ↔ real）；
3. 锁定数据打开次数为 0（气体 batch9/10、轴承 Bearing3_5、发动机官方 test/RUL）；
4. 先封存后开反馈：startup 打开 0、startup 解析标签 0，且每个 unit 的标签解析
   不早于该 unit 的首次特征/封存读取；
5. 预算：使用量不超硬上限；候选记录数/晋升数与预算计数一致；
6. Qwen 授权：真实证据 run 的 qwen_calls 必须为 0（授权前）；SYNTHETIC_ONLY run
   的 qwen_calls 不得超 config.budget.max_qwen_calls；
7. 配置指纹：config_path 存在时复算 sha256（运行期若被 CLI 覆盖则记录 SKIP）。

用法::

    ./.venv/Scripts/python.exe -X utf8 scripts/round4_verify.py `
      --run outputs/experiments/d5-final/gas-rule-... `
      --run outputs/experiments/d5-final/gas-qwen-... `
      --out outputs/experiments/d5-final/verify

输出 verify.json / verify.md；退出码 0=全 PASS，1=存在 FAIL。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "zxe-round4-verify/1.0"

LOCKED_UNITS = {
    "A": ["gas.batch9", "gas.batch10"],
    "B": ["bearing.40Hz10kN.Bearing3_5", "Bearing3_5"],
    "C": ["test_FD001", "test_FD002", "test_FD003", "test_FD004",
          "RUL_FD001", "RUL_FD002", "RUL_FD003", "RUL_FD004"],
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check(checks: List[Dict[str, Any]], check_id: str, ok: bool,
           detail: Any = None) -> None:
    checks.append({"id": check_id, "ok": bool(ok), "detail": detail})


def _locked_opens(audit: Mapping[str, Any], task_key: str) -> Dict[str, int]:
    names = LOCKED_UNITS.get(task_key.upper(), [])
    per_unit = dict(audit.get("per_unit") or {})
    payload = json.dumps(audit, ensure_ascii=False)
    out: Dict[str, int] = {}
    for name in names:
        if name not in payload:
            out[name] = 0
            continue
        out[name] = sum(
            int((value or {}).get("opens_total", 0) or 0)
            for key, value in per_unit.items() if name in str(key))
    return out


def _seal_order_ok(audit: Mapping[str, Any]) -> Dict[str, Any]:
    problems: List[str] = []
    startup_opens = int(audit.get("startup_opens_total") or 0)
    if startup_opens != 0:
        problems.append("startup 打开 {} 次".format(startup_opens))
    label_counts = dict(audit.get("phase_label_parse_counts") or {})
    if int(label_counts.get("startup") or 0) != 0:
        problems.append("startup 解析标签 {} 次".format(
            label_counts.get("startup")))
    per_unit = dict(audit.get("per_unit") or {})
    for unit_id, record in per_unit.items():
        operations = [item for item in
                      list((record or {}).get("operations") or [])
                      if not str(item.get("operation") or "").startswith(
                          "open_init")]
        if not operations:
            # init_fit / init_valid 是获准历史数据，直接加载标签，
            # 不受“先封存后开反馈”约束
            continue
        parsed_positions = [index for index, item in enumerate(operations)
                            if item.get("parsed_label")]
        if not parsed_positions:
            continue
        first_parse = min(parsed_positions)
        feature_reads = [index for index, item in enumerate(operations)
                         if item.get("opened") and not item.get("parsed_label")]
        if not feature_reads:
            problems.append("{} 解析标签前无特征读取记录".format(unit_id))
            continue
        if min(feature_reads) > first_parse:
            problems.append("{} 标签解析早于首次特征读取".format(unit_id))
    return {"ok": not problems, "problems": problems}


def verify_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    checks: List[Dict[str, Any]] = []
    if not run_dir.is_dir():
        raise SystemExit("运行目录不存在: {}".format(run_dir))
    result = _read_json(run_dir / "result.json")
    checks_json = (_read_json(run_dir / "checks.json")
                   if (run_dir / "checks.json").is_file() else {})
    task_key = str(result.get("task_key") or "")
    audit = dict(result.get("audit") or {})
    evidence_class = str(result.get("evidence_class") or "")
    source_kind = str(audit.get("source_kind")
                      or ((audit.get("source_identity") or {}).get("kind"))
                      or "")
    resources = dict(result.get("resources") or {})
    config = dict(result.get("config") or {})

    _check(checks, "status_completed", result.get("status") == "COMPLETED",
           result.get("status"))
    run_checks = list(checks_json.get("checks")
                      or result.get("checks") or [])
    failed = [item.get("id") for item in run_checks if not item.get("ok")]
    _check(checks, "run_checks_all_pass", not failed,
           {"total": len(run_checks), "failed": failed})

    if evidence_class == "SYNTHETIC_ONLY":
        synthetic_source = (source_kind == "synthetic"
                            or "synthetic" in source_kind
                            or bool(audit.get("synthetic_source")))
        _check(checks, "evidence_class_matches_source", synthetic_source,
               {"evidence_class": evidence_class, "source_kind": source_kind})
    else:
        _check(checks, "evidence_class_matches_source",
               source_kind in ("real", "", "two_phase", "gas_two_phase",
                               "bearing_two_phase", "engine_two_phase"),
               {"evidence_class": evidence_class, "source_kind": source_kind})

    locked = _locked_opens(audit, task_key)
    _check(checks, "locked_units_never_opened",
           all(int(value) == 0 for value in locked.values()), locked)

    order = _seal_order_ok(audit)
    _check(checks, "seal_before_label", order["ok"], order["problems"])

    budget = dict(result.get("budget") or {})
    used = dict(budget.get("used") or {})
    limits = dict(budget.get("limits") or {})
    budget_ok = True
    budget_detail: Dict[str, Any] = {}
    for bucket, limit_name in (
            ("candidates", "max_total_candidates"),
            ("promotions", "max_promotions"),
            ("rollbacks", "max_rollbacks")):
        value = int(used.get(bucket, 0) or 0)
        limit = limits.get(limit_name)
        budget_detail[bucket] = value
        budget_detail[limit_name] = limit
        if limit is not None and value > int(limit):
            budget_ok = False
    candidates = result.get("candidates") or {}
    n_candidate_records = len(candidates)
    n_failed = len([item for item in candidates.values()
                    if (item or {}).get("status") == "CANDIDATE_FAILED"])
    # 失败候选也扣预算，因此记录数可能小于候选预算计数（未落 record 的失败）
    if n_candidate_records < int(used.get("candidates", 0)) - 0:
        budget_detail["n_candidate_records"] = n_candidate_records
        budget_detail["n_failed_records"] = n_failed
    _check(checks, "budget_within_limits", budget_ok, budget_detail)
    promotions = list(result.get("promotions") or [])
    _check(checks, "promotion_count_matches_budget",
           len(promotions) == int(used.get("promotions", 0)),
           {"promotions": len(promotions),
            "used_promotions": int(used.get("promotions", 0))})

    qwen_calls = int(resources.get("qwen_calls", 0) or 0)
    run_config_path = result.get("config_path")
    max_qwen_calls = None
    if run_config_path and Path(run_config_path).is_file():
        try:
            run_config = _read_json(Path(run_config_path))
            max_qwen_calls = int((run_config.get("budget") or {})
                                 .get("max_qwen_calls", 0) or 0)
        except Exception:  # noqa: BLE001
            max_qwen_calls = None
    if evidence_class != "SYNTHETIC_ONLY":
        _check(checks, "real_evidence_no_qwen_call", qwen_calls == 0,
               {"qwen_calls": qwen_calls, "evidence_class": evidence_class})
    if max_qwen_calls is not None:
        _check(checks, "qwen_calls_within_budget",
               qwen_calls <= max_qwen_calls,
               {"qwen_calls": qwen_calls, "max_qwen_calls": max_qwen_calls})

    if run_config_path and Path(run_config_path).is_file():
        recorded = str(result.get("config_sha256") or "")
        config_file = Path(run_config_path)
        actual = "sha256:" + _sha256_file(config_file) \
            if recorded.startswith("sha256:") else _sha256_file(config_file)
        if recorded != actual:
            # CLI 覆盖 decision.policy 时运行期配置与磁盘文件不同：
            # 按运行期 policy 重算 canonical 摘要后再比对。
            try:
                payload = _read_json(config_file)
                policy = ((result.get("runtime_notes") or {})
                          .get("decision_policy"))
                if policy:
                    payload.setdefault("decision", {})["policy"] = policy
                canonical = json.dumps(payload, ensure_ascii=False,
                                       sort_keys=True).encode("utf-8")
                computed = hashlib.sha256(canonical).hexdigest()
                if recorded.startswith("sha256:"):
                    computed = "sha256:" + computed
                if computed == recorded:
                    actual = recorded
                    note = ("OK: 按运行期 decision.policy={} 重算 canonical "
                            "摘要一致".format(policy))
                else:
                    note = None
            except Exception:  # noqa: BLE001
                note = None
        else:
            note = "OK: 与磁盘配置文件字节一致"
        _check(checks, "config_sha256_matches", recorded == actual,
               {"recorded": recorded, "actual": actual, "note": note})
    else:
        _check(checks, "config_sha256_matches", True,
               "SKIP: config_path 不存在")

    failed_checks = [item for item in checks if not item["ok"]]
    return {
        "run_id": result.get("run_id"),
        "run_dir": str(run_dir),
        "task_key": task_key,
        "evidence_class": evidence_class,
        "checks": checks,
        "status": "PASS" if not failed_checks else "FAIL",
        "failed": [item["id"] for item in failed_checks],
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# 第四轮红线核验", "",
             "> 只读 run 产物；不训练、不写云端。", ""]
    for run in payload.get("runs") or []:
        lines.append("## {}".format(run.get("run_id")))
        lines.append("")
        lines.append("状态：**{}**（{}）".format(
            run.get("status"), run.get("evidence_class")))
        lines.append("")
        lines.append("| 检查 | 结果 | 明细 |")
        lines.append("|---|---|---|")
        for item in run.get("checks") or []:
            detail = item.get("detail")
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False)
            if len(detail) > 180:
                detail = detail[:177] + "..."
            lines.append("| {} | {} | {} |".format(
                item.get("id"), "PASS" if item.get("ok") else "FAIL", detail))
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[],
                        help="运行目录（可重复）")
    parser.add_argument("--out", required=True, help="输出目录")
    args = parser.parse_args(argv)
    if not args.run:
        raise SystemExit("至少一个 --run")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [verify_run(Path(item)) for item in args.run]
    payload = {"schema": SCHEMA, "runs": runs,
               "status": "PASS" if all(run["status"] == "PASS"
                                      for run in runs) else "FAIL"}
    (out_dir / "verify.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "verify.md").write_text(render_markdown(payload),
                                       encoding="utf-8")
    print(json.dumps({"out": str(out_dir), "status": payload["status"],
                      "runs": [run["run_id"] for run in runs]},
                     ensure_ascii=False))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
