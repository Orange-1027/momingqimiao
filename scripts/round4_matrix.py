"""第四轮最终矩阵：同一配置下规则 / Mock（零网络）/ Qwen（授权守卫）三跑对照。

对每个任务，用**同一个** drift 配置、同一候选菜单、同一预算，仅切换
``--decision-policy`` 运行统一 stream，随后复用 ``round4_compare`` 抽取逐事件
决策差异、生效时点、指标变化与成本，输出：

    <out>/<prefix>-<policy>/        # 各策略 run
    <out>/matrix.json              # 三跑汇总
    <out>/compare-rule-vs-<policy>/comparison.{json,md}

本脚本不训练额外模型、不写云端；真实证据下 qwen 策略必须 fail-closed
（零网络、全规则回退），由 run 的 checks/llm 节与 ``round4_verify`` 交叉核验。

用法::

    ./.venv/Scripts/python.exe -X utf8 scripts/round4_matrix.py `
      --task A --config configs/drift/gas_stream_r4.json `
      --out-root outputs/experiments/d5-final --prefix gas-r4

"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
HARNESS = REPO_ROOT / "scripts" / "run_unified_harness.py"
SCHEMA = "zxe-round4-matrix/1.0"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import round4_compare as compare  # noqa: E402


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime())


def _run_stream(*, task: str, config: Path, policy: str,
                out_root: Path, experiment_id: str,
                extra_env: Optional[Dict[str, str]] = None
                ) -> Dict[str, Any]:
    command = [
        str(PYTHON), "-X", "utf8", str(HARNESS), "stream",
        "--task", task, "--config", str(config),
        "--out-root", str(out_root), "--experiment-id", experiment_id,
        "--decision-policy", policy,
    ]
    import os
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.update(extra_env or {})
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(REPO_ROOT), env=env,
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
    elapsed = round(time.perf_counter() - started, 3)
    run_dir = out_root / experiment_id
    record = {"policy": policy, "experiment_id": experiment_id,
              "command": command, "returncode": completed.returncode,
              "elapsed_seconds": elapsed, "run_dir": str(run_dir),
              "stdout_tail": (completed.stdout or "")[-2000:],
              "stderr_tail": (completed.stderr or "")[-2000:]}
    if (run_dir / "result.json").is_file():
        record["summary"] = compare.summarize_run(run_dir)
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["A", "B", "C"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--policies", default="rule,mock,qwen")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    config = Path(args.config)
    if not config.is_file():
        raise SystemExit("配置不存在: {}".format(config))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    stamp = _stamp()
    runs: List[Dict[str, Any]] = []
    for policy in policies:
        experiment_id = "{}-{}-{}".format(args.prefix, policy, stamp)
        run_dir = out_root / experiment_id
        if args.skip_existing and (run_dir / "result.json").is_file():
            runs.append({"policy": policy, "experiment_id": experiment_id,
                         "skipped": True,
                         "run_dir": str(run_dir),
                         "summary": compare.summarize_run(run_dir)})
            continue
        runs.append(_run_stream(task=args.task, config=config,
                                policy=policy, out_root=out_root,
                                experiment_id=experiment_id))
    matrix = {"schema": SCHEMA, "task_key": args.task,
              "config": str(config), "policies": policies, "runs": runs}
    (out_root / "matrix-{}.json".format(args.prefix)).write_text(
        json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")

    base = next((run for run in runs if run["policy"] == "rule"
                 and run.get("summary")), None)
    comparisons = []
    if base is not None:
        for run in runs:
            if run is base or not run.get("summary"):
                continue
            comparison = compare.compare_runs(base["summary"],
                                              run["summary"])
            comparison["other_policy"] = run["policy"]
            comparisons.append(comparison)
            compare_dir = out_root / "compare-{}-vs-{}".format(
                args.prefix, run["policy"])
            compare_dir.mkdir(parents=True, exist_ok=True)
            (compare_dir / "comparison.json").write_text(
                json.dumps({"schema": "zxe-round4-compare/1.0",
                            "task_key": args.task,
                            "runs": [base["summary"], run["summary"]],
                            "comparisons": [comparison]},
                           ensure_ascii=False, indent=2), encoding="utf-8")
            (compare_dir / "comparison.md").write_text(
                compare.render_markdown([base["summary"], run["summary"]],
                                        [comparison], args.task),
                encoding="utf-8")
    matrix["comparisons"] = comparisons
    (out_root / "matrix-{}.json".format(args.prefix)).write_text(
        json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {"task": args.task, "runs": [
        {"policy": run["policy"],
         "status": ((run.get("summary") or {}).get("status")),
         "checks": ((run.get("summary") or {}).get("checks")),
         "mean_E2": ((run.get("summary") or {}).get("mean_E2"))}
        for run in runs], "comparisons": len(comparisons),
        "all_ok": all(run.get("returncode") == 0 for run in runs)}
    print(json.dumps(brief, ensure_ascii=False))
    return 0 if brief["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
