"""Build and verify the round-eleven "existing results reference table".

Every row names the source entry points, the run/evidence paths (with SHA-256),
the scoring calibre, the measured cost, the residual risk and whether the
change really took effect.  The script is read-only: it re-hashes existing
evidence and extracts already-recorded numbers; it never re-runs an experiment.

Usage:
    python scripts/round11_references.py            # verify + write json/markdown
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[1]
OUT_DEFAULT = REPO / "outputs/experiments/d5r11/reference-table"

# Each entry: id, dimension, claim, evidence files (repo-relative), source files,
# scoring calibre, cost note, risk, effective flag, evidence class, extract spec
# (dotted paths into result.json for recorded numbers).
REFERENCES = [
    {
        "id": "OFFICIAL-PROTOCOL",
        "dimension": "三官方包两代真续训 / 独立预测 / Linux 限额容器 / docker save-load",
        "claim": "三个官方 CPU 包在 4 CPU / 8 GiB / 无 GPU 容器内各做两代 --from-baseline → --resume 真续训并独立预测，两次预测输出逐字节一致，镜像 save/load 回读成功。",
        "evidence": [
            "outputs/experiments/d5r10/protocol-linux/result.json",
            "outputs/experiments/d5r10/protocol-linux/build/Dockerfile",
        ],
        "sources": ["scripts/round10_protocol.py"],
        "calibre": "官方包公开训练池（A 445 / B 7032 / C 113089 行）两代 checkpoint：metadata steps/epochs 增量、权重与 Adam 张量变化、validation 前后指标、predict 16 行两次 sha256 一致；cgroup cpu.max=4/8、memory.max=8GiB。",
        "cost": "见 result.json：三任务各自容器 wall/CPU 与 cgroup_peak_bytes；归档 archive_bytes（约 72.2 MB）。",
        "risk": "该镜像只含官方 baselines 协议测试代码，不含实际 Harness 三任务入口；gpu/cpu 限额来自本机 Docker，正式环境待官方确认。",
        "effective": "真实生效（官方格式两代续训与预测）",
        "evidence_class": "OFFICIAL_PACKAGE_PROTOCOL",
        "extract": {
            "image": "image", "image_id": "image_id", "archive_bytes": "archive_bytes",
            "archive_sha256": "archive_sha256",
        },
    },
    {
        "id": "STREAM-BEARING",
        "dimension": "统一 stream 轴承从官方父模型真训（第三轮）",
        "claim": "轴承真实 A 包 dev 流从官方父模型 825 步真训到 832 步，权重与 Adam 张量变化，前向门控未晋升，语义判定 MAINTAIN。",
        "evidence": [
            "outputs/experiments/d4-stream/bearing-stream-r1-20261112T143000Z/result.json",
            "configs/drift/bearing_stream_r1.json",
        ],
        "sources": ["scripts/run_unified_harness.py", "src/zhixun_engine/harness/live_runner.py"],
        "calibre": "5 事件等权分钟 RMSE（E0 392.131343 vs E2 392.131343），逐设备与最差事件；步数/张量摘要来自 ledger 与候选制品。",
        "cost": "见 result.json resources：wall 25.839 s / CPU 20.547 s / peak RSS 53.746 MiB / train steps 832。",
        "risk": "历史运行未按 fit_eligible_from_round 校验拟合资格（本轮 T1 修复）；门控未晋升，故无性能声明。",
        "effective": "权重与 Adam 真实更新；候选未晋升",
        "evidence_class": "A_SIMULATED",
        "extract": {"verdict": "verdict.status",
                    "E0_mean_rmse": "verdict.detail.E0_mean_rmse",
                    "E2_mean_rmse": "verdict.detail.E2_mean_rmse",
                    "checks": "checks_summary", "resources": "resources"},
    },
    {
        "id": "STREAM-ENGINE",
        "dimension": "统一 stream 发动机从官方父模型真训（第三轮）",
        "claim": "发动机真实 A 包 12 事件流从官方父模型 6630 步真训到 6711 步，12 个权重与 Adam 张量变化，门控未晋升。",
        "evidence": [
            "outputs/experiments/d4-stream/engine-stream-r1-20261112T143000Z/result.json",
            "configs/drift/engine_stream_r1.json",
        ],
        "sources": ["scripts/run_unified_harness.py", "src/zhixun_engine/tasks/engine_rul/"],
        "calibre": "12 事件 cycles RMSE（E0 静态 vs E2 自适应），逐事件 pooled；步数/张量来自候选制品。",
        "cost": "见 result.json resources。",
        "risk": "同 STREAM-BEARING 的资格缺口历史风险；候选未晋升。",
        "effective": "权重与 Adam 真实更新；候选未晋升",
        "evidence_class": "A_SIMULATED",
        "extract": {"verdict": "verdict.status",
                    "E0_mean_rmse": "verdict.detail.E0_mean_rmse",
                    "E2_mean_rmse": "verdict.detail.E2_mean_rmse",
                    "checks": "checks_summary", "resources": "resources"},
    },
    {
        "id": "GAS-OFFICIAL-PARENT",
        "dimension": "气体官方父链真续训（第十轮）",
        "claim": "气体从官方 80 步 checkpoint 出发，经被拒候选仍取现役父、再晋升后从 195 步续到 415 步；本地开发成绩约 0.619301。WSL 完整回放与 Linux 复验已有记录。",
        "evidence": [
            "outputs/experiments/d5r10/gas-official-parent-repro/official-parent/result.json",
            "outputs/experiments/d5r10/gas-official-parent-wsl-verified/official-parent/result.json",
        ],
        "sources": ["scripts/round10_gas_parent.py"],
        "calibre": "六批等权固定六类 Macro-F1；候选/晋升数与对照臂 2/2 不同（实验臂 3/1），差值含策略路径中介效应。",
        "cost": "见 result.json resources。",
        "risk": "init_fit 含曾属官方验证的 batch2 994 行，合规取决于平台首次可拟合时点（本轮 T2 差分核验）。",
        "effective": "从官方父制品真实续训；晋升真实生效",
        "evidence_class": "A_SIMULATED",
        "extract": {"verdict": "verdict.status",
                    "resources": "resources", "checks": "checks_summary"},
    },
    {
        "id": "LINUX-ENGINE-RESOURCE",
        "dimension": "真实 Harness Linux 资源（第九轮）",
        "claim": "发动机实际 Harness 在四逻辑 CPU、每进程 8 GiB 上限下完成 13 事件、两晋升一回滚，记录进程树峰值、冷启动与 CPU 秒。",
        "evidence": [
            "outputs/experiments/d5r9/linux-resource-final/measurement.json",
            "outputs/experiments/d5r9/runs/rule-linux-final/result.json",
        ],
        "sources": ["scripts/round9_linux_resources.py", "scripts/measure_windows_resources.py"],
        "calibre": "进程树峰值 RSS、cold import 秒、child_cpu_seconds、wall；cgroup/进程级限额（非整组交付镜像）。",
        "cost": "见 measurement.json。",
        "risk": "进程级/单任务证据，不等同三任务同镜像整组 4C8G 验收（本轮 T4 补）。",
        "effective": "真实生效",
        "evidence_class": "A_SIMULATED",
        "extract": {"cpus": "cpus", "as_limit": "as_limit_per_process_bytes",
                    "cold_import_seconds": "cold_import_seconds",
                    "process_tree_peak_rss_mib": "process_tree_peak_rss_mib",
                    "wall_seconds": "wall_seconds"},
    },
    {
        "id": "FAULT-SUITE",
        "dimension": "两阶段数据源 / 延迟缺失反馈 / 重复回执 / 候选超时失败 / 断点恢复 / 回滚",
        "claim": "数据源验收与 stream 合成故障套件覆盖 14 项检查；统一 run 适配、中断恢复与回滚语义等价已有证据。",
        "evidence": [
            "outputs/experiments/d4-stream/synthetic-fault-20261112T123926Z/suite.json",
            "outputs/experiments/d2-unified/summary.json",
        ],
        "sources": ["scripts/run_data_source_acceptance.py", "scripts/run_stream_fault_suite.py"],
        "calibre": "逐项布尔 checks（封存前拒绝标签、篡改封存失败、断点恢复语义 digest 等价、延迟/缺失/重复回执）；合成夹具 SYNTHETIC_ONLY。",
        "cost": "见 suite.json。",
        "risk": "合成故障矩阵不覆盖本轮新改的资格/父链路径，本轮只补变更相关恢复。",
        "effective": "真实生效（合成故障路径）",
        "evidence_class": "SYNTHETIC_ONLY",
        "extract": {"checks": "checks_summary", "resources": "resources"},
    },
    {
        "id": "BEARING-GATE-BINDING",
        "dimension": "轴承尺度制品与门控证据绑定",
        "claim": "R9 拒绝七个篡改证据负例；R10 真实入口复跑正确证明晋升、错误摘要 DEFER；轴承冻结 339.231810 min 来自两根 37.5 Hz 门控设备。",
        "evidence": [
            "outputs/experiments/d5r10/bearing-gate-repro/result.json",
            "outputs/experiments/d5r9/bearing/result.json",
            "outputs/experiments/d5r7/runs/bearing-control/result.json",
        ],
        "sources": ["scripts/round10_bearing_gate.py", "src/zhixun_engine/tasks/bearing/substitute_evidence.py"],
        "calibre": "5 事件等权分钟 RMSE（E0 392.131343 → E2 339.231810，最差事件 675.735）；门控判定 PASS_SUBSTITUTE_LOO / DEFER 与证据摘要绑定。",
        "cost": "见 result.json resources。",
        "risk": "零 Adam 更新的尺度拟合能否作为平台续训待确认；泛化取决于独立设备。",
        "effective": "证据绑定真实生效；尺度校正真实生效",
        "evidence_class": "A_SIMULATED",
        "extract": {"verdict": "verdict.status",
                    "E2_mean_rmse": "verdict.detail.E2_mean_rmse",
                    "checks": "checks_summary"},
    },
    {
        "id": "DECISION-PAIRED",
        "dimension": "动作成对反事实 / 整流策略 / Qwen 等信息比较 / LoRA",
        "claim": "R9 六个 TRAIN/WAIT 配对与 R10 两个轻重预设配对已有结果；R10 统一解析下强数值规则净效用 0.37582 > 同文本 0.36568 > 原始 Qwen 0.30924 等，LoRA 与协作未超过等信息强规则。",
        "evidence": [
            "outputs/experiments/d5r9/harness/comparison-final.json",
            "outputs/experiments/d5r10/harness-run/result.json",
            "outputs/experiments/d5r10/decision-normalized/result.json",
        ],
        "sources": ["scripts/round9_harness.py", "scripts/round10_harness.py", "scripts/round10_decision.py"],
        "calibre": "同状态复制分支、按实际生效计净效用；32 条基础轨迹每机制四条，价差需按基础流配对；未扣远端时间与 Token。",
        "cost": "见 result.json。",
        "risk": "配对集中于同一发动机流；效用未扣远端成本，不能直接作为后训练申请依据。",
        "effective": "实际生效后计值；Qwen 未超过强规则",
        "evidence_class": "A_SIMULATED / SYNTHETIC_ONLY",
        "extract": {"frozen_check": "frozen_check"},
    },
    {
        "id": "RECORD-EXPORT",
        "dimension": "实验记录离线导出",
        "claim": "实验记录导出链（映射、回读、脱敏）已在 d0-cloud-sync 下验证，可复用同一导出链追加本轮记录。",
        "evidence": [
            "src/zhixun_engine/adapters/experiment/export_offline.py",
            "outputs/experiments/d0-cloud-sync",
        ],
        "sources": ["src/zhixun_engine/adapters/experiment/export_offline.py"],
        "calibre": "17 条既有记录直接引用 + 90 条派生；12 字段完整；源文件哈希未变；无云端写入。",
        "cost": "本地只读导出。",
        "risk": "正式云端记录规范与同步通道待 SDK/队长授权。",
        "effective": "离线记录真实生成；无云端写入",
        "evidence_class": "A_SIMULATED",
        "extract": {},
    },
    {
        "id": "CONTROL-FROZEN",
        "dimension": "冻结强对照（工业三任务）",
        "claim": "气体六批等权固定六类 Macro-F1 0.754392（最差批 0.642785，乙醛 0/744）；轴承五事件等权 339.231810 分钟；发动机 12 开发事件 pooled 50.396472 cycles、FD003 71.901748、13 事件等权 50.902531。",
        "evidence": [
            "outputs/experiments/d5r8/runs/gas-control/result.json",
            "outputs/experiments/d5r7/runs/bearing-control/result.json",
            "outputs/experiments/d5r8/runs/engine-control/result.json",
        ],
        "sources": ["scripts/round8_bearing.py", "scripts/round9_engine.py"],
        "calibre": "气体=六批等权固定六类 Macro-F1；轴承=5 事件等权分钟 RMSE；发动机=12 开发事件 pooled cycles RMSE（另报 13 事件等权与 FD003 子集）。均为本地已反复观察的开发流。",
        "cost": "见各 result.json resources。",
        "risk": "三项成绩来自已反复观察的本地开发流，独立性与选模偏差已记录；不是官方成绩。",
        "effective": "历史冻结冠军，保留作开发强对照",
        "evidence_class": "A_SIMULATED",
        "extract": {"verdict": "verdict.status", "resources": "resources"},
    },
    {
        "id": "LINEAGE-AUDIT",
        "dimension": "加载与父链审计",
        "claim": "R10 父链/加载审计核对三任务制品张量、优化器与父链来源；气体 994 行重叠映射与发动机 39 台/7,581 行重叠已有审计结论可引用。",
        "evidence": [
            "outputs/experiments/d5r10/lineage/result.json",
            "outputs/experiments/d5r7/split-audit.json",
        ],
        "sources": ["scripts/round10_lineage.py"],
        "calibre": "逐值特征匹配、SHA-256 与张量比较；重叠行数统计。",
        "cost": "本地只读。",
        "risk": "重叠样本的拟合合规取决于首次可拟合时点（本轮 T2/T1 核验）。",
        "effective": "审计结论真实",
        "evidence_class": "A_SIMULATED",
        "extract": {},
    },
    {
        "id": "UNIT-TESTS",
        "dimension": "工程测试基线",
        "claim": "第十轮收口全量单测 502 项通过、5 跳过（Linux 兼容跳过），本轮以此为改动基线。",
        "evidence": ["outputs/experiments/d5r10/unit-tests-stable.log"],
        "sources": ["tests/unit"],
        "calibre": "unittest discover tests/unit；502 tests OK (skipped=5)。",
        "cost": "117.047 s。",
        "risk": "Windows 主机口径；Linux 目标环境需重建后复验。",
        "effective": "测试真实通过",
        "evidence_class": "ENGINEERING",
        "extract": {},
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_path(path: Path) -> dict:
    if path.is_dir():
        rows = []
        n_bytes = 0
        for item in sorted(path.rglob("*")):
            if item.is_file():
                n_bytes += item.stat().st_size
                rows.append("{}\t{}".format(item.relative_to(path).as_posix(),
                                            sha256_file(item)))
        return {"kind": "tree", "exists": True, "n_files": len(rows),
                "n_bytes": n_bytes,
                "sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest()}
    if path.is_file():
        return {"kind": "file", "exists": True, "bytes": path.stat().st_size,
                "sha256": sha256_file(path)}
    return {"kind": "missing", "exists": False, "sha256": None}


def dotted(payload, spec: str):
    node = payload
    for part in spec.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def extract_numbers(path: Path, extract: dict) -> dict:
    if path.suffix != ".json" or not extract:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return {key: dotted(payload, spec) for key, spec in extract.items()}


def build() -> dict:
    rows = []
    for entry in REFERENCES:
        evidence = []
        for rel in entry["evidence"]:
            path = REPO / rel
            evidence.append({"path": rel, **digest_path(path)})
        sources = []
        for rel in entry["sources"]:
            sources.append({"path": rel, **digest_path(REPO / rel)})
        numbers = {}
        for item in evidence:
            if not item["exists"]:
                continue
            values = extract_numbers(REPO / item["path"], entry["extract"])
            if values:
                numbers[item["path"]] = values
        rows.append({
            "id": entry["id"], "dimension": entry["dimension"],
            "claim": entry["claim"], "scoring_calibre": entry["calibre"],
            "cost": entry["cost"], "risk": entry["risk"],
            "effective": entry["effective"],
            "evidence_class": entry["evidence_class"],
            "evidence": evidence, "sources": sources,
            "recorded_numbers": numbers,
        })
    failures = [row["id"] for row in rows
                if any(not item["exists"] for item in row["evidence"])]
    payload = {
        "schema": "zxe-round11-reference-table/1.0",
        "round": "d5r11",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_note": ("所有行都是本地开发验收证据，不是官方成绩；已按要求区分 "
                       "A_SIMULATED / SYNTHETIC_ONLY / OFFICIAL_PACKAGE_PROTOCOL。"),
        "n_rows": len(rows),
        "verification": {"all_evidence_present": not failures,
                         "missing": failures},
        "rows": rows,
    }
    return payload


def markdown(payload: dict) -> str:
    lines = [
        "# 第十一轮既有成果引用表（自动核验）",
        "",
        "> 生成时间 {}；证据路径与 SHA-256 由脚本 `scripts/round11_references.py` 自动核验。".format(
            payload["generated_at_utc"]),
        "> 全部为本地开发验收证据，不是官方成绩。",
        "",
        "| ID | 维度 | 结论摘要 | 评分口径 | 成本 | 风险 | 是否真实生效 | 证据（SHA-256 前 12 位） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["rows"]:
        digests = "<br>".join(
            "`{}` {}".format(item["path"].split("/")[-1],
                             (item["sha256"] or "MISSING")[:12])
            for item in row["evidence"])
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            row["id"], row["dimension"], row["claim"].replace("|", "／"),
            row["scoring_calibre"].replace("|", "／"),
            row["cost"].replace("|", "／"), row["risk"].replace("|", "／"),
            row["effective"].replace("|", "／"), digests))
    lines += ["", "## 关键记录数字（原样摘自既有 result.json）", ""]
    for row in payload["rows"]:
        if row["recorded_numbers"]:
            lines.append("### {}".format(row["id"]))
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(row["recorded_numbers"], ensure_ascii=False,
                                    indent=2)[:4000])
            lines.append("```")
            lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    out = args.out.resolve()
    payload = build()
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference-table.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "reference-table.md").write_text(markdown(payload), encoding="utf-8")
    print(json.dumps({
        "n_rows": payload["n_rows"],
        "all_evidence_present": payload["verification"]["all_evidence_present"],
        "missing": payload["verification"]["missing"],
        "out": str(out),
    }, ensure_ascii=False, indent=2))
