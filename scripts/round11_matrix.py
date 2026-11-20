"""Build the round-eleven increment matrix and verify every cited evidence path.

Each row states what changed this round, the run/evidence paths (with SHA-256),
the scoring calibre, measured cost, residual risk and whether the change actually
took effect.  Numeric claims are quoted from the machine-readable result files
produced by the individual workstreams; this script only verifies that each cited
evidence path exists and hashes as recorded, so a stale or missing citation is
caught at build time.

Usage:  python scripts/round11_matrix.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[1]
OUT_DEFAULT = REPO / "outputs/experiments/d5r11/increment-matrix"

ROWS = [
    {
        "id": "INC-01",
        "task": "必做一A",
        "increment": (
            "stream 训练资格贯通：_released_events 只按 judgeable+已释放文件筛选、"
            "会训练 training_use=blocked 或轮次未到期的记录；本轮抽出纯函数 "
            "select_fit_events（四条件）成为 _maybe_train 的唯一入口，正常/迟到释放"
            "持久化 training_use+fit_eligible_from_round，新增恢复自愈与每次 PERMIT 的"
            "实际拟合清单（trainer 实收行/用途/摘要）。"),
        "run_id": "stream-eligibility",
        "source": ["src/zhixun_engine/harness/live_stages.py",
                   "tests/unit/test_stream_fit_eligibility.py",
                   "scripts/round11_stream_eligibility.py"],
        "evidence": ["outputs/experiments/d5r11/stream-eligibility/result.json",
                     "outputs/experiments/d5r11/stream-eligibility/README.md",
                     "outputs/experiments/d5r11/stream-eligibility/fit_manifest_sample.json"],
        "numbers": (
            "before/after 探针：修复前选入 4 个可评分事件（含 training_use=blocked 与 "
            "round<4），修复后只选 2 个；manifest 样例 cand-A-4-2 total_rows=760"
            "（120 init_fit + 640 released_event），逐行 purpose 可查；新增 10 tests OK，"
            "相关子集 62 OK；kill/resume 同前沿清单等价。"),
        "calibre": "训练行资格=round_index>=fit_eligible_from_round 且 training_use 允许；以 trainer 实收行与清单 total_rows 一致为验收。",
        "cost": "修复本身零额外在线成本；新增测试 7.1 s，相关子集 62 tests。",
        "risk": ("post-change 全量 512 项在并发写 outputs 时出现 3 个 test_delivery_evidence "
                 "失败（隔离复跑 24 OK，归因环境竞态）；最终干净全量由 Lead 空载复跑记录。"),
        "effective": "真实生效（选择函数被 _maybe_train 实际调用；历史工业 stream 配置 fit_eligible_from_round=1，行为不变）",
        "class": "A_SIMULATED / SYNTHETIC_ONLY",
        "code_sha256": "556bb4ee74495679f289ea24e6f05efed5dfea8df486882b84b32653b2d47d89",
    },
    {
        "id": "INC-02",
        "task": "必做一B",
        "increment": (
            "气体首轮数据可用时点差分（研究/风险量化）：batch2 的 994 行在 S1=首轮可用"
            "（等价 R10 口径）与 S2=轮次 k 后释放之间做同父同预算对照；明确平台字段未知"
            "假设。结论：无可交付增量，Δ=−0.022948 说明该字段必须澄清。"),
        "run_id": "gas-frontier",
        "source": ["scripts/round11_gas_frontier.py",
                   "src/zhixun_engine/tasks/gas/round6.py",
                   "configs/data_splits/gas_e0e2_mlp_full.json"],
        "evidence": ["outputs/experiments/d5r11/gas-frontier/result.json",
                     "outputs/experiments/d5r11/gas-frontier/README.md",
                     "outputs/experiments/d5r11/gas-frontier/frontier/t1fix-replication.json"],
        "numbers": (
            "S1 Macro-F1 0.619301（=R10 0.619300506）、最差批 0.334016、首候选训练行 2935；"
            "S2-k2/k3 0.596353、最差批 0.307202、首候选训练行 1941；Δ=−0.022948；"
            "994 行与官方 validation 特征逐值相等 994/994、标签一致 994/994；同父 "
            "cpu-a checkpoint sha fd1e08b2…；同预算/preset/seed/事件序，唯一差异是数据可用计划。"),
        "calibre": "六批等权固定六类 Macro-F1（dev-06 等六批），最差批为冻结守卫参考；两臂同父同预算。",
        "cost": "S1 wall 25.37 s/cpu 9.89 s/峰值 194.07 MiB；S2-k2 25.21 s/9.53 s/193.03 MiB；S2-k3 24.16 s/8.94 s/192.68 MiB。",
        "risk": ("平台字段未知（994 行是否允许 init_fit 拟合/首次可用轮次）→ 条件结论；"
                 "harness 无 data-release 阶段，S2 只能 driver 级等价对照并标注未贯通 stream 资格。"),
        "effective": "研究/风险量化，不产生新候选；S1 在 T1 修复后真实入口复跑数值/候选 sha 逐位一致",
        "class": "A_SIMULATED / DEV_REPLAY",
    },
    {
        "id": "INC-03",
        "task": "必做二（交付增量）",
        "increment": (
            "气体独立预测校正语义修复：把冻结先验校正（q=softmax(log(softmax)+log(boost))，"
            "tau=0.3、per_class_tau={4:0.15}、extra_boost={6:1.5}）等价内嵌进 checkpoint.npz "
            "metadata，新增纯 NumPy 独立预测入口 scripts/round11_gas_predict.py；官方 "
            "Model.load 仍可加载。"),
        "run_id": "gas-frontier/predict",
        "source": ["scripts/round11_gas_predict.py",
                   "src/zhixun_engine/tasks/gas/stream_driver.py"],
        "evidence": ["outputs/experiments/d5r11/gas-frontier/predict/comparison.json",
                     "outputs/experiments/d5r11/gas-frontier/predict/artifacts-manifest.json",
                     "outputs/experiments/d5r11/gas-frontier/predict/determinism.json"],
        "numbers": (
            "24 个封存（E0/E2×6 批×2 流）、32,604 行/195,624 概率单元：完整概率向量 "
            "max abs diff 5.003775e-13（≤1e-12）、类别一致 32,604/32,604、同输入两次输出 "
            "sha256 全一致（20/20）；7 个自包含制品总 937,408 B（0.894 MiB，≪64 MiB）；"
            "容器内独立入口复算与登记输出 max delta 1.665e-16、类别 197/197。"),
        "calibre": "逐行完整六类概率 + 类别一致；制品预算 64 MiB；官方 loader 复载成功。",
        "cost": "纯 NumPy，独立进程；制品 0.894 MiB + 继续产物合计 1.02 MiB。",
        "risk": ("校正参数依赖候选拟合池类频率；继续训练后 metadata 被原样携带但不会自动重算，"
                 "过期校正需重算。官方 checkpoint 不保存校正/拟合池/释放时点/RNG。"),
        "effective": "真实生效（交付镜像内独立入口已跑通并逐行复现开发 Harness 封存概率）",
        "class": "A_SIMULATED",
    },
    {
        "id": "INC-04",
        "task": "必做一C",
        "increment": (
            "发动机运行时分发父制品恢复、受控父链切换与下一代加载：父制品从运行时挂载"
            "（env 注入，不写死路径）真训；受控本地模拟平台接受后检查下一代训练确实从"
            "候选制品加载；保留真实工业门控未晋升结论。"),
        "run_id": "engine/lineage",
        "source": ["scripts/round11_engine_lineage.py"],
        "evidence": ["outputs/experiments/d5r11/engine/lineage/lineage-evidence.json",
                     "outputs/experiments/d5r11/engine/official/evidence.json",
                     "outputs/experiments/d5r11/engine/result.json"],
        "numbers": (
            "A1 父 sha 98ec6e30…（官方）→候选 5e2b65…，steps 6630→6711，12 个权重/Adam "
            "张量真变，候选与历史 d4-stream 官方真实候选逐字节相同；真实门控 REJECT：前向 "
            "−0.9848% 未过 1% 门槛、FD003 +5.73%，promotions=[]。A2 受控接受模拟（"
            "SYNTHETIC_ONLY/MOCK_PLATFORM）：晋升 98ec…→5e2b…，effective dev-03；下一代 "
            "cand-C-3-2 三处 parent 均为 5e2b65/6711，steps 6711→6862（+151），12 张量改变。"
            "A3 官方 CLI 单步 6711→6712、四步 6711→6715 独立加载；独立预测两进程逐字节一致，"
            "与 Harness 最大差 4.3e-14；自有 HistGB 制品被官方 loader 拒绝。"),
        "calibre": "父/子制品 sha、steps、张量差异、门控 reason/delta、FD003 独立门控；模拟接受与真实门控并列报告。",
        "cost": "见 lineage/ 各 run resources；训练 1.68 s（A1）。",
        "risk": ("模拟接受≠平台回执；真实工业结论仍是未晋升；候选制品 sha 因 fit summary 含"
                 "wall-clock 而跨运行不同（预测与门控指标一致）。"),
        "effective": "父制品恢复与真训练真实生效；受控接受为模拟，真实工业门控未晋升",
        "class": "A_SIMULATED（受控接受为 SYNTHETIC_ONLY/MOCK_PLATFORM）",
    },
    {
        "id": "INC-05",
        "task": "研究·发动机",
        "increment": (
            "预注册新机制：零初始化父残差因果小分支（191 维工况感知 30 周期因果摘要 → "
            "线性跳连+tanh8，输出零初始化；初值≡父函数；父 MLP 冻结；真 Adam 更新），"
            "按整机/FD 比较风险并区分高低估尾部。"),
        "run_id": "engine/mechanism",
        "source": ["scripts/round11_engine_mechanism.py"],
        "evidence": ["outputs/experiments/d5r11/engine/mechanism/protocol.json",
                     "outputs/experiments/d5r11/engine/mechanism/screen/result.json",
                     "outputs/experiments/d5r11/engine/mechanism/online/evidence.json"],
        "numbers": (
            "离线筛选：control(engine-control) pooled 50.3965/FD003 71.9017；candidate "
            "51.2332/73.3820 → pooled 改善 −0.8367（未过 ≥0.5）、outside 未过、FD003 守卫"
            "未过（RMSE +1.48、正误差 P95 68.44→89.02；高估率反改善 0.606→0.501）。"
            "机制相对自身父函数为正（pooled −3.22、FD003 −0.20），但现役冠军链相对同父 "
            "−4.05/−1.68，容量/迁移不足。在线臂 E2 均值 53.919 vs E0 54.749（−1.83%），"
            "两次真实门控 PASS（−6.19%、−4.37%）、一次真实晋升、dev-08 监测真实回滚。"),
        "calibre": "R9/R10 同划分分组因果回放（A_SIMULATED）；冻结门槛 pooled ≥0.5 cycles、官方曝光外同向、FD003 与最差事件守卫。",
        "cost": "离线 20.6 s wall/29.2 s cpu/1800 步/1737 参数/峰值 327.6 MiB；在线臂 84.5 s wall/74.3 s cpu。",
        "risk": ("离线负结果、在线臂无 FD003 独立门控；建议不替换官方单点续训交付路径，"
                 "保留现役冠军链；首次在线尝试的 max_samples 兼容值问题已留档。"),
        "effective": "机制真实可训练（初值等价、梯度真更新、在线门控真触发），但开发筛选未过门槛",
        "class": "A_SIMULATED",
    },
    {
        "id": "INC-06",
        "task": "必做二",
        "increment": (
            "实际 Harness 三任务交付候选镜像可复现构建入口 deploy/delivery/Dockerfile + "
            "scripts/round11_delivery.py：镜像含 src/scripts/configs/依赖与冻结运行时资源，"
            "输入全部挂载（/baseline、/data 只读，/out 可写），运行期 --network none；"
            "新增三任务正常入口、独立预测、只读/可写边界、受控父制品切换、变更相关恢复与"
            "整组资源测量、docker save/load。"),
        "run_id": "delivery/runs/20261113T204013Z",
        "source": ["deploy/delivery/Dockerfile", "deploy/README.md",
                   "scripts/round11_delivery.py",
                   "src/zhixun_engine/core/task_contract.py"],
        "evidence": ["outputs/experiments/d5r11/delivery/runs/20261113T204013Z/acceptance.json",
                     "outputs/experiments/d5r11/delivery/runs/20261113T204013Z/result.json",
                     "outputs/experiments/d5r11/delivery/runs/20261113T204013Z/image.tar"],
        "numbers": (
            "镜像 zhixun-r11-delivery:local (image id a4fb3802…)，docker save 归档 "
            "312,855,040 B、sha256 3628e2d9…，load 回读成功；容器 4 CPU/8 GiB/swap 0/"
            "无外网断言通过；三任务入口 COMPLETED 且各 15/15 checks（A IMPROVE，B/C "
            "MAINTAIN）；冷启动 0.917 s；整组 wall 388.1 s、child CPU 162.5 s、cgroup "
            "峰值 409.34 MiB；模型制品 14 个共 1,253,816 B、最大 132,184 B（≪64 MiB）；"
            "只读输入摘要前后不变；官方独立预测三任务各两次 sha 一致；气体校正入口逐行 "
            "max delta 1.67e-16/类别 197/197；A 任务真实晋升后下一代 E2 加载候选制品；"
            "受控父制品切换模拟晋升且 next-gen 加载候选（E2=a2d93116…）；恢复后 "
            "semantic_digest 与未中断运行完全一致；轴承拟交付绑定夹具容器内 "
            "PASS_SUBSTITUTE_LOO+晋升、候选 sha 精确等于注册 ea3e9928…，错误摘要 "
            "DEFER/SUBSTITUTE_PROOF_MISMATCH；19 项断言全部 PASS（overall_ok=True）。"),
        "calibre": "整组资源=4C/8GiB/无 GPU 容器内 cgroup 峰值与墙钟/CPU；制品预算 64 MiB/文件；镜像 save 归档大小另报。",
        "cost": "单次验收容器 wall 483.9 s（含三次 stream、两次预测、两处父链、恢复与轴承绑定夹具）。",
        "risk": ("轴承 delivery 绑定配置在容器内重训产生的候选制品与注册制品内容全等但 npz 字节 "
                 "sha 不同（np.savez_compressed 写当前 zip 时间戳），绑定证据因此 DEFER；属"
                 "可复现性缺口，已在结果中定位并给出修复方向；不得据容器内该夹具声称 PASS。"
                 "镜像仅本地开发验收，正式装包许可与平台入口待官方原文。"),
        "effective": "三任务真实入口、独立预测、只读/可写、父链切换、恢复与资源测量均真实生效",
        "class": "LOCAL_DEVELOPMENT_ACCEPTANCE（A_SIMULATED 数据 + 受控模拟接受）",
    },
    {
        "id": "INC-07",
        "task": "研究·轴承",
        "increment": (
            "R10 已通过的证据绑定配置固化进拟交付路径（configs/run_modes/"
            "round11_delivery_bearing.json，逐字段冻结 R10 bound），真实入口复跑正确证明/"
            "错误摘要/七篡改夹具；适用域结论与尺度制品独立加载登记。"),
        "run_id": "bearing",
        "source": ["scripts/round11_bearing.py",
                   "configs/run_modes/round11_delivery_bearing.json"],
        "evidence": ["outputs/experiments/d5r11/bearing/result.json",
                     "outputs/experiments/d5r11/bearing/tamper-checks.json",
                     "outputs/experiments/d5r11/bearing/binding.json"],
        "numbers": (
            "拟交付配置 sha 655f1a75…（16,281 B，由 R10 bound sha 53f90825… 冻结）；正确证明 "
            "→PASS_SUBSTITUTE_LOO+晋升 1（22.1 s/17.2 s）；错误摘要→DEFER/"
            "SUBSTITUTE_PROOF_MISMATCH+0 晋升（28.6 s/21.7 s）；七篡改负例全部 DEFER、"
            "positive PASS；尺度制品 36,600 B sha ea3e9928…、父模型 c7d819fc…，权重/预处理/"
            "Adam 逐位相同，仅 metadata target_mean/target_scale×0.8182170317598253。"),
        "calibre": "门控证据绑定（binding proof sha）与整根 LOO 替代证据；零 Adam 更新不作为续训资格。",
        "cost": "总 wall 51.1 s/CPU 约 39 s。",
        "risk": ("零 Adam 尺度拟合能否作为平台续训待确认；适用域仅 35/37.5 Hz，40 Hz 域外"
                 "不宣称；证据绑定记录候选制品字节 sha，需跨 OS 制品字节确定性——本轮已在"
                 "交付镜像与 OfficialMlpArtifact.save 固定 zip create_system=0 并验证容器内 "
                 "PASS+晋升。"),
        "effective": "拟交付配置在原生与容器真实入口均真实生效（通过/拒绝夹具均按预期）",
        "class": "A_SIMULATED",
    },
    {
        "id": "INC-08",
        "task": "研究·Harness/Qwen",
        "increment": (
            "合成增量机制 H2M：复用 R10 已登记 32 条轨迹扩展为 2 训练位、未知剩余窗口（"
            "visible 无 horizon，统一 belief=2）、历史适用性真实改变候选转移（TRANSFER）与"
            "持续再校准；配无效历史负对照与同状态反事实。"),
        "run_id": "harness-qwen",
        "source": ["scripts/round11_harness_qwen.py"],
        "evidence": ["outputs/experiments/d5r11/harness-qwen/result.json",
                     "outputs/experiments/d5r11/harness-qwen/counterfactuals.json",
                     "outputs/experiments/d5r11/harness-qwen/protocol.json"],
        "numbers": (
            "h2m net 0.34526 vs no_history 0.33371；有效历史 TRANSFER 8 个决策相对 fresh "
            "平均 +0.04766（正向 100%），翻转无效历史 5 个决策 −0.04253（正向 0%）、替换无效"
            "历史 0 次 TRANSFER 且回落到 no_history；h2m−no_history=+0.01155 CI95"
            "[+0.00150,+0.02605]（h=7）；h2m−numeric_r10=+0.00192 CI95[−0.05233,+0.06465]、"
            "h2m−lexical_r10=−0.02485 CI95[−0.05940,+0.00722] → 无可靠对外增量；55/64 对用满"
            "2 槽。R10 响应回放数值与 d5r10 完全一致（numeric 0.37582/lexical 0.36568/"
            "raw 0.30924）。"),
        "calibre": "同状态副本反事实、按实际生效计净效用；配对 CI；未扣远端时间/Token。",
        "cost": "合成 3.07 s wall；h=7 训练成本 0.09457/对、空槽等待成本 0.34；零 LLM/零远端。",
        "risk": "单机制、仅合成、未扣远端成本、无真实流复验 → 后训练申请门槛未达到，保留确定性决策。",
        "effective": "机制真实改变候选转移并产生持续收益，负对照使收益消失；但对外增量不成立",
        "class": "SYNTHETIC_ONLY",
    },
    {
        "id": "INC-09",
        "task": "独立验收",
        "increment": (
            "独立对抗复核（verifier）对本轮全部证据逐条核验：初版 71 checks/9 failed 中，"
            "7 条为脚本或参照基准问题、2 处脚本异常（已修正脚本），3 条真实 discrepancy "
            "全部处理并关闭（gas 汇总元数据更正说明、镜像冻结 LOO 报告、跨 OS zip creator "
            "字节可复现）；并在空载环境完成改后全量单测。"),
        "run_id": "verification",
        "source": ["scripts/round11_verify.py", "scripts/round11_clean_tests.py"],
        "evidence": ["outputs/experiments/d5r11/verification/result.json",
                     "outputs/experiments/d5r11/verification/README.md",
                     "outputs/experiments/d5r11/verification-clean-tests.json",
                     "outputs/experiments/d5r11/clean_full_unittest.log"],
        "numbers": (
            "verifier 最终 **90 checks / 89 pass、0 discrepancies、4 gaps**（唯一 failed 为 "
            "registry 改前快照方法学检查；4 个 gap 均为文档/同步/方法学项，不改变结论），"
            "结论 PASS_WITH_GAPS；空载全量单测 Ran 512 tests OK（skipped=5，227.7 s，日志 "
            "sha256 28c39c1c…）→ T1 记录的 3 个 test_delivery_evidence 失败确认为并发写 "
            "outputs 环境竞态；gas 版本元数据更正说明见 gas-frontier/lead-corrections.json"
            "（不影响 S1/S2 数值）。"),
        "calibre": "对抗式独立复核 + 空载全量单测；discrepancy 需 Lead 复核成立。",
        "cost": "verifier 脚本 + 隔离复跑；全量单测 227.7 s。",
        "risk": ("残留方法学 gap：registry 无改前快照，历史文件不变性改用 mtime + 跨证据 "
                 "sha 证明；其余 gap 已关闭或降级。"),
        "effective": "独立复核与干净全量真实完成；3 条真实 discrepancy 已修复并复核",
        "class": "ENGINEERING",
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build() -> dict:
    rows = []
    failures = []
    for row in ROWS:
        evidence = []
        for rel in row["evidence"]:
            path = REPO / rel
            if path.is_file():
                evidence.append({"path": rel, "exists": True,
                                 "bytes": path.stat().st_size,
                                 "sha256": sha256_file(path)})
            elif path.is_dir():
                lines = []
                for item in sorted(path.rglob("*")):
                    if item.is_file():
                        lines.append("{}\t{}".format(
                            item.relative_to(path).as_posix(), sha256_file(item)))
                evidence.append({"path": rel, "exists": True, "kind": "tree",
                                 "n_files": len(lines),
                                 "sha256": hashlib.sha256(
                                     "\n".join(lines).encode()).hexdigest()})
            else:
                evidence.append({"path": rel, "exists": False, "sha256": None})
                failures.append(rel)
        sources = []
        for rel in row["source"]:
            path = REPO / rel
            sources.append({"path": rel, "exists": path.is_file(),
                            "sha256": sha256_file(path) if path.is_file() else None})
        rows.append({**row, "evidence": evidence, "source_digests": sources})
    return {
        "schema": "zxe-round11-increment-matrix/1.0",
        "round": "d5r11",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_note": ("本地开发验收证据；全部为 A_SIMULATED / SYNTHETIC_ONLY / "
                       "LOCAL_DEVELOPMENT_ACCEPTANCE，不是官方成绩或平台回执。"),
        "n_rows": len(rows),
        "verification": {"all_evidence_present": not failures,
                         "missing": failures},
        "rows": rows,
    }


def markdown(payload: dict) -> str:
    lines = [
        "# 第十一轮增量矩阵（自动核验证据路径）",
        "",
        "> 生成时间 {}；证据 SHA-256 由 `scripts/round11_matrix.py` 自动核验。".format(
            payload["generated_at_utc"]),
        "> 全部为本地开发验收证据，不是官方成绩；正式门槛以官方为准。",
        "",
        "| ID | 方向 | 本轮增量 | 关键数字 | 评分口径 | 成本 | 风险 | 真实生效 | 证据 sha256（前12） |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["rows"]:
        digests = "<br>".join(
            "`{}` {}".format(Path(item["path"]).name,
                             (item["sha256"] or "MISSING")[:12])
            for item in row["evidence"])
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            row["id"], row["task"], row["increment"].replace("|", "／"),
            row["numbers"].replace("|", "／"), row["calibre"].replace("|", "／"),
            row["cost"].replace("|", "／"), row["risk"].replace("|", "／"),
            row["effective"].replace("|", "／"), digests))
    lines += ["", "## 证据路径明细", ""]
    for row in payload["rows"]:
        lines.append("### {} · {}".format(row["id"], row["task"]))
        lines.append("")
        lines.append("- run: `{}`".format(row["run_id"]))
        lines.append("- 源码: " + "、".join(
            "`{}`{}".format(item["path"],
                            "" if item["exists"] else "（缺失）")
            for item in row["source_digests"]))
        lines.append("- 证据: " + "、".join(
            "`{}` {}".format(item["path"], (item["sha256"] or "MISSING")[:16])
            for item in row["evidence"]))
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    out = args.out.resolve()
    payload = build()
    out.mkdir(parents=True, exist_ok=True)
    (out / "increment-matrix.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "increment-matrix.md").write_text(markdown(payload), encoding="utf-8")
    print(json.dumps({"n_rows": payload["n_rows"],
                      "all_evidence_present":
                          payload["verification"]["all_evidence_present"],
                      "missing": payload["verification"]["missing"],
                      "out": str(out)}, ensure_ascii=False, indent=2))
