# 智训引擎交付索引（最终版）

本文件由 T5（delivery-evidence）在第三轮最终整合时更新（2026-11-12），是**工程内部交付索引**，
把「赛题要求 → 工程入口 → 可复现测试 → 证据路径 → 本地/平台状态」串起来。
要求级映射主表、证据类别定义与待核实项见 `docs/requirements-trace.md`；
人工报告由 Lead 在竞赛资料目录另行整合。

## 0. 本轮范围、红线与口径

- 仓库根：`<仓库根>`（本机工程目录；可移植源码不写死本机绝对路径）。运行证据在 `outputs/experiments/`，源码与配置在 `src/`、`configs/`、`scripts/`、`tests/`。
- 全部实验为**本地离线**：真实 LLM 调用 0、真实平台提交 0、新增云端写入 0；SwanLab 一律 offline/none。
  既有 17 条 D0 实验记录已补传并核验，本轮直接引用、不重传。
- 数据口径：A 包（组委会发放）本地模拟标 `A_SIMULATED`；合成夹具标 `SYNTHETIC_ONLY`；
  模拟平台回执标 `MOCK_PLATFORM`；真实云端记录标 `PLATFORM`。四者区别见
  `docs/requirements-trace.md` 第一节。
- 本轮在 Windows 11 + Python 3.11.9 上完成本地可复现验证；Linux/镜像与真实平台项列为后续交付/复验。
- 未修改既有已验收运行、冻结清单与他人产物；派生记录只读源运行、只写 `outputs/experiments/d2-evidence/`。

**文档修正记录（2026-11-12 下午）**：T1 气体 r2 此前在部分文档被误写为「同批晋升与回滚各一次」，实为 **1 次晋升（`promotions[0].allowed=true`）、1 次回退检查未触发（`rollbacks[0].triggered=false`，code=ROLLBACK_NOT_TRIGGERED）**；旧域保持 Δ=+0.165958 不变。依据 `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json`。

### 本轮口径冻结（2026-11-12 下午）

- **发动机 dev 事件清单**：以 `configs/data_splits/rul.json` 的 12 个 dev 事件为权威设计；
  T3 的 8 个整机事件（`dev_D1..D8`）是既有对照构造，只在对照报告中标注引用，不改变权威清单。
- **轴承目标**：冻结为官方包 **34 维→分钟级 RUL 回归**（RMSE/MAE、逐设备、高估率）；
  旧「三分类退化」设计只作为历史偏差说明保留，不再作为交付目标。
- **气体类 4 指标名冻结**：`support_share_c4`（真值支持占比 = support_c4/n_samples）、
  `precision_c4`（精确率 = TP_c4/predicted_support_c4）、
  `false_alarm_rate_c4`（误报率 = (predicted_support_c4−TP_c4)/(n−support_c4)）。
  **占比 ≠ 精确率**：r2 E2 dev-03→dev-04 为 23.35%→1.26%（支持占比）、95.45%→5.59%（精确率）、
  1.32%→17.83%（误报率）；dev-04 的 405 条 class4 误报中 399 条真值为甲苯。
  复述时不得把占比或误报率写成精度。

## 1. 统一入口与恢复命令（T2）

环境（路径用变量注入，不写死本机绝对路径）：

```powershell
$env:BASELINE_ROOT = '<官方 baseline 目录>'
$env:ZHIXUN_DATA_ROOT = '<A 包数据根>'
$env:PYTHONUTF8 = '1'
cd <仓库根>
```

四条可复制命令与通过条件：

```powershell
# 1) 最小可验收主线：A任务 × 本地流 × 受控合成短流（训练→门控PASS→生效→回滚）
./.venv/Scripts/python.exe scripts/run_unified_harness.py run `
  --config configs/unified/short_flow.json --mode local_stream `
  --out-root outputs/experiments/d2-unified --experiment-id unified-synth-short-baseline

# 2) 恢复同一运行（读持久状态；不重复推进游标/训练/扣预算）
./.venv/Scripts/python.exe scripts/run_unified_harness.py run `
  --config configs/unified/short_flow.json --mode local_stream `
  --out-root outputs/experiments/d2-unified --experiment-id unified-synth-short-baseline --resume

# 3) 中断点「真杀进程→重启」恢复证据集（6 个硬杀点，比较语义摘要与预算）
./.venv/Scripts/python.exe scripts/run_unified_harness.py recovery-suite `
  --config configs/unified/short_flow.json --mode local_stream `
  --out-root outputs/experiments/d2-unified `
  --baseline-run-id unified-synth-short-baseline `
  --points SEAL,TRAIN,RECEIPT,EFFECT,ROLLBACK,ADVANCE

# 4) 三任务真实只读适配验证（官方包身份+SHA+官方 Model.load 交叉校验）
./.venv/Scripts/python.exe scripts/run_unified_harness.py verify-adapters `
  --out-root outputs/experiments/d2-unified --experiment-id adapter-verification-20261112
```

| 命令 | 通过条件 | 证据 |
|---|---|---|
| `run` | 运行 COMPLETED；每 run checks ≥18 项全 PASS；主线含「训练→门控 PASS→生效→回滚」 | `outputs/experiments/d2-unified/unified-synth-short-baseline/result.json`、同目录 `checks.json` |
| `run --resume` | 同一 experiment-id 继续；不重复推进游标/训练/扣预算；语义摘要与基线相等 | `outputs/experiments/d2-unified/summary.json`（recovery 块 PASS） |
| `recovery-suite` | 6 个中断点（SEAL/TRAIN/RECEIPT/EFFECT/ROLLBACK/ADVANCE）全部：子进程 exit 70 被杀 → `--resume` 完成、`semantic_digest_equal=true`、`budget_not_double_counted=true` | `outputs/experiments/d2-unified/unified-synth-short-baseline/recovery/summary.json` |
| `verify-adapters` | A/B/C 全 `VERIFIED_A_SIMULATED`；官方 `Model.load` 交叉校验误差 0；锁定项（batch9/10、bearing 3_5、engine test/RUL）打开计数 0 | `outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json` |

统一状态机汇总：`outputs/experiments/d2-unified/summary.json`（status=PASS、n_runs=30、16 项聚合 checks 全 PASS）、
`outputs/experiments/d2-unified/checks.json`。测试：`tests.unit.test_unified_harness`；说明：`docs/unified-harness.md`。

其它既有入口（已验收，可复现）：

| 入口 | 命令 | 证据 |
|---|---|---|
| 气体批次接入（真实事件，先封存后开标签） | `./.venv/Scripts/python.exe -B ./scripts/run_gas_batch3_acceptance.py --worker-python ./.venv-d01/Scripts/python.exe`（需 `ZHIXUN_DATA_ROOT`） | `outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/result.json` |
| 气体 MLP r1/r2 六事件对照 | `./.venv/Scripts/python.exe ./scripts/run_gas_mlp_e0e2.py`（预注册见 `configs/data_splits/gas_e0e2_mlp.json`） | r1 `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-20261111T200003Z-95c2f762/result.json`；r2 `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json` |
| 气体 Harness 合成闭环 | `./.venv/Scripts/python.exe ./scripts/run_gas_synthetic_loop.py --operator lead` | `outputs/experiments/system/gas/system-gas-20261111T175826Z-1384e308/result.json` |
| D0 冻结推理/复训/受控续训 | `scripts/run_d0_1.py`、`scripts/run_d0_2.py`、`scripts/run_d0_3.py`、`scripts/run_d0_3_supplement.py` | `outputs/experiments/d0-4/freeze-manifest-20261111T172403Z.json`；说明见 `docs/d0-1-baseline-reproduction.md`、`docs/d0-2-retraining.md`、`docs/d0-3-controlled-continuation.md` |
| 三任务训练对照 | `scripts/run_bearing_continuation.py`、`scripts/run_engine_continuation.py` | `outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/result.json`、`outputs/experiments/d2-training/d2-training-engine-20261111T201554Z-217af39e/result.json`；说明 `docs/three-task-training.md` |
| 气体策略对照（DEV_CONTROL） | `scripts/run_gas_strategy_comparison.py` | `outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/comparison.json`；说明 `docs/gas-strategy-comparison.md` |
| 数据源接口验收（四类反馈/审计/恢复） | `scripts/run_data_source_acceptance.py all`；合成/真实统一入口 `scripts/run_unified_harness_ds.py --source mock` / `--source real`（恢复追加 `--interrupt-at SEAL --interrupt-mode kill` 后 `--resume`） | `outputs/experiments/d2-datasource/d2-datasource-acceptance-20261112/result.json`；`docs/data-source.md` |
| 气体批5→6 诊断归因 | `scripts/run_gas_batch56_diagnosis.py` | `outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/result.json`；`docs/gas-diagnostics.md` |
| 发动机 30 周期窗口 / 轴承跨快照趋势 | `scripts/run_engine_window_diagnosis.py`、`scripts/run_bearing_trend_diagnosis.py` | `outputs/experiments/d2-windows/engine-window-20261112T063828Z-f7c0d602/result.json`、`outputs/experiments/d2-windows/bearing-trend-20261112T061036Z-b4ad2c53/result.json`；`docs/historical-windows.md` |
| 异构建模对照（XGBoost/树回归/单vs30） | `scripts/run_gas_xgboost_comparison.py`、`scripts/run_bearing_tree_comparison.py`、`scripts/run_engine_tree_comparison.py` | `outputs/experiments/d2-hetero/gas-xgb-20261112T073053Z-0bea8f06/result.json`、`outputs/experiments/d2-hetero/bearing-tree-20261112T072544Z-80a7a8b5/result.json`、`outputs/experiments/d2-hetero/engine-tree-20261112T073327Z-49d340d8/result.json`；`docs/hetero-comparisons.md` |
| 气体闭环监测与回滚（DEV_REPLAY） | `scripts/run_gas_closedloop_monitor.py --worker-python ./.venv-d01/Scripts/python.exe` | `outputs/experiments/d3-closedloop/gas-closedloop-20261112T073411Z-412f22d6/result.json`；`outputs/experiments/d3-closedloop/synth-rollback-20261112T070747Z-60be12ba/result.json`；`docs/gas-closedloop-monitor.md` |
| 气体回放样本选择（DEV_CONTROL） | `scripts/run_gas_replay_selection.py --worker-python ./.venv-d01/Scripts/python.exe` | `outputs/experiments/d2-gas-replay/gas-replay-20261112T062958Z-9e3a0833/comparison.json`；`docs/gas-replay-selection.md` |
| Qwen 证据解释（Mock，零网络） | `scripts/run_drift_explainer_demo.py` | `outputs/experiments/d2-explain/d2-explain-20261112T070504Z-ea9df0e5/result.json`；`docs/drift-explainer.md` |
| 受限决策层与平台契约 | `scripts/validate_llm_adapter.py`、`scripts/run_unified_harness.py` | `outputs/experiments/d2-llm/README.md`；说明 `docs/llm-adapter.md`、`docs/platform-contract.md`、`docs/qwen-checklist-20261113.md` |

## 2. 三任务适配入口

三任务统一走官方 `contest.cpu-mlp.v1` 制品与官方特征顺序；适配验证证据：
`outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json`（A/B/C 全 VERIFIED_A_SIMULATED）。

| 任务 | 单位/指标口径 | 官方包（ZIP SHA-256） | 官方 checkpoint SHA-256 | 适配验证结果 | 现有入口 / 状态 |
|---|---|---|---|---|---|
| A 气体分类 | 事件单位=batch（1586/161/197/2300/3613/294 行）；128 维→六类；`metric_policy_id=gas-fixed6-r2` | `cpu-a-guide-20261110-v1.zip` / `7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851` | `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757` | `outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json` A=VERIFIED_A_SIMULATED | `scripts/run_gas_mlp_e0e2.py`、`scripts/run_gas_batch3_acceptance.py`；已本地验证 |
| B 轴承 B-RUL | 目标单位=分钟；34 维（horizontal/vertical 各 17）；RMSE/MAE、逐设备/最差设备、高估率 | `cpu-b-rul-20261110-v1.zip` / `68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68` | `c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4` | 同上 B=VERIFIED_A_SIMULATED | `scripts/run_bearing_continuation.py`、`src/zhixun_engine/tasks/bearing/training.py`；已本地验证（label_provenance=draft，KEEP_ORIGINAL） |
| C 发动机 C-RUL | 目标单位=循环（cycles）；24 维=sensors[0..20]+settings[0..2]；RMSE/MAE、高估率、正误差 P95 | `cpu-c-guide-20261110-v1.zip` / `6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f` | 官方原版 `98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e`；D0-4 本地冻结候选 `dc044cba459b784b89b291a040a86ea837705c69af4d15312213d4228cf81487` | 同上 C=VERIFIED_A_SIMULATED | `scripts/run_engine_continuation.py`、`src/zhixun_engine/tasks/engine_rul/training.py`；已本地验证（KEEP_ORIGINAL） |

- 三任务适配器：`src/zhixun_engine/core/task_contract.py`、`src/zhixun_engine/tasks/bearing/adapter.py`、
  `src/zhixun_engine/tasks/engine_rul/adapter.py`；切换模式：`configs/run_modes/local_stream.json`、
  `configs/run_modes/mock_platform.json`、`configs/run_modes/formal_adapter.json`。
- 平台指定 checkpoint 的**挂载/注入方式**未核实（`configs/data_protocol.json` 的 I01/I02/I03 均为 `pending_official`），
  本地只证明「从随包官方 checkpoint 接续」；正式入口以平台为准。
- 数据根通过 `--data-root` / `ZHIXUN_DATA_ROOT` 传入；可移植源码未写死本机路径。

## 2.1 本轮实际完成的真实事件与独立设备数（不把合成流/重放计为独立事件）

| 任务 | 真实事件 | 独立设备/整机 | 说明 |
|---|---|---|---|
| 气体 | **6 个真实事件（batch3–8）**；另有 1 条 6 事件闭环重放（`d3-closedloop`，同一批数据 DEV_REPLAY，**不重复计独立事件**） | 同一气体传感器阵列（1 套设备） | batch9/10 未读；闭环重放与 r1/r2 同数据，仅用于流程/监测证据 |
| 轴承 | 官方包 12 根设备（1_1/1_2/1_3、2_1/2_2/2_3、3_1/3_2/3_3 训练；1_4/2_4/3_4 验证）；另有原始只读审计 1_5、门控 2_5 | **实际读取 14 根**（12 官方包 + 1_5 + 2_5），**3_5 未读** | 单位=分钟级 RUL；跨设备不拼接、按整根分组 |
| 发动机 | rul.json 12 个 dev 事件（509 台整机）+ init_valid 20 台 | **529 台**（不重复计数）；合成/窗口重放不计入 | test/RUL 真值与 locked test 未读；30 周期窗口为历史摘要，不新增设备 |
| 合成流 | 0（不计入真实事件） | 0 | SYNTHETIC_ONLY 用于恢复/门控/回滚语义验证 |

## 3. 按赛题要求的证据索引

要求编号与完整列见 `docs/requirements-trace.md` 主表；此处给最终状态总览。

| 要求 | 本地已验证证据 | 仍需平台/官方复验 | 证据路径 |
|---|---|---|---|
| R1 闭环（漂移监测—诊断归因—实验优化—评估上线—回滚） | r1 六事件 0 晋升；r2 六事件 1 次晋升、1 次回退检查（未触发，`rollbacks[0].triggered=false`）；统一入口 30 run 含门控 PASS/生效/回滚 | 真实隐藏流；平台轮次节奏 | `outputs/experiments/d2-unified/summary.json`；`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json` |
| R2 云端实验记录完整可查 | 17 条 SwanLab 记录逐条 API 核验；57 条新运行只读派生为离线待同步清单 | 《实验记录规范》全文；新记录同步授权 | `outputs/experiments/d0-cloud-sync/mapping.json`；`outputs/experiments/d2-evidence/export/synced-reference.json`；`outputs/experiments/d2-evidence/export/pending-sync.json` |
| R3 无人工干预自主运行 | 统一入口 30 run；6 个中断点真杀进程 + `--resume`；重复事件/标签延迟/超时/末轮 | 隐藏测试流；平台调度与凭据环境 | `outputs/experiments/d2-unified/summary.json`；`outputs/experiments/d2-unified/unified-synth-short-baseline/recovery/summary.json` |
| R4 提交资料（镜像/记录链接/运行说明） | 统一入口、运行说明、依赖锁、离线导出与交付自检 | Harness 系统镜像与 Linux 离线构建；云端记录公开链接 | `docs/delivery-index.md`；`requirements.lock.txt`；`outputs/experiments/d2-evidence/export/delivery-manifest.json` |
| R5 成本与静态基线 | r2 全流程资源；真实+合成 Windows 实测；D0-1 静态基线逐位复现 | 官方评分脚本/静态基线实现；平台计量 | `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`；`outputs/experiments/d2-evidence/evidence-20261111T195430Z-4750dd14/measurements.json`；`outputs/experiments/d0-1/gas/d0-1-gas-20261111T120039Z-d58791f1/evidence/metrics.json` |
| R6 设备/环境（Python 3.10+、CPU、离线） | 双环境依赖锁与校验 PASS（Windows） | Linux 评测镜像重建与限额实测 | `requirements.lock.txt`；`scripts/verify_dependencies.py` |
| R7 SwanLab/PyTRiO/平台 SDK | SwanLab 真实使用；本地 MockProvider/平台契约 3 条权威 run | PyTRiO 凭据/额度/模型 ID；平台 SDK 契约；2026-11-13 联调 | `outputs/experiments/d0-cloud-sync/mapping.json`；`outputs/experiments/d2-llm/README.md`；`docs/platform-contract.md` |
| R8 安全合规 | 权限/封存/标签隔离/负向用例/零未授权外网/零云端写入 | 平台侧安全策略、账号与凭据托管 | `outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/ledgers/events.jsonl`；`outputs/experiments/system/gas/system-gas-20261111T175826Z-1384e308/result.json` |
| R9 设备/镜像（培训纪要转述） | Windows 对照实测与联调通过条件 | 4 核 8 GB Linux、无 GPU、镜像 ≤2 GB 实测 | `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`；`docs/qwen-checklist-20261113.md` |
| R10 B 包批次下发与标签 | 本地模拟流先封存后开标签；重复事件/标签延迟合成场景 | B 包真实下发契约与标签时点/粒度 | `outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/result.json`；`outputs/experiments/d2-unified/summary.json` |
| R11–R14 交接书 4 行 | 闭环+记录+离线导出；A/B/C 适配+10 轮合成状态机+3 条决策链；MockProvider 全路径；资源实测 | 平台检查点注入/10 轮计次/试运行；PyTRiO 真实联调；官方评分；镜像与 Linux 限额 | `outputs/experiments/d2-unified/summary.json`；`outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json`；`outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/result.json`；`outputs/experiments/d2-llm/README.md`；`outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json` |

## 4. Windows 资源实测结论

主证据：`outputs/experiments/d2-evidence/evidence-20261111T195430Z-4750dd14/measurements.json`（真实+合成）、
`outputs/experiments/d2-evidence/evidence-t1-round2-20261112/t1-formal/resources.json`（T1 r1 只读复核）、
`outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`（T1 r2 只读复核）。
全程离线、A 包原始数据根读取 0 次、零云端写入。

### 4.1 真实运行（A_SIMULATED 只读自检）与合成运行

| 项目 | 真实运行（A_SIMULATED） | 合成运行（SYNTHETIC_ONLY） |
|---|---|---|
| 冷启动（新解释器 import NumPy 后退出） | 0.435 s（热启动中位数 0.482 s） | 0.364 s（热启动中位数 0.288 s） |
| 轮数 | 5 轮（3 训练 + 2 推理） | 9 轮（3 训练 + 6 漂移流推理） |
| 逐轮墙钟 | 单轮约 1.04–1.46 s（同机并发负载下） | 单轮约 0.47–0.78 s |
| 峰值内存 | 52.47 MB（进程树采样取大） | 44.71 MB |
| 训练用量 | 3 epoch / 12 步 / train 1,335 行 | 3 epoch / 9 步 / train 900 行 |
| 标注 / Token | 公开标签 5,067 条；Token 0 | 合成标签 1,800 条；Token 0 |
| 退出状态 | 全部 worker exit 0、report OK | 全部 exit 0；重复预测逐字节一致 |
| 关键复核 | 冻结 checkpoint 在公开 validation 上复现 D0-1：Accuracy `0.8786173633440515`、固定六类 Macro-F1 `0.7140297220788709`（1e-9）；3 轮接续后 `0.8842443729903537` / `0.7176878592653493` | 仅链路自检，不作性能结论 |

### 4.2 T1 气体 r2 全流程（最终真实运行）只读资源复核

对象：`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883`（COMPLETED、23/23 checks PASS）。
**只读复核，不重跑**（重跑会新建运行并重新打开 batch3–8）。

| 项目 | 数值 |
|---|---|
| 原运行自带计时 | 总墙钟 24.086 s；总 CPU 3.344 s；ledger 运行跨度 22 s |
| 逐事件耗时（ledger 时间戳） | dev-01 3 s、dev-02 3 s、dev-03 2 s、dev-04 4 s、dev-05 8 s、dev-06 1 s |
| 容器/进程峰值内存 | 原运行**未测**（`result.resource.not_measured=container_peak_memory`） |
| 产物规模 | 运行目录 145 文件 ≈ 50,340,459 B（work 43.58 MB；seals 15 个 4.51 MB；arms 6 个 793,096 B；candidates 6 个 631,347 B；ledgers 331,148 B） |
| 训练用量 | 3 个候选、步数增量合计 255（80→160、160→240、160→255）、拟合样本 6,394 |
| 标注用量 | dev 标签行 8,151、旧域审计 340、init_fit 1,349；新增人工标注 0 |
| Token / 云端 / GPU | 0 / `swanlab_mode=none`+`cloud_writes=0` / 0 |
| 门槛与结果 | 门控 PASS×1、REJECT×2、晋升 1、回退检查 1（未触发，`rollbacks[0].triggered=false`）；E0 六批等权 Macro-F1 0.420265 → E2 0.570607（Δ=+0.150343）；旧域保持 Δ=+0.165958 不变；locked_final 打开 0 |
| 可重跑只读自检（本次实测） | 15/15 seal 文件内部一致且与 ledger 绑定、20,273 行概率、概率和最大误差 5.55×10⁻¹⁶；自检耗时 1.147 s、tracemalloc 峰值 3.142 MB → PASS（`rerun_performed=false`） |

### 4.3 T1 气体 r1（对照轮）与既有 batch3 验收运行

- r1：`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-20261111T200003Z-95c2f762`（19/19 checks、0 晋升）——
  总墙钟 22.840 s、CPU 3.422 s、逐事件 2–6 s、运行目录 126 文件 ≈ 40.52 MB、3 候选 +245 步/6,051 样本；
  只读自检 15/15 seal 与 ledger 绑定、18,960 行概率、1.142 s → PASS
  （`outputs/experiments/d2-evidence/evidence-t1-round2-20261112/t1-formal/resources.json`）。
- 既有 batch3 接入验收：`outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/predict_report.json` ——
  worker 自报峰值内存 49.059 MB、模型加载 0.002821 s、推理 0.005967 s、隔离 worker 全程 0.687 s、请求 1,586 行；
  batch3 打开 2 次、batch4–10 打开 0 次（batch9/10 为 0），只读复核 verified=true。

### 4.5 本轮（第二轮）新增运行资源（只读，Windows）

| 运行 | 墙钟 | CPU 秒 | 峰值内存 | 关键用量 | checks |
|---|---:|---:|---:|---|---|
| T7 数据源验收 `d2-datasource-acceptance-20261112` | 4.617 s | —（mock+real 两批只读） | — | 启动期打开 0；恢复 3 中断点 | 16/16 PASS |
| T8 气体诊断 `gas-diagnosis-...08e2e49c` | 18.0 s | 16.844 s | 136.61 MB | 31 个证据 ID；qwen/cloud=0 | 31/31 PASS |
| T8 发动机 30 周期窗口 `engine-window-...f7c0d602` | 64.2 s | — | runner 660.84 MB / predict worker 332.33 MB | 529 整机/119,204 周期/119,204 窗口；恢复等价 | 25/25 PASS |
| T8 轴承趋势 `bearing-trend-...b4ad2c53` | 1.0 s | — | 76.73 MB | 12 根/8,711 快照 | 14/14 PASS |
| T12 回放选择 `gas-replay-...9e3a0833` | 20.59 s | 13.625 s（主进程） | — | 两臂×2 时点；预注册 sha 冻结 | 17/17 PASS |

| T11 气体 XGBoost `gas-xgb-...0bea8f06` | 28.30 s | fit 18.66 s | 260.34 MB | eval 6,859 行；D1–D3 gate | 13/13 PASS |
| T11 轴承树 `bearing-tree-...80a7a8b5` | 32.25 s | fit 1.00 s | 274.28 MB | fit 7,032 / eval 1,679+391 | 15/15 PASS |
| T11 发动机树+单vs30 `engine-tree-...49d340d8` | 125.69 s | fit 0.85+2.50 s | 852.84 MB | fit 11,942 / eval 119,204 | 17/17 PASS |
| T13 闭环 `gas-closedloop-...412f22d6` | 22.44 s | — | — | 6 事件 DEV_REPLAY；D4 告警；无 ROLLBACK | 26/26 PASS |
| T13 合成回滚 `synth-rollback-...60be12ba` | — | — | — | 回滚触发并从下一批生效 | 14/14 PASS |

> 来源：各 run 的 `result.json`/`resources.json` 自带字段（未重跑）；引擎/轴承窗口与趋势的
> 峰值内存为各自分析进程/固定 worker 的自报或 psutil 采样值。本轮所有运行 qwen_calls=cloud_writes=0。

### 4.4 口径与限制（必须随报告引用）

1. 这些不是新的正式实验、不是平台 10 轮优化，也不是隐藏测试流成绩；真实 profile 是可重跑的**只读自检**。
2. 逐轮耗时是隔离 worker 进程/ledger 事件的时间，同机并发任务未做 CPU 绑核，绝对数字只作量级参考。
3. 2026-11-12 日为 Windows 开发机数据；Linux 评测镜像的 4 核/8 GB 限额、镜像体积与冷启动**必须复测**。
4. GPU 时长 0（全程 CPU）；平台训练额度/PyTRiO Token 未消耗（本轮禁止云端调用）。
5. A 包原始数据（`ZHIXUN_DATA_ROOT`）在 T5 实测中打开 0 次；只读复核不打开任何 A 包原始数据。

复现命令（仓库根）：

```powershell
$env:PYTHONUTF8='1'
cd <仓库根>
./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py --profile both --out-root outputs/experiments/d2-evidence
./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py --profile t1 --out-root outputs/experiments/d2-evidence
```

## 5. 依赖锁与复现命令

锁定文件：`requirements.lock.txt`（`schema: zxe-requirements-lock/1.0`，生成 2026-11-12T05:42:02Z（第二轮更新：主环境加入 xgboost 3.2.0），
宿主 Windows-10-10.0.26300-SP0 / AMD64）。分两段，不可混装：

| 段 | 环境 | Python | 内容 | 说明 |
|---|---|---|---|---|
| `[ENV main]` | `.venv` | 3.11.9 | 44 个包（新增 xgboost 3.2.0；另含 numpy 2.1.3、scikit-learn 1.5.2、scipy 1.17.1、psutil 7.2.2、swanlab 0.10.5 等） | 分析、Harness、测试、SwanLab SDK（offline/none） |
| `[ENV worker-d01]` | `.venv-d01` | 3.11.9 | 3 个（numpy==1.26.4、pip、setuptools；`strict_extra: true`） | 官方 checkpoint 推理/续训 worker，必须 NumPy 1.26.4 |

校验（只读，最终 PASS）：

```powershell
$env:PYTHONUTF8='1'
cd <仓库根>
./.venv/Scripts/python.exe ./scripts/verify_dependencies.py
```

结果：main 44/44、worker 3/3 包完全一致；两环境 Python 3.11.9；无缺失/版本不符/多余包。
重新生成锁（维护动作，不作为校验）：`./.venv/Scripts/python.exe ./scripts/verify_dependencies.py --write-lock`。

> Linux 评测镜像必须按本锁重建并复验；Python 版本不一致直接 FAIL，平台字符串不同只告警（锁记录生成宿主）。

## 6. 获准导出清单（SwanLab）

**既有 17 条已补传并核验记录（直接引用，不重传）**：

- 项目：`zhixun-momingqimiao-2026/zhixun-engine`（补传前 0 条，补传后 17 条唯一实验，状态均 FINISHED）。
- 构成：D0-1 6 条（含 3 条复跑）、D0-2 3 条、D0-3 合计 8 条（首轮 6 + 补充抽样 2）。
- 机器证据：`outputs/experiments/d0-cloud-sync/mapping.json`（逐条 `VERIFIED_VIA_API`，含云端内部 ID/URL/核验时间/指标数）、
  `outputs/experiments/d0-cloud-sync/allowlisted-exports.json`、`outputs/experiments/d0-cloud-sync/cloud-readback.json`、
  原生日志 `outputs/experiments/d0-cloud-sync/sdk/`；
  逐条链路整理见 `outputs/experiments/d2-evidence/export/synced-reference.json`
  （本地运行→原始 SDK 日志 SHA-256→补传日志→mapping→云端 URL，`action=reference_only_do_not_resubmit`）。

**新增记录 = 仅离线待同步清单（本轮零云端写入）**：

- 来源：全部新运行族（d2-unified、d1-mlp-e0e2、d2-training、d2-llm、d2-gas-strategy、d1-dn、d0-3）
  通过新增的**只读派生器**从 `result.json` / `per_batch.json` / `checks.json` / `evidence/*.json` /
  `comparison.json` / `summary.json` 派生为标准 12 项记录（无标准 `experiment.json` 的运行也可导出）。
- 派生记录带 `derived_from`（源文件相对路径 + SHA-256）、`derived_sha256` 与「不改变工程原件」声明；
  生成后重新哈希全部源文件复核（`derived_source_files_unchanged=true`）。
- 最终快照：**57 条派生记录，0 条记录不完整，1 条按请求排除**（`system` 合成运行 mode=none）。
  覆盖：d2-unified 31、d1-mlp-e0e2 5、d2-training 12、d2-llm 5、d2-gas-strategy 1、d1-dn 2、d0-3 1；
  预期运行族清单已无 missing。
- 机器证据：`outputs/experiments/d2-evidence/export/derived-records.json`（逐条派生记录）、
  `outputs/experiments/d2-evidence/export/pending-sync.json`（待同步清单 + 链路）、
  `outputs/experiments/d2-evidence/export/pending-mapping.json`（稳定指纹映射）、
  `outputs/experiments/d2-evidence/export/sanitization-report.json`（脱敏统计）、
  `outputs/experiments/d2-evidence/export/checks.json`（结构/脱敏/源文件不变/零写入断言）。

**授权红线**：本轮没有、也不允许新增云端 run / 平台试运行 / 正式提交 / 消耗额度；任何同步都要等 Lead 授权的轮次。

## 7. 最终「已本地验证 / 需真实平台复验」清单

**已本地验证（可直接作为工程验收证据）**

1. D0-1 冻结推理、D0-2 原配置复训、D0-3 受控续训与补充抽样、D0-4 选型冻结（历史验收）。
2. 气体 batch3 真实接入：先封存后开标签、batch4–10 零读取、冻结模型 SHA 一致、标签请求拒绝留痕。
3. 气体合成闭环三场景：PASS/REJECT/KEEP、晋升只影响后续批次、提前取标签/特征被拒、账本与封存可复现。
4. SwanLab 17 条记录真实补传并逐条 API 核验；离线导出与派生/待同步清单生成器可用。
5. T2 统一 Harness：30 run 主链路、6 中断点真杀进程恢复、重复事件/重复回执/标签延迟/候选超时/末轮/回滚、
   10 轮合成状态机、A/B/C×三模式切换；16 项聚合 checks 全 PASS。
6. T1 气体 r1（0 晋升）与 r2（1 次晋升、1 次回退检查未触发）六事件对照；r2 预注册冻结与 23/23 checks；
   batch9/10 两轮均未读取；旧域保持 Δ=+0.165958。
7. T3 三任务训练：轴承/发动机官方 checkpoint 接续对照、label provenance 声明、KEEP_ORIGINAL 结论
   （各 20 项布尔 checks 全 PASS）；A/B/C 适配全 VERIFIED_A_SIMULATED。
8. T6 气体策略 DEV_CONTROL：13/13 checks PASS，明确「不回流 T1 正式运行」。
9. T4 受限决策层：3 条 AUTHORITATIVE run（T1 真实证据 3 链、合成 4 链、故障注入），
   MockProvider 全路径 + 平台契约本地校验；真实 LLM 调用 0、网络 0。
10. T5：Windows 资源实测（真实/合成/T1 r1/T1 r2）、双环境依赖锁 PASS、交付路径自检 PASS。

**需真实平台/官方行为复验（不得用本地证据代替）**

1. 平台指定 checkpoint 的挂载/注入方式、每任务 10 轮真实状态机、试运行/正式计次与末轮规则。
2. PyTRiO Qwen3.8-27B / 经许可训练模型的精确 ID、凭据注入、连通性、Token 计量与降级路径
   （见 `docs/qwen-checklist-20261113.md`）。
3. 官方《实验记录规范》合规性、云端记录公开可见性、新记录同步授权。
4. 官方评分脚本/静态基线实现/35 分客观分公式与跨任务权重。
5. 隐藏 B 包评测流：批次下发字段、标签时点/粒度、评测环境与资源限制、正式成绩。
6. Linux 评测镜像构建、4 核 8 GB 限额、镜像 ≤2 GB 与冷启动实测。
7. 正式初始化来源与工业权重装包许可（I01/I02/I03）——未获许可前 `OFFICIAL_EVAL` 按 I00 首批前阻塞。

## 8. 最终交付自检（PASS/FAIL）

| 检查 | 命令 / 产物 | 结果 |
|---|---|---|
| 交付路径自检（文档引用 + 关键证据） | `outputs/experiments/d2-evidence/export/delivery-manifest.json` | **PASS**（**176/176** 条引用路径存在） |
| 离线导出结构/脱敏/源文件未变/零写入 | `outputs/experiments/d2-evidence/export/checks.json` | **PASS**（17 条既有记录直接引用；**90 条派生**；12 字段完整；源文件哈希复核未变；无敏感泄漏；`cloud_write_performed=false`） |
| T1 r1 只读复核 | `outputs/experiments/d2-evidence/evidence-t1-round2-20261112/t1-formal/resources.json` | **PASS**（`rerun_performed=false`；15/15 seal 与 ledger 绑定） |
| T1 r2 只读复核 | `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json` | **PASS**（23/23 checks；晋升语义一致；15/15 seal 绑定；20,273 行概率自检通过） |
| 本轮 T11/T13 只读资源复核 | `outputs/experiments/d2-evidence/round2/resources.json` | **PASS**（5 个运行：T11 三 canonical 13/15/17 + T13 闭环 26/26 + 合成回滚 14/14；零云端、零 Qwen、不重跑） |
| 依赖锁校验 | `./.venv/Scripts/python.exe ./scripts/verify_dependencies.py` | **PASS**（main 44/44；worker 3/3；Python 3.11.9；xgboost 3.2.0 已入锁） |
| 交付证据单测 | `./.venv/Scripts/python.exe -m unittest tests.unit.test_delivery_evidence -q` | **PASS** |
| 全量单测 | `./.venv/Scripts/python.exe -m unittest discover -s tests/unit -p "test_*.py" -q` | **PASS**（394 项 OK，6 skip；2026-11-12 晚含本轮新增 live stream 8 项） |
| 统一 Harness 单测 | `./.venv/Scripts/python.exe -m unittest tests.unit.test_unified_harness -q` | **PASS**（10 项合成夹具） |
| live 漂移流单测 | `./.venv/Scripts/python.exe -m unittest tests.unit.test_live_stream -q` | **PASS**（8 项：晋升/回滚/恢复/延迟缺失/重复/候选失败） |

重新生成导出与自检（本地只读，不写云端）：

```powershell
$env:PYTHONPATH='<仓库根>/src'
$env:PYTHONUTF8='1'
cd <仓库根>
./.venv/Scripts/python.exe -m zhixun_engine.adapters.experiment.export_offline
./.venv/Scripts/python.exe ./scripts/verify_dependencies.py
./.venv/Scripts/python.exe -m unittest tests.unit.test_delivery_evidence -q
```

## 9. 未完成 / 后续交付项

- Harness 系统镜像、Dockerfile、Linux/WSL 实跑与 4 核 8 GB 资源限额实测（后续交付项）。
- 真实平台接入：checkpoint 注入方式、10 轮/试运行/正式计次、PyTRiO 凭据与端到端联调（2026-11-13 清单）。
- 官方《实验记录规范》、评分脚本与静态基线实现；隐藏 B 包正式评测。
- 正式初始化来源与工业权重装包许可（I01/I02/I03）。
- 任何云端写入、正式试运行或提交（需 Lead 明确授权轮次）。

## 10. 本轮新增证据（第二轮，2026-11-12 下午）

> T9/T11/T13 尚未验收，状态记「进行中」；收到闭环 unlock 后由 T5 补齐最终行。

| 任务 | 运行/产物 | 关键结果 | 资源/成本 | 状态 |
|---|---|---|---|---|
| T7 数据源接口 | `outputs/experiments/d2-datasource/d2-datasource-acceptance-20261112/result.json`；`outputs/experiments/d2-datasource/unified-ds-mock-20261112/result.json`；`outputs/experiments/d2-datasource/unified-ds-real-20261112/result.json`；`outputs/experiments/d2-datasource/summary.json` | 验收 16/16 PASS；mock/real 各 11/11；启动/未来批 0 打开、封存前标签拒绝、篡改封存失败、3 中断点 exit=70+resume 等价；四类反馈（score_only 训练 blocked） | 验收 wall 4.617 s；零云端 | 已验收 |
| T8 诊断/窗口/趋势 | `outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/result.json`；`outputs/experiments/d2-windows/engine-window-20261112T063828Z-f7c0d602/result.json`；`outputs/experiments/d2-windows/bearing-trend-20261112T061036Z-b4ad2c53/result.json` | 诊断 31/31（31 证据 ID、复算一致）；窗口 25/25（12 事件权威、119,204 窗口、短前缀 15,341、恢复等价）；趋势 14/14（12 根/8,711 快照） | 诊断 wall 18.0 s/峰值 136.61 MB；窗口 wall 64.2 s/660.84 MB；趋势 1.0 s/76.73 MB | 已验收 |
| T9 证据解释 | `outputs/experiments/d2-explain/d2-explain-20261112T070504Z-ea9df0e5/result.json` | 35/35 PASS；四场景+负向/边界、T8 证据 ID 绑定、MockProvider 零网络、确定性复跑一致 | 零真实 LLM/零网络；MockProvider 调用有记录 | 已验收（35/35） |
| T11 异构对照 | `outputs/experiments/d2-hetero/gas-xgb-20261112T073053Z-0bea8f06/result.json`；`outputs/experiments/d2-hetero/bearing-tree-20261112T072544Z-80a7a8b5/result.json`；`outputs/experiments/d2-hetero/engine-tree-20261112T073327Z-49d340d8/result.json` | 气体 XGB 0.6463 < full-layer 0.6841 → 不采纳；轴承 RMSE −8.10% 但 1_4 +26.15%/审计高估 +11.54pp → NOT_COMPETITIVE；发动机单周期→30 周期摘要 88.26→64.62 cycles（−26.79%）但比官方 MLP 单周期差 +18.8% → KEEP | fit 18.66 s/260.34 MB；轴承 32.25 s/274.28 MB；发动机 125.69 s/852.84 MB | 已验收（13/15/17 checks PASS） |
| T12 回放选择 | `outputs/experiments/d2-gas-replay/gas-replay-20261112T062958Z-9e3a0833/comparison.json` | 17/17 PASS；单变量；两臂同父/同步数/同总量；**REJECT**：两臂评估批 FPR 为 0 或很低导致 Δ≤−5pp 不可达且处理臂未改善 | wall 20.59 s/CPU 13.625 s | 已验收（REJECT） |
| T13 闭环监测回滚 | `outputs/experiments/d3-closedloop/gas-closedloop-20261112T073411Z-412f22d6/result.json`；`outputs/experiments/d3-closedloop/synth-rollback-20261112T070747Z-60be12ba/result.json` | 26/26 checks PASS；逐批 E0→E2（0.5939→0.5939、0.4893→0.4893、0.5225→0.8028、0.3228→0.6071、0.3267→0.6118、0.2664→0.3187）；D4 双告警但回滚条件不满足→记录继续；无 ROLLBACK 执行；batch9/10 打开 0；合成回滚 14/14 | wall 22.44 s；零云端/零真实 Qwen | 已验收 |

本轮资源实测与自检产物根目录：`outputs/experiments/d2-evidence/round2/`（不含上一轮目录）。


## 11. 第三轮（2026-11-12 晚）：统一 live 漂移数据流最终验收

> 证据类别：`A_SIMULATED`（气体为 `DEV_REPLAY_OBSERVED_BATCHES`）；合成部分 `SYNTHETIC_ONLY`。
> 不是平台成绩；真实 Qwen 只做纯合成证据联调（`PLATFORM_LLM`）。

### 11.1 修复与新增入口

| 项 | 内容 |
|---|---|
| 修复 | 统一入口真实数据模式原先 `load_adapted_stream()` 预读全部事件特征/标签 → 改为 `LIVE_SOURCE_REQUIRED`，真实数据流走两阶段执行器 |
| 统一入口 | `scripts/run_unified_harness.py stream --task A/B/C [--resume] [--decision-policy rule/mock]` |
| 执行器 | `src/zhixun_engine/harness/live_stream.py`（契约）、`live_runner.py`（状态机/账本/恢复）、`live_stages.py`（阶段）、`synthetic_live.py`（合成故障夹具） |
| 两阶段源 | 气体复用 T7 `harness/data_source.py`；轴承/发动机新增 `tasks/regression_stream_source.py`（startup 0 打开、begin_event 只特征、read_feedback 封存核验后解析标签、三阶段审计） |
| 任务驱动 | `tasks/gas/stream_driver.py`、`tasks/regression_stream_driver.py` |
| 预注册配置 | `configs/drift`（gas_stream_r1.json、bearing_stream_r1.json、engine_stream_r1.json、synthetic_fault_r1.json） |
| 合成故障套件 | `scripts/run_stream_fault_suite.py suite`（硬杀恢复/延迟缺失/重复回执/候选失败/回滚） |
| Qwen 原生 SDK | `adapters/llm/pytrio_native.py` + `native_provider.py` + `scripts/validate_qwen_native.py` + `docs/qwen-native-sdk.md` |
| batch6 专项 | `scripts/run_gas_batch6_acetald.py` + `configs/data_splits/gas_batch6_acetald_r1.json` |

### 11.2 三任务最终验收运行（一次启动，E0 静态 + E2 自适应）

| 任务 | run-id | 事件数 | 结论 | 晋升/回滚 | checks |
|---|---|---|---:|---|---|
| A 气体 | `gas-stream-r1-20261112T143000Z` | 6（batch3–8） | **IMPROVE**（E0 均值 0.420265→E2 0.568800，Δ+0.148536） | 晋升 1（dev-02 门控 PASS → dev-03 生效）；dev-04 ALERT 但回滚条件不满足 | 12/12 PASS |
| B 轴承 | `bearing-stream-r1-20261112T143000Z` | 3 dev + 2 门控设备 | **MAINTAIN**（E2=E0，无退化） | 无晋升（单设备支持不足 → DEFER；候选 −4.40% 也不采纳） | 12/12 PASS |
| C 发动机 | `engine-stream-r1-20261112T143000Z` | 12 dev + 1 门控块 | **MAINTAIN**（E2=E0） | 无晋升（前向门控 REJECT +0.98% 未达门槛；独立门控 REJECT +5.73%） | 12/12 PASS |

逐事件表与完整口径见 `docs/live-stream.md`；证据根：`outputs/experiments/d4-stream`
（gas/bearing/engine-stream-r1-20261112T143000Z，均含 `result.json`、`checks.json`、`per_event.json`、
`per_event_table.md`、`state/`、`seals/`、`candidates/`、`gates/`、`monitoring/`、`ledgers/`、
`audit/file_access_audit.json`）。

### 11.3 合成故障验证（SYNTHETIC_ONLY）

`outputs/experiments/d4-stream/synthetic-fault-20261112T123926Z/suite.json`：**14/14 PASS**。
- 6 个硬杀点（SEAL/TRAIN/GATE/EFFECT/MONITOR/ROLLBACK）子进程 `exit 70` → `--resume` 完成后
  语义摘要、预算、游标与基线一致；
- 重复回执幂等、延迟反馈后续事件补评分（`LATE_OK`）、缺失反馈 `UNJUDGEABLE` 不伪造、
  候选训练失败记录后继续、晋升只从下一事件生效、晋升后告警 → 回滚从下一事件生效且恢复
  上一稳定版本 sha。

### 11.4 Qwen / PyTRiO 原生 SDK（真实链路 + 纯合成证据）

- 当前账号可用模型：`Qwen/Qwen3.5-4B`、`Qwen/Qwen3.8-27B`（目标可用；max_seq_len 65536）。
- 原生采样链验证：`ServiceClient` → `create_sampling_client` → `apply_chat_template(enable_thinking=False)`
  → `SamplingInput/SamplingParams` → `sample()`；真实 probe PASS（`finish_reason=stop`，完整 JSON，
  78 tokens），合成诊断决策 PASS（五级校验全过，提案 KEEP，573 tokens）。
- 真实采样逻辑请求 3/3（1 次 SDK future 处理失败 + 1 probe + 1 诊断），已停止真实调用；
  凭据未离开本机、未写入任何文件。
- Mock 决策链（零网络）**4/4 PASS**：合法提案 3 次被采纳并走到候选门控（PASS/REJECT/REJECT）、
  训练许可留痕；非法动作 6 次全部规则回退（`ILLEGAL_ACTION_REJECTED`）。
- 证据：`outputs/experiments/d4-qwen/`；说明：`docs/qwen-native-sdk.md`。

### 11.5 气体 batch6 甲苯→乙醛专项（A_SIMULATED / DEV_REPLAY）

run-id `gas-batch6-acetald-20261112T205000Z`（`outputs/experiments/d4-gas-batch6/`），11/11 checks PASS。
同起点（r2 冠军候选1）、同拟合范围（init_fit+batch3–5，3293 行）、同步数（290 步）比较：

| 模型 | Macro-F1 | 乙醛召回 | 乙醛精确率 | 乙醛误报率 | 乙醇召回 | 甲苯→乙醛率 |
|---|---|---:|---:|---:|---:|---:|
| E0 官方 | 0.322759 | 0.0000 | 0.0000 | 0.0000 | 0.9397 | 0.0000 |
| r2 冠军 | 0.607090 | 0.8276 | 0.0559 | 0.1783 | 0.9494 | 0.8544 |
| control 普通续训 | **0.633229** | 0.8621 | 0.0546 | 0.1907 | 0.9475 | 0.8844 |
| targeted 定向候选 | 0.607795 | **0.9310** | 0.0586 | 0.1911 | 0.9319 | 0.8929 |

判定 **REJECT**：定向重采样提高了乙醛召回，但**没有降低**甲苯→乙醛错分率（反而 +0.86pp），
乙醛精确率仅 +0.40pp、Macro-F1 −0.0254、乙醇召回 −1.56pp；不满足预注册门槛。
结论：batch6 的甲苯→乙醛混淆不能靠类权重/重采样解决，下一轮需特征级或专门的去混淆策略；
本批为已观察批 DEV_REPLAY，不是独立证据。

### 11.6 资源（Windows，CPU，无 GPU/云）

| 运行 | 墙钟 | CPU 秒 | 峰值 RSS | 训练秒 | 推理秒 | 候选/步数 |
|---|---:|---:|---:|---:|---:|---|
| 气体 stream | 25.219 | 9.062 | 191.13 MB | 1.740 | 15.533 | 3 / 815 |
| 轴承 stream | 25.839 | 20.547 | 53.75 MB | 0.807 | 7.347 | 1 / 832 |
| 发动机 stream | 95.097 | 69.188 | 281.17 MB | 4.957 | 52.906 | 1 / 6,711 |
| batch6 专项 | 见 result.json | — | — | 2 候选 × 5 epoch | — | 2 / 580 |
| 合成故障套件 | 约 2 分钟 | — | — | — | — | — |

### 11.7 测试与导出

- 全量单测：**394 项 OK（6 skip）**（含本轮新增 `tests/unit/test_live_stream.py` 8 项；
  上一轮为 239 项，本轮新增/继承测试均通过）；
- 旧统一入口回归：`run_unified_harness.py run`（short_flow）新 run-id
  `unified-synth-short-recheck-20261112` 19/19 checks PASS，旧入口仍可复现；
- 离线导出重新生成：`pending runs: 101`（全部 derived、0 incomplete，覆盖新增
  d4-stream 3 / d4-gas-batch6 1 / d4-qwen 2），`delivery manifest: PASS（191/191 paths exist）`，
  `checks: PASS`，`cloud_write_performed=false`；
  证据：`outputs/experiments/d2-evidence/export/`。

## 12. 第四轮（2026-11-12 晚）：Qwen 决策接入 + 三任务性能优化

> 证据类别：真实事件 `A_SIMULATED` / DEV_REPLAY；合成证据 `SYNTHETIC_ONLY`；
> 真实 Qwen 合成联调 `PLATFORM_LLM`。**不是平台成绩**；真实证据 Qwen 外发未授权，
> 默认 fail-closed。完整报告：`docs/round4-report.md`。

### 12.1 新增入口、配置与工具

| 项 | 内容 |
|---|---|
| Qwen 决策入口 | `stream --decision-policy qwen`（`scripts/run_unified_harness.py`）；`adapters/llm/live_decision.py`（证据包/授权守卫/预算/usage 登记）；`live_runner` 合成夹具接线修复 + `result.llm`；`live_stages` 逐类错分进入诊断 + preset 双层 fail-closed |
| 预注册配置 | `configs/drift/gas_stream_r4.json`（sha `49dd66e7…`）、`bearing_stream_r4.json`（sha `d7790216…`）、`engine_stream_r4.json`（sha `ef13a8f2…9e45`）、`synthetic_qwen_r1.json` |
| 共享 driver 扩展 | `src/zhixun_engine/tasks/regression_stream_driver.py` 通用 train/predict/gate hooks（未配置时零行为变化；预注册模块 `src/zhixun_engine/tasks/bearing/round4.py`、`src/zhixun_engine/tasks/engine_rul/round4.py`） |
| 气体 | `scripts/run_gas_round4_offline.py`、`scripts/run_gas_round4_calib_probe.py`、`scripts/run_gas_round4_trajectory.py`、`scripts/run_gas_round4_focus.py`、`src/zhixun_engine/tasks/gas/stream_driver.py`、`src/zhixun_engine/tasks/gas/mlp_head_strategy.py` |
| 轴承 | `scripts/run_bearing_loo_r4.py`、`scripts/run_bearing_loo_r4b.py`、`configs/experiments/bearing_loo_r4.json`、`configs/experiments/bearing_loo_r4b.json` |
| 发动机 | `scripts/run_engine_round4_comparison.py`、`tasks/engine_rul/round4.py` |
| 对照/核验工具 | `scripts/round4_compare.py`（逐事件决策/指标差异）、`scripts/round4_matrix.py`（同配置 rule/mock/qwen 矩阵）、`scripts/round4_verify.py`（红线核验） |

### 12.2 结果（全部来自 d5 run 产物）

| 任务 | 基线 | 本轮最佳 | 变化 | 关键证据 |
|---|---|---|---|---|
| 气体 A | E2 六批均值 0.568800 | **0.688993** | **+0.120193**（目标 0.70 差 0.011007；batch6 甲苯→乙醛 0.8437→0.0021；batch8 0.3310→0.7236） | `d5-gas/gas-stream-r4-20261112T141426Z`；`docs/gas-round4.md` |
| 轴承 B | E2=E0 5 事件均值 RMSE 392.131 | 392.131（MAINTAIN，不晋升） | 0（8 LOO 候选 + 3 条件化候选全部未过预注册门槛；门控设备候选 −19%/−22% 但不可晋升） | `d5-bearing/bearing-stream-r4-20261112T140100Z`、`loo-r4-20261112T2215Z`、`loo-r4b-20261112T2215Z`；`docs/bearing-round4.md` |
| 发动机 C | dev pooled 54.449 | **54.333（−0.21%）**；FD002 −1.03%、FD004 +0.19%、FD003 门控 +1.24% | MAINTAIN；残差 clip5 候选晋升（dev-02 门控 −2.94%），高估率/P95 下降 | `d5-engine/engine-stream-r4-20261112T141103Z`、`engine-r4-compare-20261112T140207Z-300d53f9`；`docs/engine-round4.md` |
| Qwen 决策 | rule 路径 | 真实 Qwen 合成运行 20/20 checks：`TRAIN` 提案→PERMIT→候选→GATE PASS→晋升；2 调用/3135 tokens；与同配置 rule semantic_digest 相同 | 真实证据 qwen fail-closed（qwen_calls=0，全 `EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`）与规则等价；真实证据对照待授权 | `d5-qwen/syn-qwen-real-r1`、`d5-qwen/syn-rule-control-r1`、`d5-qwen/gas-qwen-failclosed-r1`；`docs/qwen-decision-stream.md` |

### 12.3 规则 vs Qwen 同数据流对照（`outputs/experiments/d5-final/`）

- 同配置/同菜单/同预算矩阵：`matrix-{gas,bearing,engine}-r4.json`、`compare-*-vs-{mock,qwen}/comparison.{json,md}`。
- 真实证据 qwen 全部 20/20 checks、零网络、决策=规则回落，指标与 rule 完全一致。
- Mock 零网络替身：气体在 dev-03 由 KEEP 变 TRAIN，提前消耗第 3 候选预算并丢失 batch8 晋升，
  E2 均值 0.688993→0.623673（−0.0653）；轴承/发动机决策变化但候选 DEFER/REJECT、指标不变。
- 真实 Qwen 在真实证据上的决策质量需外发授权后补跑（命令见 `docs/round4-report.md` §1.4）。

### 12.4 红线与测试

- `scripts/round4_verify.py` 对 14 个交付 run 全 PASS：锁定数据打开 0（batch9/10、Bearing3_5、
  engine test/RUL）、先封存后开标签、预算不超限、真实证据 qwen 零调用、配置 sha 一致。
- 既有已验收运行（d0–d4）只读未改写；四任务 d5 运行 `cloud_writes=0`、`gpu_seconds=0`。
- 全量单测：`Ran 474 tests, OK (skipped=5)`。

复现命令与证据索引见 `docs/round4-report.md` §7/§9。
