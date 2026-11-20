# 要求 → 工程入口 → 可复现测试 → 证据 → 状态 映射表（最终版）

本表由 T5（delivery-evidence）在第三轮最终整合时更新（2026-11-12）。依据：

- 赛题规则 PDF 第 3–5 页（直接解析，见下方来源说明）；
- 交接书《以比赛要求验收》表 4 行与 §四交付清单；
- 平台截图与团队对照记录（仅见团队转述，已标注待核实）；
- 工程内最终证据：D0-1…D0-4 冻结与验收、SwanLab 17 条、气体 batch3 接入、气体合成 Harness、
  T2 统一 Harness、T1 气体 r1/r2、T3 三任务训练、T6 气体策略对照、T4 受限决策层。

本版状态口径（只区分四类，不再使用中间态）：

- `已本地验证`：有本地证据与可复现测试支撑，可在工程验收中直接引用；
- `部分本地验证`：本地部分已验，仍需官方/平台材料或后续交付项补全（缺口写在括号里）；
- `待平台复验`：只能由真实平台/隐藏流行为确认，本地不得伪造；
- `待官方核实`：官方文字材料或 SDK 契约未取得，只能按团队转述与防守实现推进。

可复现测试统一在仓库根执行：`./.venv/Scripts/python.exe -m unittest tests.unit.<模块> -q`。
路径均为仓库相对路径（下称 `<仓库根>`）；外部赛题资料只读引用，不进入本仓库索引校验。

## 一、证据类别定义（本表用到的四个标签）

**数据维度和平台维度是两件事，不要混用。**`A_SIMULATED` / `SYNTHETIC_ONLY` 说明数据来源；
`MOCK_PLATFORM` / `PLATFORM` 说明是否存在真实平台交互证据。

| 标签 | 含义 | 本工程当前可指向的证据 |
|---|---|---|
| `A_SIMULATED` | 在组委会发放的 A 包数据（本地副本或官方公开 train/validation 切分）上做的本地模拟实验；**不是**官方隐藏 B 包正式评测 | 气体 r1/r2 六事件运行、batch3 接入验收、D0-1…D0-3、T3 三任务续训、T6 策略对照、T5 资源实测、T4 T1 证据回放链 |
| `SYNTHETIC_ONLY` | 全部数据为人造夹具/合成生成；只验证流程、权限、状态机与工程约束，**不是模型效果证据** | 气体合成 Harness 三场景、T2 统一 Harness 30 run/6 恢复点、T4 合成决策链与故障注入、T5 合成资源实测 |
| `MOCK_PLATFORM` | 用本地桩件/模拟回执复现平台契约（SDK 字段、提交/生效时序），没有真实平台交互 | T4 MockProvider 决策链与平台契约本地校验（3 条权威 run，未发起真实网络请求） |
| `PLATFORM` | 真实平台交互并留有可回读证据 | 目前仅有 SwanLab 17 条 D0 实验记录（API 逐条核验 VERIFIED_VIA_API / FINISHED）；PyTRiO 与评测平台**尚无** |

注意：SwanLab 17 条记录属于「A_SIMULATED 数据 + PLATFORM 记录通道」——数据是本地 A 包模拟，
但记录确实写入真实云端并回读核验通过，因此记录本身记 `PLATFORM`，指标口径仍记 `A_SIMULATED`。

## 一之二、本轮冻结口径（2026-11-12 下午，两处冻结决定 + 指标命名冻结）

以下口径对 requirements-trace、delivery-index 与 round2-changelog 三处同时生效；
后续文档复述不得改写，除非提升协议/口径版本并重新登记。

### 1. 发动机 dev 事件清单冻结

- **权威设计**：发动机开发流以 `configs/data_splits/rul.json` 的 `streams/dev/events`
  为准（12 个 dev 事件 `rul-dev-01..12`，按 FD002/FD004 整机区间顺序；另有 gate 2 个事件、
  final 4 个事件，共 18 条 `arrival_sequence`）。
- **既有对照构造**：T3 的 8 个整机事件（`dev_D1..D8`，FD002/FD004 各 4 组）是既有对照构造，
  不是新的权威事件清单；它与 12 事件设计的关系是「更粗的整机分组对照」，
  仅用于官方 checkpoint 接续/小预算训练的对照报告，不改变 `configs/data_splits/rul.json` 的权威角色。
- 引用要求：后续窗口/诊断/异构对照若使用 8 事件，必须标注「既有对照构造」并给出与 12 事件设计的对应关系；
  不得把 8 事件写成官方/权威事件清单。

### 2. 轴承目标冻结

- **冻结目标**：轴承任务按官方包的 **34 维特征→分钟级 RUL 回归**（`target_unit=minutes`，
  RMSE/MAE、逐设备/最差设备、高估率）冻结。
- **偏差说明保留**：旧手册/旧配置中的「正常/早期退化/严重退化三分类」设计不再作为交付目标，
  只作为历史偏差说明保留（可与 34 维 RUL 回归并列引用，但不得冒充当前目标）。
- 依据：`configs/data_splits/bearing.json` 与官方 `cpu-b-rul-20261110-v1` 任务包；
  轴承 3_5 保持未读。

### 3. 指标命名冻结（气体诊断/监测）

气体诊断与晋升后监测统一使用以下三个类 4（乙醛）指标名与公式（`metric_policy_id=gas-fixed6-r2` 之下）：

| 冻结名称 | 公式 | 说明 |
|---|---|---|
| `support_share_c4` | `support(class4) / n_samples` | 真值支持占比：本批全部样本中真值为 class4 的比例。**占比 ≠ 精确率** |
| `precision_c4` | `true_positive(class4) / predicted_support(class4)` | 精确率：分母是本批被判为 class4 的样本数；分母为 0 时记不可判（null + reason），不得按 0 或 1 补齐 |
| `false_alarm_rate_c4` | `(predicted_support(class4) - true_positive(class4)) / (n_samples - support(class4))` | 误报率：分母是本批真值非 class4 的样本数；缺支持时记不可判 |

r2 实测参照（`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/per_batch.json`，
E2 现役，dev-03=batch5 → dev-04=batch6）：

- `support_share_c4`：23.35% → 1.26%；
- `precision_c4`：95.45% → 5.59%；
- `false_alarm_rate_c4`：1.32% → 17.83%；
- dev-04 共 405 条 class4 误报，其中 **399 条真值为甲苯（class6）**——即乙醛误报主要来自甲苯被错判为乙醛，
  复述时不得把「占比/误报率」写成「精度」。

## 二、来源说明与已解析证据

| 来源 | 取用方式 | 可靠性与待核实项 |
|---|---|---|
| `赛题/智训引擎赛题规则.pdf` 第 3–5 页 | 用 TeX Live 2026 的 `pdftotext -f 1 -l 6 -enc UTF-8` 直接提取（PDF 为文本型），提取副本见 `outputs/experiments/d2-evidence/sources/rules_pdf_extract_pages1-6.txt`；PDF 文件 SHA-256 `dfe2972ecfeee3845adb917145f9f57477f9ec363b526524cb6a714bf961d3be`（1,609,625 B） | 直接官方来源，可复核；与资料目录 `规则提取_初稿.txt` 内容一致 |
| 交接书《以比赛要求验收》4 行与 §四交付清单 | 团队转述 + 引用官方 PDF/平台截图 | 4 行表明确对应「赛题规则 PDF 3–4 页 + 平台截图 + 团队对照记录」。平台截图原件本轮未直接读取，**平台轮次/试运行次数为转述，待核实** |
| 平台截图与团队对照记录（见 v2.0 §2.1） | 团队转述 | 10 轮优化、每队 10 次试运行、正式 2 次、客观 35/主观 65 + 细节加分 10、镜像 ≤2 GB、4 核 8 GB 等为转述；**未见官方截图原件与《实验记录规范》全文，待核实** |
| `赛题/培训纪要.txt` | 线上培训录音转写 + 纪要 | 转写有 ASR 错误（同音写成 PyArrow/PyTorch，官方 PDF 为 **PyTRiO**）；与 PDF 冲突时以 PDF 为准 |
| `configs/data_protocol.json`（r3）与 `configs/m0/manifest.v1.json` | 工程冻结协议/清单 | 系统运行时读取的正式契约，非外部转述；A 包身份已由队长 2026-11-11 确认 |

**文档修正记录（2026-11-12 下午）**：T1 气体 r2 此前在部分文档被误写为「同批晋升与回滚各一次」，实为 **1 次晋升（`promotions[0].allowed=true`）、1 次回退检查未触发（`rollbacks[0].triggered=false`，code=ROLLBACK_NOT_TRIGGERED）**；旧域保持 Δ=+0.165958 不变。依据 `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json`。

## 三、主表

状态缩写：`已本地验证` / `部分本地验证`（缺口在括号内）/ `待平台复验` / `待官方核实`。

| 来源 | 需要实现并验证的能力 | 工程入口 | 可复现测试 | 证据路径 | 当前状态 | 证据类别 |
|---|---|---|---|---|---|---|
| R1 · PDF 第 3 页·任务 1 | 自动完成「漂移监测—诊断归因—实验优化—评估上线—回滚」闭环；模型层自迭代＋策略层自改进（受控 RSI） | `src/zhixun_engine/harness/runtime.py`、`src/zhixun_engine/harness/authority.py`、`src/zhixun_engine/harness/closed_loop.py`、`src/zhixun_engine/harness/post_promotion.py`、`src/zhixun_engine/harness/unified.py`、`scripts/run_unified_harness.py` | `tests.unit.test_harness_access`；`tests.unit.test_gas_synthetic_loop`；`tests.unit.test_unified_harness` | `outputs/experiments/d2-unified/summary.json`（30 run、16 项聚合 checks PASS）；`outputs/experiments/d2-unified/checks.json`；`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json`（r2：1 次晋升、1 次回退检查未触发，`rollbacks[0].triggered=false`）；`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-20261111T200003Z-95c2f762/result.json`（r1：0 晋升）；`outputs/experiments/system/gas/system-gas-20261111T175826Z-1384e308/result.json`（合成三场景） | 已本地验证（r1 六事件 0 晋升、r2 六事件 1 次晋升、1 次回退检查（未触发，`rollbacks[0].triggered=false`）、统一入口 30 run/6 恢复点）；真实隐藏流与平台闭环待平台复验；本轮 T8 batch5→6 诊断归因（31 个证据 ID；batch6 DEGRADED：precision_c4 5.59%、false_alarm_rate_c4 17.83%） | `A_SIMULATED`＋`SYNTHETIC_ONLY` |
| R2 · PDF 第 3 页·任务 2 | 全部训练/调度/评估实验按《实验记录规范》完整记录、可查历史→实验→决策链 | `src/zhixun_engine/adapters/experiment/swanlab.py`、`src/zhixun_engine/adapters/experiment/export_offline.py`、`scripts/backfill_d0_swanlab.py`、`configs/m0/manifest.v1.json` | `tests.unit.test_swanlab_routing`；`tests.unit.test_delivery_evidence` | `outputs/experiments/d0-cloud-sync/mapping.json`；`outputs/experiments/d0-cloud-sync/allowlisted-exports.json`；`outputs/experiments/d0-cloud-sync/cloud-readback.json`；`outputs/experiments/d2-evidence/export/synced-reference.json`；`outputs/experiments/d2-evidence/export/pending-sync.json` | 部分本地验证：17 条真实云端记录 `PLATFORM` 已核验且不重传；57 条新运行已只读派生为离线待同步清单（零云端写入）；官方《实验记录规范》全文与同步授权待官方核实 | `PLATFORM`＋`A_SIMULATED` |
| R3 · PDF 第 3 页 | 系统无人工干预自主运行，在隐藏测试流上自动维持并提升性能、按时输出 | `src/zhixun_engine/harness/unified.py`、`src/zhixun_engine/harness/resumable.py`、`scripts/run_unified_harness.py` | `tests.unit.test_gas_synthetic_loop`；`tests.unit.test_unified_harness` | `outputs/experiments/d2-unified/summary.json`；`outputs/experiments/d2-unified/unified-synth-short-baseline/recovery/summary.json`（6 个中断点真杀进程 → `--resume`，语义摘要相等、预算不重复扣）；`outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/ledgers/events.jsonl` | 已本地验证（合成）：30 run、6 中断点、重复事件/超时/末轮/回滚全覆盖；真实隐藏测试流与平台调度待平台复验；本轮 T7 数据源验收：启动/未来批 0 打开、封存前取标签被拒、篡改封存失败、3 中断点 kill exit=70→--resume 等价 | `SYNTHETIC_ONLY`＋`A_SIMULATED` |
| R4 · PDF 第 3–4 页·提交资料 | 交付模型配置、Harness 系统镜像、云端实验记录链接/查询依据、系统运行说明文档 | `scripts/run_unified_harness.py`、`docs/delivery-index.md`、`requirements.lock.txt`、`src/zhixun_engine/adapters/experiment/export_offline.py` | `tests.unit.test_unified_harness`；`tests.unit.test_delivery_evidence` | `docs/delivery-index.md`；`requirements.lock.txt`；`docs/unified-harness.md`；`outputs/experiments/d2-evidence/export/delivery-manifest.json` | 部分本地验证：运行说明/统一入口/依赖锁/离线导出与交付自检已就绪；Harness 系统镜像与 Linux 离线构建未做（后续交付项） | 无平台证据 |
| R5 · PDF 第 4 页·评分 | 客观分考察单位增益的算力（GPU 时长/训练额度）、标注配额、大模型 Token；门槛含「不低于组委会静态基线」 | `scripts/measure_windows_resources.py`、`configs/data_protocol.json` 的 `evaluation.system_metrics`、D0-1 官方原版 | `tests.unit.test_delivery_evidence`；`tests.unit.test_d0_1_baseline` | `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`（r2 全流程：墙钟 24.086 s/CPU 3.344 s、Token 0、云端 0）；`outputs/experiments/d2-evidence/evidence-20261111T195430Z-4750dd14/measurements.json`（真实+合成实测）；`outputs/experiments/d0-1/gas/d0-1-gas-20261111T120039Z-d58791f1/evidence/metrics.json`（静态基线本地复现） | 已本地验证（Windows）：r2 墙钟 24.086 s/CPU 3.344 s、3 候选 +255 步/6,394 样本、Token 0、云端 0、GPU 0；官方评分公式、静态基线实现与平台计量待官方/平台复验 | `A_SIMULATED`＋`待平台复验` |
| R6 · PDF 第 4 页·设备要求 | Python 3.10+；官方包小、普通 CPU 可完成；正式评测为统一离线环境 | `requirements.lock.txt`、`scripts/verify_dependencies.py`；运行入口不写死本机路径（`--data-root`/`ZHIXUN_DATA_ROOT`） | `tests.unit.test_delivery_evidence` | `requirements.lock.txt`；`outputs/experiments/d2-evidence/export/checks.json` | 已本地验证（Windows：主环境 44 包（含 xgboost 3.2.0）、官方 worker 3 包，均 Python 3.11.9，worker NumPy 1.26.4，校验 PASS）；Linux 评测镜像需重建复验 | `A_SIMULATED` |
| R7 · PDF 第 4–5 页·资源支持 | SwanLab 云端实验记录平台；PyTRiO 模型训推服务额度；评测平台 SDK | `src/zhixun_engine/adapters/experiment/swanlab.py`、`src/zhixun_engine/adapters/llm/pytrio.py`、`src/zhixun_engine/adapters/llm/mock_provider.py`、`docs/platform-contract.md` | `tests.unit.test_swanlab_routing`；`tests.unit.test_llm_adapter` | `outputs/experiments/d0-cloud-sync/mapping.json`；`outputs/experiments/d2-llm/README.md`；`outputs/experiments/d2-llm/d2-llm-20261111T201136Z-8c85a452/result.json`（T1 真实证据回放链）；`docs/platform-contract.md` | 部分本地验证：SwanLab `PLATFORM` 17 条 + 本地 MockProvider/平台契约 3 条权威 run；真实 PyTRiO 凭据、额度、模型 ID 与端到端联调待平台（2026-11-13 清单已备） | `PLATFORM`＋`MOCK_PLATFORM` |
| R8 · PDF 第 5 页·安全合规 | 账号安全；禁止攻击平台/获取隐藏测试集；受控防无限迭代；不得未授权外网；原创与开源许可 | `src/zhixun_engine/harness/authority.py`、`src/zhixun_engine/harness/decision_policy.py`、`configs/data_protocol.json` 禁止项 F01–F14 | `tests.unit.test_harness_access`；`tests.unit.test_p2_promotion_attribution`；`tests.unit.test_llm_adapter` | `outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/ledgers/events.jsonl`（封存前标签请求被拒）；`outputs/experiments/system/gas/system-gas-20261111T175826Z-1384e308/result.json`（负向/绕过用例）；`outputs/experiments/d2-llm/README.md`（真实 LLM 调用 0、网络 0、PLATFORM 0） | 已本地验证：权限/封存/标签隔离/负向用例/零未授权外网/零云端写入；平台侧安全策略、账号与凭据托管待平台复验 | `A_SIMULATED`＋`SYNTHETIC_ONLY`＋`MOCK_PLATFORM` |
| R9 · 培训纪要（转述） | 评测环境 4 核 8 GB Linux、无 GPU、禁止外部 API/联网；镜像 ≤2 GB 且严禁打包模型权重；只允许调用 PyTRiO 模型 | `requirements.lock.txt`、`src/zhixun_engine/adapters/llm/pytrio.py`、`docs/qwen-checklist-20261113.md` | `tests.unit.test_delivery_evidence`；`tests.unit.test_llm_adapter` | `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`（Windows 对照实测）；`docs/qwen-checklist-20261113.md`（联调通过条件） | 待官方核实＋待平台复验：转述明确但未见官方文字版；Linux 评测镜像、4 核 8 GB/镜像限额实测未做（后续交付项） | 无平台证据 |
| R10 · 培训纪要（转述） | B 包按批次下发，先从当前批输出模型/不更新判断才能取下一批；评测流标签可用；SwanLab 记录工业模型训练过程，需 ≥3 次尝试迭代 | `src/zhixun_engine/harness/authority.py`、`src/zhixun_engine/harness/runtime.py`、`src/zhixun_engine/harness/resumable.py`、`src/zhixun_engine/adapters/experiment/swanlab.py` | `tests.unit.test_gas_batch3_acceptance`；`tests.unit.test_harness_access`；`tests.unit.test_unified_harness` | `outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/result.json`（先封存后开标签、batch9/10 零读取）；`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/seals/`；`outputs/experiments/d2-unified/summary.json`（重复事件/标签延迟合成场景） | 部分本地验证：本地模拟流先封存后开标签、重复事件/标签延迟/缺失合成已验；B 包真实下发契约与标签时点/粒度待官方/SDK 核实；本轮 T7 真实数据源 batch3→4 只读两批下发（启动期打开 0、封存后才释放标签） | `A_SIMULATED`＋`SYNTHETIC_ONLY` |
| R11 · 交接书行 1 | 无人干预完成漂移监测、诊断归因、实验优化、评估上线与回滚；按时输出；完整留存记录；离线镜像可复现；正式门槛由组委会评分与静态基线判定 | `src/zhixun_engine/harness/unified.py`、`src/zhixun_engine/harness/resumable.py`、`src/zhixun_engine/adapters/experiment/export_offline.py` | `tests.unit.test_harness_access`；`tests.unit.test_swanlab_routing`；`tests.unit.test_unified_harness`；`tests.unit.test_delivery_evidence` | `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json`；`outputs/experiments/d2-unified/summary.json`；`outputs/experiments/d2-evidence/export/pending-sync.json`；`docs/delivery-index.md` | 已本地验证：闭环（r1/r2 两轮）＋记录＋离线导出链＋统一入口恢复；镜像可复现与正式门槛需平台复验 | `A_SIMULATED`＋`SYNTHETIC_ONLY`＋`PLATFORM`（记录） |
| R12 · 交接书行 2 | 三任务从平台指定检查点启动；每任务 10 轮优化；≥3 条「读历史→做实验→依据结果决策」链路；轮次/梯度步/试运行/正式次数分别记账 | `src/zhixun_engine/harness/unified.py`、`src/zhixun_engine/core/task_contract.py`、`src/zhixun_engine/tasks/bearing/adapter.py`、`src/zhixun_engine/tasks/engine_rul/adapter.py`、`src/zhixun_engine/harness/resumable.py`、`src/zhixun_engine/harness/decision_policy.py` | `tests.unit.test_unified_harness`；`tests.unit.test_task_training`；`tests.unit.test_llm_adapter` | `outputs/experiments/d2-unified/summary.json`；`outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json`（A/B/C 全 VERIFIED_A_SIMULATED）；`outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/result.json`；`outputs/experiments/d2-training/d2-training-engine-20261111T201554Z-217af39e/result.json`；`outputs/experiments/d2-llm/README.md`；`docs/three-task-training.md` | 已本地验证（本地）：A/B/C 适配 VERIFIED_A_SIMULATED、10 轮合成状态机（`configs/unified/ten_round.json`）、3+ 条决策链（T4 权威 run）；平台检查点注入方式、10 轮/试运行/正式计次待平台复验；本轮 T8 发动机 30 周期窗口（12 事件权威、119,204 窗口/529 整机、短前缀 15,341）、轴承跨快照趋势（12 根/8,711 快照）、T12 回放选择 DEV_CONTROL（REJECT） | `A_SIMULATED`＋`SYNTHETIC_ONLY`＋`MOCK_PLATFORM` |
| R13 · 交接书行 3 | 正式 Harness 驱动模型走获准 PyTRiO 路线（Qwen3.8-27B 或经许可训练模型）；平台只读状态、训练反馈、评分与发布回执以官方 SDK 为准 | `src/zhixun_engine/adapters/llm/pytrio.py`、`src/zhixun_engine/adapters/llm/mock_provider.py`、`src/zhixun_engine/harness/decision_policy.py`、`docs/platform-contract.md` | `tests.unit.test_llm_adapter` | `outputs/experiments/d2-llm/d2-llm-20261111T201136Z-8c85a452/result.json`（T1 证据 3 链）；`outputs/experiments/d2-llm/d2-llm-20261111T201135Z-b97402d2/result.json`（4 链）；`outputs/experiments/d2-llm/d2-llm-20261111T201135Z-db8a2469/result.json`（故障注入）；`docs/qwen-checklist-20261113.md`；`docs/platform-contract.md` | 已本地验证（模拟）：MockProvider 正常/超时/非法 JSON/预算耗尽/降级 + 平台契约本地校验；真实 PyTRiO 调用与端到端待 2026-11-13 联调与平台复验 | `MOCK_PLATFORM`＋`SYNTHETIC_ONLY` |
| R14 · 交接书行 4 | 记录获得改善所需 CPU/内存、训练额度、标注用量和模型 Token；交付模型配置、Harness 镜像、运行说明和可查实验记录 | `scripts/measure_windows_resources.py`、`requirements.lock.txt`、`src/zhixun_engine/adapters/experiment/export_offline.py` | `tests.unit.test_delivery_evidence` | `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`（r2 只读复核：墙钟 24.086 s/CPU 3.344 s、145 文件≈50.34 MB、3 候选 +255 步/6,394 样本、20,273 行概率自检 PASS）；`outputs/experiments/d2-evidence/evidence-20261111T195430Z-4750dd14/measurements.json`；`requirements.lock.txt`；`outputs/experiments/d2-evidence/export/pending-sync.json` | 已本地验证（Windows）：冷启动/逐轮/峰值内存/训练额度/标注/Token/退出状态均有实测；镜像、Linux 限额与平台计量待后续/平台复验 | `A_SIMULATED`＋`SYNTHETIC_ONLY` |

## 四、静态基线门槛的本地对照

「封闭评测综合性能不低于组委会静态基线」的本地口径：以 D0-4 冻结的官方原版为静态基线起点，
在官方公开 validation 上复核为 Accuracy `0.8786173633440515`、固定六类 Macro-F1 `0.7140297220788709`
（`outputs/experiments/d0-1/gas/d0-1-gas-20261111T120039Z-d58791f1/evidence/metrics.json`）。
T5 的只读自检在与该证据完全相同的公开切分上逐位复现了两个指标（容差 1e-9），
见 `outputs/experiments/d2-evidence/evidence-20261111T195430Z-4750dd14/real/resources.json`。
这只能说明本地基线可复现，**不能替代**官方静态基线与隐藏测试流评分。

## 五、最终证据补充（第三轮整合）

1. **T2 统一 Harness**：`outputs/experiments/d2-unified/summary.json`（status=PASS、30 run、
   16 项聚合 checks 全 PASS）；6 个中断点真实杀进程恢复证据
   `outputs/experiments/d2-unified/unified-synth-short-baseline/recovery/summary.json`；
   A/B/C 三任务真实只读适配验证
   `outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json`
   （全 VERIFIED_A_SIMULATED，锁定项 batch9/10、bearing 3_5、engine test/RUL 打开计数均为 0）。
2. **T1 气体 r2 全流程**：`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json`
   （23/23 checks PASS、1 次晋升、E2 六批均值 0.420265→0.570607、Δ=+0.150343；
   预注册 sha `ef367c5f…db70`，见 `outputs/experiments/d1-mlp-e0e2/prereg_freeze_full.json`；
   运行索引 `outputs/experiments/d1-mlp-e0e2/index_full.json`；文档 `docs/gas-mlp-e0e2-full.md`）。
   r1（0 晋升，`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-20261111T200003Z-95c2f762/result.json`）
   保留为对照；两轮均未读 batch9/10。
3. **T3 三任务 canonical**：轴承
   `outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/result.json`
   （20 项布尔 checks 全 PASS、label_provenance=draft、KEEP_ORIGINAL）；发动机
   `outputs/experiments/d2-training/d2-training-engine-20261111T201554Z-217af39e/result.json`
   （20 项布尔 checks 全 PASS、KEEP_ORIGINAL）；文档 `docs/three-task-training.md`。
4. **T6 气体策略对照**：`outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/comparison.json`
   （13/13 checks PASS、DEV_CONTROL、不回流 T1 正式运行）；文档 `docs/gas-strategy-comparison.md`。
5. **T4 受限决策层**：`outputs/experiments/d2-llm/README.md`（3 条 AUTHORITATIVE run：
   T1 真实证据回放 29/29、合成 4 链 34/34、故障注入 31/31；v1 run 保留为 SUPERSEDED_RETAINED）；
   文档 `docs/llm-adapter.md`、`docs/platform-contract.md`、`docs/qwen-checklist-20261113.md`。
6. **T11 异构对照 / T13 闭环监测**：T11 三 canonical（13/15/17 checks）结论为气体 XGB 不采纳、轴承 NOT_COMPETITIVE、发动机保持官方单周期路径；T13 闭环 26/26 checks（DEV_REPLAY，D4 告警但不满足回滚条件、无 ROLLBACK 执行）+ 合成回滚 14/14。只读资源复核：`outputs/experiments/d2-evidence/round2/resources.json`。
7. **T5 离线导出与自检**：57 条新运行已只读派生为标准 12 项记录
   （覆盖 d2-unified 31、d1-mlp-e0e2 5、d2-training 12、d2-llm 5、d2-gas-strategy 1、d1-dn 2、d0-3 1），
   见 `outputs/experiments/d2-evidence/export/derived-records.json`；
   交付路径自检 `outputs/experiments/d2-evidence/export/delivery-manifest.json` 全部存在；
   T1 r1/r2 只读资源复核见 `outputs/experiments/d2-evidence/evidence-t1-round2-20261112/t1-formal/resources.json`
   与 `outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json`。

## 五之二、本轮新增证据（第二轮，2026-11-12 下午）

本轮新增证据按任务分列；T9/T11/T13 尚未完成验收，状态记「进行中」，不进入最终状态判定；
收到闭环 unlock 后由 T5 更新为最终版。

| 任务 | 证据类别 | 运行/产物 | 关键验收口径 | 当前状态 |
|---|---|---|---|---|
| T7 统一数据源接口 | A_SIMULATED＋SYNTHETIC_ONLY | `outputs/experiments/d2-datasource/d2-datasource-acceptance-20261112/result.json`（16/16 checks PASS，wall 4.617 s）；`outputs/experiments/d2-datasource/unified-ds-mock-20261112/result.json`（11/11）；`outputs/experiments/d2-datasource/unified-ds-real-20261112/result.json`（11/11）；汇总 `outputs/experiments/d2-datasource/summary.json`；恢复 `outputs/experiments/d2-datasource/d2-datasource-acceptance-20261112/recovery/summary.json`；文档 `docs/data-source.md` | 启动期未来批未打开（mock/real startup opens=0）；封存前取标签被拒（NO_PREDICTIONS_SEALED / SEAL_VERIFICATION_FAILED）；篡改封存失败；进程硬杀 exit=70 后 `--resume` 基线+SEAL/SCORE/TRAIN 三中断点语义等价、游标/预算不重复；normal/delayed/absent/score_only 四类反馈（score_only 训练用途 blocked） | 已验收（16/16、11/11、11/11 checks PASS） |
| T8 历史窗口与趋势诊断 | A_SIMULATED | 气体诊断 `outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/result.json`（31/31 checks PASS，wall 18.0 s，31 个证据 ID 复算逐位一致；首跑 `...T062703Z-bfd7c96f` 30/30 已被取代保留）；发动机窗口 `outputs/experiments/d2-windows/engine-window-20261112T063828Z-f7c0d602/result.json`（25/25 checks PASS，12 事件权威、529 整机/119,204 周期/119,204 窗口、短前缀窗口 15,341、恢复后窗口摘要==完整历史）；轴承趋势 `outputs/experiments/d2-windows/bearing-trend-20261112T061036Z-b4ad2c53/result.json`（14/14 checks PASS，12 根/8,711 快照、按整根分组）；文档 `docs/gas-diagnostics.md`、`docs/historical-windows.md` | 批5→6 诊断：support_share_c4 23.35%→1.26%、precision_c4 95.45%→5.59%、false_alarm_rate_c4 1.32%→17.83%；batch5 STABLE / batch6 DEGRADED；405 条误报中 399 条真值甲苯；发动机 test/RUL 与轴承 3_5 未读 | 已验收（31/31、25/25、14/14 checks PASS） |
| T9 Qwen 证据解释与提案 | A_SIMULATED＋MOCK_PLATFORM | `outputs/experiments/d2-explain/d2-explain-20261112T070504Z-ea9df0e5/result.json`（35/35 checks PASS，四场景+负向/边界、T8 证据 ID 绑定、确定性复跑一致；证据类别 SYNTHETIC_ONLY+MOCK_PLATFORM）；文档 `docs/drift-explainer.md` | 白名单证据（无 labels/raw_features/locked_final）、四场景（正常/无效证据/反馈缺失/超时回落）、结构化+语义+许可校验、Provider 超时回落、零真实 LLM/零网络、确定性重放 | 已验收（35/35 checks PASS） |
| T11 异构建模对照 | A_SIMULATED/DEV_CONTROL | `outputs/experiments/d2-hetero/gas-xgb-20261112T073053Z-0bea8f06/result.json`（13/13 checks；D1–D3 macro 均值 E0 0.4449 / full-layer 0.6841 / XGB 0.6463，未达 +2pp → `xgb_worth_next_cycle=false`；fit 18.66 s/峰值 260.34 MB）；`outputs/experiments/d2-hetero/bearing-tree-20261112T072544Z-80a7a8b5/result.json`（15/15 checks；validation RMSE 681.16→625.98（−8.10%），但 Bearing1_4 +26.15%、审计 1_5 高估 +11.54pp>+5pp → NOT_COMPETITIVE / KEEP_CURRENT_MLP_ARTIFACT；3_5 未读）；`outputs/experiments/d2-hetero/engine-tree-20261112T073327Z-49d340d8/result.json`（17/17 checks；tree_single RMSE 88.263→tree_summary 64.620 cycles（−26.79%），12/12 事件改善、无子集回归 → representation_benefit_clear=true/small_tcn_suggestion=true（仅下一周期建议），但比官方 MLP 单周期 54.39 差 +18.8% → KEEP_CURRENT_OFFICIAL_SINGLE_CYCLE_PATH；wall 125.69 s/峰值 852.84 MB）；文档 `docs/hetero-comparisons.md` | 气体 XGBoost 未达门控 → 不采纳；轴承树在总体改善但关键设备/审计高估回归 → NOT_COMPETITIVE；发动机 30 周期摘要相对收益明确，但未超过官方单周期 MLP → 保持现路径、仅给下一周期建议；三份均 DEV_CONTROL、无晋升/无云端 | 已验收（13/13、15/15、17/17 checks PASS） |
| T12 气体回放样本选择 | A_SIMULATED/DEV_CONTROL | `outputs/experiments/d2-gas-replay/gas-replay-20261112T062958Z-9e3a0833/comparison.json`（17/17 checks PASS，wall 20.6 s，预注册 `sha256:688d2378…`；前两次 `...T062101Z-c4a113d2` 15/16、`...T062558Z-40597240` 16/16 已被取代保留）；文档 `docs/gas-replay-selection.md` | 单变量（只改回放选择）、两臂同父/lr/步数/样本总量一致；结论 **REJECT/不建议采纳**：两臂评估批 FPR 为 0 或很低导致 Δ≤−5pp 数学不可达，且处理臂未改善；r1/r2 未改动、batch9/10 未读 | 已验收（17/17 checks PASS；结论 REJECT） |
| T13 气体闭环监测与回滚 | A_SIMULATED/DEV_REPLAY＋SYNTHETIC_ONLY | `outputs/experiments/d3-closedloop/gas-closedloop-20261112T073411Z-412f22d6/result.json`（**26/26 checks PASS**，预注册 sha `7191e6e5…`，wall 22.44 s）；`outputs/experiments/d3-closedloop/synth-rollback-20261112T070747Z-60be12ba/result.json`（合成回滚 14/14）；文档 `docs/gas-closedloop-monitor.md` | 逐批 E0→E2：0.5939→0.5939、0.4893→0.4893（D2 门控 PASS 晋升、effective D3）、0.5225→0.8028、0.3228→0.6071（D4 双告警 precision_c4 0.0559/false_alarm_rate_c4 0.1783，回滚条件不满足→记录并继续）、0.3267→0.6118（恢复）、0.2664→0.3187；**无 ROLLBACK 执行（预算 1 保留）**；3 候选逐字节复现 r2、E2 逐批指标逐位一致；batch9/10 打开 0；诊断 evidence IDs 引用 batch5 5 个/batch6 7 个；监测与门控分离；零云端/零真实 Qwen | 已验收（26/26；DEV_REPLAY 非独立事件，不重复计） |

## 五之三、本轮实际完成的真实事件与独立设备数

| 任务 | 真实事件 | 独立设备/整机 | 边界 |
|---|---|---|---|
| 气体 | 6 个真实事件（batch3–8）；另有 1 条同数据闭环重放（DEV_REPLAY，不重复计） | 同一气体传感器阵列 | batch9/10 未读 |
| 轴承 | 官方包 12 根（训练 9 + 验证 3）；原始只读审计 1_5、门控 2_5 | 实际读取 14 根；3_5 未读 | 34 维→分钟 RUL；不跨设备拼接 |
| 发动机 | rul.json 12 个 dev 事件（509 台）+ init_valid 20 台 | 529 台 | test/RUL 与 locked test 未读 |
| 合成流 | 0（不计入） | 0 | SYNTHETIC_ONLY 仅流程语义 |

## 六、最终剩余依赖（仅官方/平台侧，非团队能产出）

| 编号 | 需取得的明确答复 | 影响的要求行 | 本轮防守口径 |
|---|---|---|---|
| P1 | 《实验记录规范》全文、云端记录可见范围与公开设置要求；新记录同步授权 | R2、R7、R11 | 记录按工程内部契约执行；17 条既有 `PLATFORM` 直接引用，新记录只做离线待同步清单，不写云端 |
| P2 | 平台指定 checkpoint 的挂载/注入方式、每任务 10 轮/试运行/正式计次的真实状态机 | R12 | 本地只证明从随包官方 checkpoint 接续；统一入口 10 轮为合成状态机，不伪造平台计次 |
| P3 | PyTRiO 精确模型 ID、凭据注入、额度、网络出口与端到端行为 | R7、R13 | 本轮零调用；`docs/qwen-checklist-20261113.md` 给联调清单与通过条件，接口运行时注入 |
| P4 | 官方评分脚本、静态基线实现、客观 35 分公式与跨任务权重 | R5 | 不冒充官方分；只用本地冻结口径复核，正式以官方为准 |
| P5 | 隐藏 B 包评测流：批次下发字段、标签时点/粒度/保留期、评测环境与资源限制 | R9、R10 | 本地模拟流按「先封存后开标签」实现，不假定隐藏流提供监督标签 |
| P6 | Linux 评测镜像构建要求、4 核 8 GB/镜像 ≤2 GB 限额、冷启动实测口径 | R4、R6、R9、R14 | 本轮只交 Windows 实测；镜像与 Linux 实测列为后续交付项 |
| P7 | 正式初始化来源与工业权重装包许可（I01/I02/I03） | R1、R12 | 全部登记 `pending_official`；未许可前 `OFFICIAL_EVAL` 按 I00 首批前阻塞 |

## 七、待核实项登记（U1–U8）

| 编号 | 待核实项 | 来源 | 本轮处理（防守做法） |
|---|---|---|---|
| U1 | 平台截图原件（训练起点、10 轮、试运行/正式次数、评分构成） | 团队转述（v2.0 §2.1） | 只作转述引用；本地按规则/离线运行，不声称已满足平台契约 |
| U2 | 《实验记录规范》全文与云端记录可见范围/公开设置要求 | PDF 第 3 页仅提及规范存在 | 记录按工程内部契约（`docs/experiment-recording.md`）执行；正式合规待规范原文 |
| U3 | PyTRiO 模型精确 ID、凭据注入、额度与网络出口 | PDF 第 3 页 + 培训纪要 | 本轮零调用；接口运行时注入，2026-11-13 联调清单承接 |
| U4 | 官方评分脚本、静态基线实现、客观 35 分公式 | PDF 第 4 页 | 不冒充官方分；只用本地冻结口径复核，正式以官方为准 |
| U5 | B 包批次下发字段与「标签总可用」的时点/粒度/保留期 | 培训纪要转述 | 本地模拟流按「先封存后开标签」实现，不假定隐藏流提供监督标签 |
| U6 | 正式初始化来源与工业权重装包许可（I01/I02/I03） | `configs/data_protocol.json` initialization_branches | 全部登记 `pending_official`；`OFFICIAL_EVAL` 首批前按 I00 阻塞，本地 `DEV_LOCAL_PUBLIC` 不受阻 |
| U7 | 镜像体积/构建方式与 Linux CPU 限额实测 | 培训纪要 + 交接书 §三.5 | 本轮只交 Windows 实测；镜像与 Linux 实测列为后续交付项 |
| U8 | A 包扩展数据（ZIP 外批次/整设备）在正式轮的许可 | `configs/data_protocol.json` Q04/A 包扩展问题 | 本地模拟标 `A_SIMULATED`，不进正式轮假设；以官方许可为准 |

## 第三轮新增要求映射（2026-11-12 晚）

| 要求（本轮任务书） | 工程入口 | 测试/验证 | 证据 | 状态 |
|---|---|---|---|---|
| 核实统一入口真实数据模式是否预读多批特征/标签；若存在接入两阶段读取 | `harness/unified.py`（adapted 路径返回 `LIVE_SOURCE_REQUIRED`）、`harness/live_stream.py`、`harness/live_runner.py` | `tests/unit/test_live_stream.py`；三任务运行 startup 0 打开 | `outputs/experiments/d4-stream/*/audit/file_access_audit.json` | 已修复 |
| 文件访问审计从启动覆盖读取与恢复 | `harness/data_source.py` 审计、`tasks/regression_stream_source.py` | 硬杀恢复套件 recovery 阶段记录 | `synthetic-fault-*/points/*/`、各 run `audit/` | 已本地验证 |
| 每次只给预测侧当前事件特征；现役+候选封存后才读反馈；训练只拿授权历史；门控批/未来隔离 | `live_runner.py`（SEAL→FEEDBACK→SCORE 顺序、`fit_event_ids` 许可） | 负向探测、`seal_before_feedback`/`training_only_authorized_samples` checks | 各 run `checks.json`、`ledgers/ledger-export/` | 已本地验证 |
| 同一账本绑定事件/样本集合/模型/反馈/提案/训练许可/门控/回执/生效批次 | `harness/ledger.py` 扩展表；`live_stages.py` | 三任务运行 + mock 链 | `ledgers/ledger.sqlite`、`ledger-export/*.json` | 已本地验证 |
| 短合成流覆盖封存前中断/重复/延迟缺失/候选失败/晋升/回滚，恢复后游标/现役/预算一致 | `scripts/run_stream_fault_suite.py`、`harness/synthetic_live.py` | 14/14 checks | `outputs/experiments/d4-stream/synthetic-fault-20261112T123926Z/suite.json` | PASS |
| Qwen 参数统一配置/后端校验/脱敏生效配置/预算 | `configs/llm/native_provider.json`、`adapters/llm/native_provider.py` | 配置校验 + env-check | `docs/qwen-native-sdk.md` | 已本地验证 |
| 查当前账号可用模型；目标 Qwen3.8-27B 以接口为准 | `scripts/validate_qwen_native.py models --live` | 控制面查询 | `d4-qwen/qwen-models-20261112T1335Z/models.json` | PASS（目标可用） |
| 优先原生采样 SDK（enable_thinking=false + SamplingParams） | `adapters/llm/pytrio_native.py` | probe + diagnosis 真实调用 | `d4-qwen/qwen-probe-20261112T1345Z/`、`qwen-diagnosis-20261112T1350Z/` | PASS（结构/证据/动作/预设/预算五级） |
| 模型响应接入 Harness：合法提案进训练授权/预算/门控；违规/截断/超时/证据失败规则回退 | `live_runner.MockDecisionEngine` + `_validate_proposal`；`NativeProviderDecisionEngine` 接口 | `validate_qwen_native.py mock-chain` | `d4-qwen/mock-chain-20261112T143000Z/mock-chain.json` | PASS（4/4 checks） |
| 真实 Qwen 只发纯合成证据；真实 batch6 聚合诊断需授权 | 证据包构造 `SYNTHETIC_EVIDENCE`；无真实数据外发 | usage/audit 登记 | `native_provider_audit.jsonl` | 已遵守 |
| 气体 batch6 甲苯→乙醛错分专项：同起点/同范围/同步数比较普通续训 vs 定向候选 | `scripts/run_gas_batch6_acetald.py`、`configs/data_splits/gas_batch6_acetald_r1.json` | 11/11 checks | `outputs/experiments/d4-gas-batch6/gas-batch6-acetald-20261112T205000Z/` | 已运行（REJECT，如实登记） |
| 晋升后监测按指标独立支持数；回滚优先同批静态对照/上一稳定版本 | `live_stages._monitor_event`、`rollback_reference` | 合成回滚 + 真实气体 dev-04 告警不满足回滚条件 | 各 run `monitoring/`、`result.json` | 已本地验证 |
| 三任务 E0/E2 数值对照 + 逐事件表 + 结论 | `scripts/run_unified_harness.py stream` | 12/12 checks × 3 | `outputs/experiments/d4-stream/*/per_event_table.md` | 已完成 |
| 轴承/发动机沿用现行数据划分与训练对照 | `configs/drift`（bearing_stream_r1.json、engine_stream_r1.json）、官方 worker 接续 | 三任务运行 + D2 训练对照交叉一致 | 各 run `result.json` | 已完成（均 MAINTAIN） |
| 统一入口/恢复命令/依赖说明/合成故障/三任务结果/资源记录 | `docs/live-stream.md`、`docs/delivery-index.md` | 复现命令 | 同上 | 已完成 |

## 第四轮新增要求映射（2026-11-12 深夜）

> 证据类别：`A_SIMULATED`（真实事件 DEV_REPLAY）、`SYNTHETIC_ONLY`（合成夹具）、
> `PLATFORM_LLM`（真实 Qwen 合成证据联调）。真实证据外发未授权，默认 fail-closed。
> 完整交付见 `docs/round4-report.md`。

| 要求（本轮任务书） | 工程入口 | 测试/验证 | 证据 | 状态 |
|---|---|---|---|---|
| 复用 PyTRiO 原生 SDK，把 qwen 接入统一 `stream` 实际决策入口 | `scripts/run_unified_harness.py stream --decision-policy qwen`、`adapters/llm/live_decision.py`、`harness/live_runner.py` | `tests/unit/test_qwen_decision_stream.py`（23 项） | `outputs/experiments/d5-qwen/syn-qwen-real-r1/`（20/20 checks） | 已完成 |
| Qwen 输入逐类错分/输入漂移/历史候选结果/剩余预算，输出 KEEP 或已登记预设 | 证据包构造（≤900 tokens，聚合、白名单 evidence_ids、菜单含 description） | 离线单测 + 合成真跑 proposal 记录 | `decisions/syn-dev-0*-qwen-proposal.json`、`decisions/qwen_calls.jsonl` | 已完成 |
| Harness 执行训练许可/候选评估/晋升；调用异常自动回落规则 | `_decide`/`_validate_proposal`/`_maybe_train` 双层 preset fail-closed；guard 零网络 | 合成真跑：TRAIN→PERMIT→候选→GATE PASS→晋升；fail-closed 6/6 回落 | 同 run `ledgers/ledger-export/training_permits.json`、`gates/` | 已完成 |
| 一次运行确认提案确实能触发训练 | 真实 Qwen 合成运行（2 调用/3135 tokens） | `permit-cand-A-1-1`→`cand-A-1-1`→GATE PASS→晋升 | `d5-qwen/syn-qwen-real-r1/` | 已完成 |
| 真实项目诊断摘要外发沿用现有授权范围（授权前不发，继续本地优化） | 授权守卫基于运行时源身份；`ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1` 才放行 | gas/bearing/engine 真实证据 qwen 全零网络回落 | `d5-qwen/gas-qwen-failclosed-r1/` | 已遵守 |
| 气体 batch3–8 固定六类 Macro-F1 0.5688→0.70/0.80；修 batch6 甲苯→乙醛与 batch7–8 乙醛 | `configs/drift/gas_stream_r4.json`（3 preset）、`tasks/gas/stream_driver.py`、`scripts/run_gas_round4_offline.py`、`scripts/run_gas_round4_trajectory.py` | 15 项离线单测；stream 14/14 checks | `d5-gas/gas-stream-r4-20261112T141426Z/`（0.688993，+0.120193） | 未达 0.70（差 0.011007），交付最优+瓶颈 |
| 把真正有区别的训练方案加入 Qwen 菜单 | gas r4 三个 preset（ls-invsqrt-calibrated / wce-invsqrt-calibrated / full-layer-calibrated）；轴承 2 个；发动机 2 个 | preset 双层 fail-closed + menu description | 各 `configs/drift/gas_stream_r4.json`、`configs/drift/bearing_stream_r4.json`、`configs/drift/engine_stream_r4.json` 的 `fit_rule.presets` 与 `decision.menu_presets` | 已完成 |
| 轴承整根留出筛选候选 + 跨设备/跨工况 RMSE + 高估率 | `scripts/run_bearing_loo_r4.py`、`scripts/run_bearing_loo_r4b.py`、`tasks/bearing/round4.py`、`configs/drift/bearing_stream_r4.json` | 两周期预注册；LOO checks 12/8；stream 14/14 | `d5-bearing/loo-r4-20261112T2215Z/`、`loo-r4b-20261112T2215Z/`、`bearing-stream-r4-20261112T140100Z/` | 已完成（MAINTAIN，替代证据未达门槛） |
| 发动机同整机切分比较 MLP/残差校正/轻量时序，优先独立工况有收益者 | `scripts/run_engine_round4_comparison.py`、`tasks/engine_rul/round4.py`、`configs/drift/engine_stream_r4.json` | 17 checks 对照；stream 14/14 | `d5-engine/engine-r4-compare-20261112T140207Z-300d53f9/`、`engine-stream-r4-20261112T141103Z/` | 已完成（MAINTAIN；残差 clip5 晋升，FD003 +1.24%） |
| 同一数据流/候选菜单/预算对照规则与 Qwen，记录训练选择/生效时点/指标变化 | `scripts/round4_matrix.py`、`round4_compare.py` | 9 个矩阵 run 全 PASS；逐事件决策差异表 | 、`compare-*/comparison.{json,md}` | 已完成本地部分（真实 Qwen 真实数据待授权） |
| 红线：batch9/10、Bearing3_5、engine test/RUL 未读；先封存后开标签；零云端 | `scripts/round4_verify.py` | 14 个交付 run 全 PASS |  | PASS |
| 交付基线/最佳可复现结果/逐批与逐设备变化/成本/复现命令 | `docs/round4-report.md`、`docs/gas-round4.md`、`docs/bearing-round4.md`、`docs/engine-round4.md`、`docs/qwen-decision-stream.md` | 全量单测 474 项 OK（5 skip） | 同上 | 已完成 |
