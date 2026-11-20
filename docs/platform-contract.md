# 评测平台契约登记与校验（平台部分）

2026-11-12 · 状态：`formal_binding_blocked_pending_sdk` · 本轮证据类别：`MOCK_PLATFORM` / `SYNTHETIC_ONLY`

## 1. 目的与结论

按现有**正式赛题规则**、**培训纪要逐字转写**、**平台截图团队转述**与**公开文档引用**能确认的字段，
建立可校验的契约登记；本地模拟回执只能标 `MOCK_PLATFORM`，正式回执只能标 `PLATFORM` 且本轮不得伪造。
**结论：正式 SDK 契约（Q02/Q05/Q07/Q08/Q09/Q13）未取得，正式平台绑定保持阻塞，本轮产生 0 条 PLATFORM 证据。**

配置文件：

| 文件 | 作用 |
|---|---|
| `configs/platform/sdk_contract.json` | 已确认要求、未确认关键项、内部规范化回执、正式放行闸门 |
| `configs/platform/local_mock.json` | 本地模拟平台档（无网络、确定性回执模板、故障注入清单） |
| `configs/platform/formal_profile.json` | 正式档：仅登记运行时注入变量名与解锁条件，本轮不启用 |
| `src/zhixun_engine/harness/decision_policy.py` | `PlatformReceiptValidator` / `platform_contract_summary` 实现 |
| `scripts/validate_llm_adapter.py` | 生成并校验模拟回执、伪造 PLATFORM 被拒的证据 |

## 2. 证据来源与等级

| 来源 | 路径 | 等级 | 说明 |
|---|---|---|---|
| R01 正式赛题规则 PDF 第 3–5 页 | 资料目录 `赛题/智训引擎赛题规则.pdf`（提取文本 `赛题/规则提取_初稿.txt`） | `formal_confirmed` | 当前唯一正式依据 |
| R05 线上培训逐字转写 | 资料目录 `赛题/培训纪要.txt` | `meeting_transcript_only` | ASR 错字多；PyArrow/PyTorch/petrel 一律按 PyTRiO 登记；不能替代 SDK 文档 |
| V01 平台截图（团队转述） | `智训引擎_技术方案审查与迭代路线_v2.0_20261111.md §2.1` | `team_transcription_pending_recheck` | 本机无可机器校验原图 |
| P05 公开文档引用 | 《完整技术实施手册》4.2 引 PyTRiO 公开文档 | `public_docs_unverified_locally` | 公开通用端点不是赛事网关授权证明 |

## 3. 已确认要求（13 项，按证据等级）

| # | 字段 | 要求 | 来源 | 等级 |
|---|---|---|---|---|
| 1 | `hidden_test_managed_by_platform` | 正式评测在平台管理的隐藏测试流上执行，团队赛前无权访问 | R01 p3 | formal_confirmed |
| 2 | `offline_unified_eval_environment` | 正式评测在指定设备、统一离线环境执行 | R01 p3/p4 | formal_confirmed |
| 3 | `pytrio_driver_model` | 驱动 Harness 的大模型须为 PyTRiO 训练模型或 PyTRiO Qwen3.8-27B | R01 p3 | formal_confirmed |
| 4 | `official_data_package_scope` | 官方数据包含公开训练/验证集（含标签）、评测脚本、隐藏测试流 | R01 p3 | formal_confirmed |
| 5 | `full_experiment_records_required` | 全部训练/微调/调整/评估实验按《实验记录规范》完整记录并提交可查依据 | R01 p3–p4 | formal_confirmed |
| 6 | `baseline_static_threshold` | 正式综合性能不得低于组委会静态基线 | R01 p4 | formal_confirmed |
| 7 | `three_attempt_chain_threshold` | 基础门槛要求完整记录；会议口径为至少 3 次「读历史→做实验→依据结果决策」尝试 | R01 p4 + R05 19:11 | meeting_transcript_only |
| 8 | `batch_delivery_decision_before_next` | B 包按批次下发；先输出当前批模型/不上线判断才可获取下一批 | R05 41:09 / 46:xx | meeting_transcript_only |
| 9 | `eval_stream_labels_available` | 评测流上系统总能拿到标签、无需额外配额；时点/用途/留存待 Q02/Q03/Q08 | R05 44:16 | meeting_transcript_only |
| 10 | `resource_envelope_4c8g_no_gpu_2gb` | 4 核 8GB、无 GPU、镜像 ≤2GB，仅允许访问 PyTRiO | R05 27:26–28:34、14:18 | meeting_transcript_only |
| 11 | `ten_optimization_rounds_per_dataset` | 三任务从平台 CPU checkpoint 启动，每数据集 10 轮；轮次/梯度步/试运行分别记账 | V01 §2.1 | team_transcription_pending_recheck |
| 12 | `trial_and_formal_run_limits` | 每队最多 10 次试运行（跨版本累计）；正式最多 2 次，第二次须申请 | V01 §2.1 | team_transcription_pending_recheck |
| 13 | `pytrio_openai_compatible` | PyTRiO 提供 OpenAI 兼容调用与托管权重路径（公开文档；网关授权另核） | P05/手册 4.2 | public_docs_unverified_locally |

> 任何“正式评分/正式基线/SDK 字段”结论必须以官方发布件与真实回执为准，本文与配置均不冒充官方契约。

## 4. 未确认关键项（7 项，全部阻塞 PLATFORM 证据）

| ID | 未确认项 | 影响 | 阻塞 | 当前处理 |
|---|---|---|---|---|
| Q02 | 官方取批/提交/ACK/生效/幂等契约与 SDK 方法名、字段名 | 流事件、封存时点、状态机、回执对账 | PLATFORM 证据与正式提交 | 缺失时阻塞，本地只走 MOCK_PLATFORM |
| Q03 | 标签释放时点/粒度/保留期限/可进入后续训练范围 | `fit_eligible_from_round` 与回放资格 | 自动标签使用/正式在线训练 | 默认先封存后评分，范围以许可为准 |
| Q05 | PyTRiO 精确模型 ID、批准 URL、网关频率、额度、重试与降级政策 | LLM Provider 绑定、资源评分 | 真实 LLM 调用与正式评测 | 运行时注入；仓库不含真实值；fail-closed |
| Q07 | 官方评分脚本/静态基线/分值公式 | 客观分与门槛判定 | 正式成绩声明 | 本地指标显式标非官方口径 |
| Q08 | 记录同步通道与评测期网络白名单（SwanLab 云端与断网评测如何并存） | 实验记录导出链路 | 评测期云端记录 | 评测期按无外网处理，离线记录 + 获准补传 |
| Q09 | 提交镜像格式/入口/挂载/装载检查点方式/时限 | 镜像打包与冷启动 | 正式提交 | 本地 Dockerfile 草案，正式按官方规范转换 |
| Q13 | 每轮允许的数据/标签/训练候选数与生效时点 | 状态机与预算 | 正式 10 轮执行 | 本地按预注册模拟执行，轮次语义待确认 |

另有次要待核实（不单独阻塞本轮）：会议日期与录屏源、4B 模型是否仅限 PyTRiO 后训练路径、
官方重跑申请流程、`《实验记录规范》` 正式发布件。

## 5. 内部规范化回执契约（团队设计，不是官方 SDK 字段）

`configs/platform/sdk_contract.json → normalized_receipt`：

- **必填**：`receipt_id`、`evidence_class`、`source`、`phase`、`status`、`batch_id`、
  `round_index`、`payload_sha256`（64 位 hex）、`idempotency_key`、`issued_at`；
- **可选**：`attempt`、`note`、`contract_version`；
- **phase 枚举**：`ACQUIRE_BATCH`、`PREDICT_SUBMIT`、`DECISION_SUBMIT`、`MODEL_UPDATE_SUBMIT`、`ACK`；
- **status 枚举**：`ACCEPTED`、`REJECTED`、`DUPLICATE_IGNORED`、`UNKNOWN`；
- **仅正式平台允许字段**：`sdk_version`、`sdk_receipt_id`、`platform_raw_status`、
  `platform_raw_receipt_sha256`、`effective_at`、`platform_submitted_at`。

字段证据等级逐项登记在 `normalized_receipt.field_evidence_level`；凡标 `unconfirmed_pending_Q02`
的字段，本地模拟不得提供、正式回执必须来自真实 SDK。

## 6. 校验规则（`PlatformReceiptValidator.validate`）

| 输入 | 结果 |
|---|---|
| 合规 `MOCK_PLATFORM` 回执（source=mock_platform + mock_profile_version） | `ok=true`，`mock_evidence=true`，`formal_evidence=false` |
| `MOCK_PLATFORM` 携带任一 platform-only 字段 | `ok=false`，`MOCK_CLAIMS_PLATFORM_FIELDS` |
| 把模拟回执改成 `PLATFORM` + 伪造 SDK 字段 | `ok=false`，`PLATFORM_BINDING_BLOCKED_PENDING_SDK`（正式闸门阻塞）；即便未来解锁，也要求真实 SDK 原始字段与原文哈希 |
| `SYNTHETIC_ONLY` 作为平台回执 | `ok=false`，`EVIDENCE_CLASS_NOT_PLATFORM` |
| 缺必填字段 / phase/status 非法 / payload hash 格式错 | `ok=false`，对应 `RECEIPT_*` 原因码 |

正式闸门 `formal_gate.blocked=true`，解锁条件（全部满足才可解除）：

1. 取得官方 SDK 文档与包并登记 SHA-256；
2. 逐字段映射表（官方字段→内部字段）与样例回执；
3. Q02/Q05/Q07/Q08/Q09/Q13 关闭并留证；
4. PLATFORM 回执解析/对账/幂等/生效点测试通过；
5. 获准试运行授权与额度；
6. `formal_profile` 环境注入完整（不落仓库）；
7. 人工双复核并登记授权时间。

## 7. 与 T2 统一 Harness `MockPlatform` 的关系

T2 的 `harness/unified.py` 自带 `LocalLoopbackPlatform` / `MockPlatform` 回执与 `MOCK_PLATFORM`
证据常量（`core/task_contract.py`）。本模块的回执契约是**并行的团队规范化契约**，两者关系：

- 证据类别命名一致（`MOCK_PLATFORM`），禁止与 `PLATFORM` 混用；
- 若要把 T2 的 MockPlatform 回执纳入本契约校验，需要字段映射（T2 回执 → 本文 §5 必填字段）；
  映射与适配属集成事项，**本轮不修改 T2 文件**；
- 正式 SDK 接入时，建议统一以本文 §5 作为内部规范化层，两个模块共享同一 `PlatformReceiptValidator`。

## 8. 运行与通过条件

```powershell
cd D:\zhixun-engine
python -X utf8 scripts\validate_llm_adapter.py --mode validate-configs
python -X utf8 scripts\validate_llm_adapter.py --mode demo-chains
```

- `validate-configs` 通过条件：exit 0，`all_passed=true`（含 `platform_formal_blocked` 检查）。
- `demo-chains` 通过条件：exit 0，`checks.json` 全部 34 项通过；其中平台相关检查：
  - `platform_mock_receipts_valid`：5 类 phase 模拟回执全部 `ok=true` 且标 `MOCK_PLATFORM`；
  - `platform_mock_not_formal`：伪造 `PLATFORM` 回执被拒，原因为 `PLATFORM_BINDING_BLOCKED_PENDING_SDK`；
  - `platform_mock_claims_platform_fields_rejected`：模拟回执携带 SDK 字段被拒；
  - `platform_synthetic_class_rejected`：`SYNTHETIC_ONLY` 不得当平台回执；
  - `platform_formal_blocked_recorded`：正式绑定保持阻塞且待核实项 > 0；
  - `no_platform_formal_evidence`：本轮未生成任何 PLATFORM 正式证据。

证据路径：权威 v2 run 为
`outputs/experiments/d2-llm/d2-llm-20261111T201135Z-b97402d2/platform/{receipts.json,validation.json}`
（demo 链）与 `...-20261111T201136Z-8c85a452/platform/`（T1 证据链，14 条决策/ACK 模拟回执），
以及各 run 的 `result.json → platform_contract`。run 清单/状态见
`outputs/experiments/d2-llm/README.md`（v2=`AUTHORITATIVE`，v1=`SUPERSEDED_RETAINED`）。

## 9. 本轮状态

- 契约文件：已建立，`sdk_contract.json` 共登记 13 条已确认要求、7 条未确认关键项；
- 模拟回执：5 类 phase 生成并全部通过 `MOCK_PLATFORM` 校验；
- 正式证据：**0 条**；任何“正式平台已验证/正式评分”的陈述都不成立；
- 待 2026-11-13 联调：PyTRiO 连通性、模型 ID 注入、真实单轮建议（见 `docs/qwen-checklist-20261113.md`）；
  平台 SDK 联调仍缺官方文档，不排入 11-13 硬性目标，只保留解锁清单。
