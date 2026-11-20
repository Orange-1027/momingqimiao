# Qwen / PyTRiO 原生采样 SDK 接入与逐级验证

> 证据类别：`PLATFORM_LLM`（LLM 路由真实、上下文为**纯合成证据**）。
> **不是**平台评测成绩，不得当作 `PLATFORM` 证据。原始样本、逐样本标签、模型文件和密钥
> 均未离开本机；真实调用上下文只包含合成诊断聚合证据。

## 0. 结论摘要

| 验证级 | 内容 | 结果 |
|---|---|---|
| 模型清单 | 当前账号可用模型（控制面查询，不计采样预算） | **2 个**：`Qwen/Qwen3.5-4B`、`Qwen/Qwen3.8-27B`（目标模型可用） |
| 结构 | 短合成输入 → 完整 JSON（`enable_thinking=false`，`max_tokens=1024`） | **PASS**：`finish_reason=stop`，完整 JSON，59+19=78 tokens |
| 证据引用 | 完整合成诊断 → 提案只引用白名单 evidence ID 子集 | **PASS** |
| 动作权限 | 提案动作 ∈ {KEEP, TRAIN} | **PASS**（`KEEP`） |
| 训练预设 | `preset_id` 来自已登记预设 | **PASS**（KEEP 无 preset） |
| 预算 | 提案可在训练/门控预算内执行 | **PASS**（KEEP 不消耗训练预算） |
| 解析健壮性 | `finish_reason=length` / JSON 截断 / Provider 超时 → 规则回退 | Mock 决策链 PASS（含非法动作回退） |
| 真实调用预算（首轮） | 计划 ≤3 次逻辑采样请求 | **已用 3/3**（1 次首轮 SDK 返回值处理失败 + 1 次结构 probe + 1 次合成诊断），此后停止真实调用 |
| 真实调用预算（第四轮 stream） | 计划 ≤2 次逻辑请求、≤4000 Token | **已用 2/2、3135 Token**（见 `docs/qwen-decision-stream.md` §5），之后不再真实调用 |
| stream 决策入口接入 | 真实 Qwen 经统一 `stream --decision-policy qwen` 决策，五级校验后触发 PERMIT/TRAIN→候选→GATE | **PASS**（合成证据 run `syn-qwen-real-r1`：TRAIN→候选→GATE PASS→晋升） |
| 真实证据 fail-closed | `A_SIMULATED`/真实源 + qwen → 零网络规则回落 | **PASS**（`gas-qwen-failclosed-r1`：6/6 `EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`，`qwen_calls=0`，语义摘要与 rule 基线一致） |

真实 Qwen（`Qwen/Qwen3.8-27B`）通过了**结构/证据引用/动作权限/训练预设/预算**五级校验。
第四轮已把真实 Qwen 接入统一 stream 决策入口（`LiveQwenDecisionEngine`），在 **SYNTHETIC_ONLY
合成夹具**上跑通「诊断→Qwen 提案→五级校验→训练许可→候选训练→前向门控→晋升」；真实/模拟数据
（`A_SIMULATED`）证据仍**未获授权外发**，qwen 路径对真实证据一律零网络规则回落。
详见 `docs/qwen-decision-stream.md`。

## 1. 后端与参数（统一配置）

配置：`configs/llm/native_provider.json`（schema `zxe-native-pytrio/1.0`）

| 参数 | 生效值 | 说明 |
|---|---|---|
| `backend` | `native_sdk` | PyTRiO 原生采样 SDK（非 OpenAI 兼容接口） |
| `model_id` | `Qwen/Qwen3.8-27B` | 以 `ServiceClient.get_server_capabilities()` 实际返回为准 |
| `enable_thinking` | `false` | 通过 tokenizer `apply_chat_template(..., enable_thinking=False)` 设置 |
| `max_tokens` | 1024 起 | 按实测输出长度调整；probe 实测 19 tokens、诊断实测 118 tokens |
| `temperature` / `top_p` / `top_k` | 0.0 / 1.0 / -1 | 由 `pytrio.SamplingParams` 传入 |
| `seed` | 0 | 采样随机种子 |
| `timeout_s` | 120 | 另设子进程硬超时 |
| `budget` | `max_calls=3`、`max_total_tokens=8192` | 采样逻辑请求硬上限；模型清单查询不计入 |
| 解释器 | `ZHIXUN_PYTRIO_PYTHON`（本机为 Python 3.14 + pytrio 0.2.9） | 运行时注入，不写死到可移植源码；凭据由 SDK 从 `~/.pytrio` 全局登录或运行时环境加载 |

配置加载时校验：schema/后端/模型 ID/思考开关/max_tokens 范围/temperature/top_p/top_k/seed/超时/预算，
并输出**脱敏生效配置**（不包含任何 key）。`env-check` 在无 `ZHIXUN_LLM_ENABLE_LIVE=1` 时
fail-closed（exit 3，不发起请求）。

## 2. 实现（新增文件）

| 文件 | 作用 |
|---|---|
| `src/zhixun_engine/adapters/llm/pytrio_native.py` | 桥接脚本（在已安装 pytrio 的解释器下运行）：`ServiceClient()` 复用全局登录 → `create_sampling_client(model_id)` → `get_tokenizer().apply_chat_template(enable_thinking=False)` → `ModelInput.from_ints` → `SamplingParams` → `sample().result()` → 结构化 JSON 输出；异常分类（超时/鉴权/不可用/模型不可用/响应非法/降级）。已修复同目录 `pytrio.py` 遮蔽 SDK 的 `sys.path` 问题 |
| `src/zhixun_engine/adapters/llm/native_provider.py` | 引擎侧 Provider：配置校验、解释器注入、子进程调用、预算计数、usage 登记、脱敏审计、提案 JSON 解析（严格 + 截断识别） |
| `src/zhixun_engine/adapters/llm/live_decision.py`（第四轮新增） | `LiveQwenDecisionEngine`：统一 stream 决策入口的真实 Qwen 引擎——授权/开关/就绪/预算守卫（全部先于网络）、≤900 token 聚合证据包、逐类错分/混淆矩阵（回归任务降级为误差摘要）、使用量/调用审计落 run 目录 |
| `scripts/validate_qwen_native.py` | 验证入口：`env-check` / `models` / `probe` / `diagnosis` / `mock-chain` / `all-offline`；真实调用需 `--live` + `ZHIXUN_LLM_ENABLE_LIVE=1` |
| `tests/unit/test_qwen_decision_stream.py`（第四轮新增） | 23 项零网络测试：证据包/授权矩阵/预算/回退/preset fail-closed/合成夹具接线回归 |
| `tests/unit/test_qwen_native.py` | 无网络夹具测试（配置校验/参数传递/截断/超时/预算/脱敏）——注：当前离线测试集中未检出该文件，Provider 相关覆盖以 `scripts/validate_qwen_native.py env-check/mock-chain` 与 `test_qwen_decision_stream.py` 为准 |

## 3. 真实调用证据

| run | 用途 | 采样请求 | Token | 结果 |
|---|---|---:|---:|---|
| `outputs/experiments/d4-qwen/qwen-models-20261112T1335Z/` | 当前账号可用模型清单（控制面） | 0 | 0 | `Qwen/Qwen3.5-4B`、`Qwen/Qwen3.8-27B`，sampling/training 均可用，max_seq_len=65536 |
| `qwen-probe-20261112T1340Z` | 首轮短 JSON probe | 1（失败） | 未知 | `AttributeError: 'APIFuture' object has no attribute 'sequences'`（SDK 返回 future 未阻塞取值）；登记为预算内失败 |
| `qwen-probe-20261112T1345Z` | 短合成 JSON probe | 1 | 78（59+19） | **PASS**：`finish_reason=stop`、完整 JSON、latency 11.4s |
| `qwen-diagnosis-20261112T1350Z` | 完整合成诊断 → 结构化提案 + 五级校验 | 1 | 573（455+118） | **PASS**：`KEEP`，证据 2 条均为白名单子集，latency 10.9s |
| `mock-chain-20261112T143000Z` | Mock 决策链（零网络） | 0 | 0 | **PASS**（4/4 checks）：合法提案 3 次被采纳并走到候选门控（PASS/REJECT/REJECT），训练许可留痕；非法动作 6 次全部 `RULE_FALLBACK`（`ILLEGAL_ACTION_REJECTED`） |
| `outputs/experiments/d5-qwen/syn-qwen-real-r1/`（第四轮） | **统一 stream 入口**：合成证据 → 真实 Qwen 提案 → 五级校验 → PERMIT/TRAIN→候选→GATE→晋升 | 2 | 3135（2892+243） | **PASS**：事件1 `TRAIN`（采纳，候选 `cand-A-1-1` 门控 PASS、晋升 effective=事件3）；事件2 `KEEP`；事件3–5 预算耗尽规则回落。checks 20/20 |
| `outputs/experiments/d5-qwen/gas-qwen-failclosed-r1/` | 真实证据（A_SIMULATED）qwen 路径 fail-closed | **0** | **0** | **PASS**：6/6 `RULE_FALLBACK`/`EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`，语义摘要与 rule 基线一致 |
| `outputs/experiments/d5-qwen/gas-mock-compare-r1/` | 真实聚合证据 Mock 对照（零网络） | 0 | 0 | **PASS**：提案→许可→候选→门控全链路；与 rule 基线差异见 `docs/qwen-decision-stream.md` §4 |
| `outputs/experiments/d5-qwen/bearing-mock-compare-r1/`（第四轮） | B 回归任务 Mock 对照（零网络，证明入口/证据包对回归任务通用） | 0 | 0 | **PASS**：checks 14/14；候选 `cand-B-1-1` 门控 `DEFER(GATE_SUPPORT_INSUFFICIENT)` |
| `outputs/experiments/d5-qwen/engine-qwen-failclosed-r1/`（第四轮） | C 回归任务真实证据 qwen fail-closed | **0** | **0** | **PASS**：checks 20/20；12/12 `RULE_FALLBACK`/`EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED` |

调用登记：每个真实调用 run 目录下 `usage.jsonl` / `decisions/qwen_calls.jsonl` 与
`native_provider_audit.jsonl`（第四轮为 `audit/native_provider_audit.jsonl` + `decisions/qwen_usage.json`）；
凭据从未打印、未写入任何文件、未进入证据。

## 4. 决策链接入

执行器（`harness/live_runner.py`）的决策阶段支持三种来源（`scripts/run_unified_harness.py stream
--decision-policy {rule,mock,qwen}`）：

- `rule`：预注册规则（最终验收运行默认）；
- `mock`：零网络 Mock 提案，用于证明「获准证据 → 提案 → 结构/证据/权限/预算校验 →
  训练许可 → 候选训练 → 前向门控」全链路；
- `qwen`：真实 PyTRiO 提案（`LiveQwenDecisionEngine` → `NativePyTrioProvider.propose`），
  失败/截断/证据越界/非法动作/预算耗尽/授权不满足一律**零网络**规则回退并记录 `reason_code`。

护栏实现：授权守卫基于**运行时事件源身份**（`source.kind`/`driver.source_checks()`，
不信任 `config.evidence_class`）；`LiveStreamRunner._validate_proposal` 五级校验 + 预算检查 +
`preset ∈ config.fit_rule.presets`；`_maybe_train` 对未登记 preset 双层 fail-closed（绝不静默
回退第一个预设）。提案与校验结果写入 `decisions/<event>-proposal.json`、Qwen 证据包/调用记录写入
`decisions/<event>-qwen-proposal.json` / `decisions/qwen_calls.jsonl`，并与 SQLite 账本 `proposals`
表交叉。**Qwen 提案不能直接晋升**，必须走训练许可 → 候选训练 → 独立门控。
详见 `docs/qwen-decision-stream.md`。

## 5. 复现命令

```powershell
cd D:/zhixun-engine
$env:ZHIXUN_PYTRIO_PYTHON = '<已登录 pytrio 的解释器路径>'
$env:PYTHONUTF8 = '1'
# 离线：配置/解释器/桥接就绪（不发请求）
./.venv/Scripts/python.exe -X utf8 scripts/validate_qwen_native.py env-check
# 离线：Mock 决策链（零网络，验证合法提案→训练许可→候选门控 + 非法动作回退）
./.venv/Scripts/python.exe -X utf8 scripts/validate_qwen_native.py mock-chain
# 真实调用（需授权，预算 ≤3 次逻辑请求）：
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
./.venv/Scripts/python.exe -X utf8 scripts/validate_qwen_native.py models --live
./.venv/Scripts/python.exe -X utf8 scripts/validate_qwen_native.py probe --live --max-tokens 1024
./.venv/Scripts/python.exe -X utf8 scripts/validate_qwen_native.py diagnosis --live

# 第四轮：真实 Qwen 接入统一 stream 决策入口（合成证据；需已批准的 ≤2 次预算）
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --config configs/drift/synthetic_qwen_r1.json `
  --out-root outputs/experiments/d5-qwen --experiment-id <run-id> --decision-policy qwen

# 第四轮：真实证据 fail-closed（零网络；不设 ZHIXUN_LLM_ENABLE_LIVE/授权开关）
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --config configs/drift/gas_stream_r1.json `
  --out-root outputs/experiments/d5-qwen --experiment-id <run-id> --decision-policy qwen
```

## 6. 未完成 / 剩余验证

1. **stream 决策入口已接入真实 Qwen（仅合成证据）**：见 `docs/qwen-decision-stream.md`。
   真实项目诊断摘要外发仍未授权，`A_SIMULATED`/真实数据源 qwen 路径默认零网络规则回落
   （`EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`）；真实证据上的 Qwen 决策对照待授权 + 预算补充后补跑。
2. 正式平台 SDK / 评分脚本 / 平台凭据与额度未提供：平台侧 `PLATFORM` 证据、计费与
   正式提交仍未验证。
3. 模型行为：第四轮合成证据下真实 Qwen 事件1选 `TRAIN`（触发完整候选/门控链）、事件2选 `KEEP`
   （等待门控），属于模型行为记录，不能据此声称真实决策质量；真实授权证据上的对照实验仍缺。
4. 第四轮真实调用预算已用满 2/2（3135 Token），之后不再发起真实调用；后续真实调用需单独批准预算。

