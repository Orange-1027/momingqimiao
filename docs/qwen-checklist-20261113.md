# Qwen / PyTRiO 部署与联调清单（2026-11-13 可直接执行）

目标：在**取得队长书面授权与平台额度**后，用最少调用完成「凭据注入 → 连通性探测 → 模型 ID 注入校验 →
端到端单轮建议 → 失败回退」验证，并把结果登记为本地证据。
**本清单不包含任何真实凭据、真实模型 ID 或真实 endpoint**；所有值必须现场注入，禁止写入仓库、
脚本、聊天记录、SwanLab 或 SQLite。

> 前置授权检查（必须全部为“是”才继续）：
> 1. 已取得队长/赛题组对 PyTRiO 真实调用的授权（含额度与允许的网关）；
> 2. 已拿到 Q05 批准的精确模型 ID、base URL 与 API Key（或只读 key 文件）；
> 3. 本轮不发生正式提交、不触发正式评测、不把 `PLATFORM` 证据写进任何材料；
> 4. 已确认评测期网络策略：仅 PyTRiO 可达，禁止联网搜索/外部模型 API。

所有命令在仓库 `D:\zhixun-engine` 下、Windows PowerShell 5.1 中执行。
解释器：`$py = "D:\zhixun-engine\.venv\Scripts\python.exe"`（Linux 用对应虚拟环境）。

---

## Step 0. 离线预检（无网络，先做）

```powershell
cd D:\zhixun-engine
$py = "D:\zhixun-engine\.venv\Scripts\python.exe"
& $py -X utf8 scripts\validate_llm_adapter.py --mode validate-configs
```

**通过条件**：exit code = 0；stdout JSON `all_passed = true`（14 项配置契约检查，含
`platform_formal_blocked`、`provider_runtime_injection`、`config_no_credentials`、
`formal_preset_binding`、`task_preset_binding_hash`）。

## Step 1. 离线模拟全链（无网络；证明决策链与故障回退可用）

```powershell
& $py -X utf8 scripts\validate_llm_adapter.py --mode demo-chains --run-id d2-llm-precheck-20261113
$LASTEXITCODE
```

**通过条件**：
- exit code = 0；stdout `all_passed = true`，`checks.total = 34`；
- 运行目录 `outputs\experiments\d2-llm\d2-llm-precheck-20261113\` 存在 `result.json`、`checks.json`、
  `audit\decisions.jsonl`、4 条 `chains\*` 与 `platform\{receipts,validation}.json`；
- `result.json` 中 `evidence_scope.real_llm_calls_performed = false`、`network_used = false`；
  平台回执全部 `MOCK_PLATFORM`，**没有任何 PLATFORM 证据**。

失败时先修配置/代码再继续，不要带病联调真实接口。

## Step 1b. T1 真实证据链回放（无网络；验证决策层消费真实聚合证据）

```powershell
& $py -X utf8 scripts\validate_llm_adapter.py --mode t1-evidence-chains --run-id d2-llm-t1-precheck-20261113
$LASTEXITCODE
```

**通过条件**：exit code = 0；`all_passed = true`（29 项检查）；`result.json` 中
`evidence_scope.decision_inputs = "A_SIMULATED"`、`network_used = false`、
`real_llm_calls_performed = false`；3 条链均存在，`decision_bindings` 为 7 条且每条含
`t1_run_id / trigger_evidence_id / gate_evidence_id / gate_evaluation_id`；
`t1_evidence/manifest.json` 与 `registry.json` 记录 T1 输入哈希与聚合证据；
`t1-chain-2` 的门控 Δmacro_f1 > 0.15 且失败条件含 `delta_recall_class1`；
`t1-chain-3` 的 `candidates_remaining` 全为 0 且 trigger code 依次为
`BUDGET_EXHAUSTED / BUDGET_EXHAUSTED / NO_FUTURE_SCORING_EVENT`。
该模式只读 T1 已有运行证据（缺省自动发现最新 `d1-mlp-e0e2/gas-mlp-e0e2-*`，
也可用 `--t1-run-dir` 指定），不训练、不发请求、不覆盖旧 run。

## Step 1c. 11-13 真实请求预算上限（硬约束）

**2026-11-13 当天真实 PyTRiO 请求总预算：硬上限 ≤ 3 次逻辑请求；计划内只使用 2 次
（1 probe + 1 live-decision），真实请求失败回退 0 次**（回退验证一律用 Step 6.2 本地注入，不消耗真实请求）：

| 用途 | 逻辑请求预算 | 说明 |
|---|---|---|
| Step 4 连通性探测 `probe-pytrio` | 1 | 一次最小请求（≤8 输出 Token） |
| Step 5 端到端单轮 `live-decision` | 1 | 一次有效策略提案请求 |
| 真实请求失败回退 | **0** | 回退用 Step 6.2（`127.0.0.1:9` 本地注入），不消耗真实请求 |
| 应急复查（仅限 lead 明确批准的例外） | ≤1 | 默认不使用；不得为“多试几次”消耗 |
| **合计硬上限** | **≤3** | 超限即视为违反本轮预算，停止联调并报告 lead |

**计数口径**：
- 每条命令的 provider 审计里记录 `calls`/`retries`；`PYTRIO_MAX_RETRIES=1` 时一次逻辑请求最多
  2 次 HTTP 尝试，**实际 HTTP 尝试数也要登记**，但预算按“逻辑请求”计，不得因为重试而扩大逻辑次数。
- `--mode probe-pytrio`/`live-decision` 被 BLOCKED（exit 3）时**没有发出请求**，不计入预算；
- Step 6.2 的本地失败注入（`127.0.0.1:9`）请求不出本机、不消耗平台额度，登记为“本地尝试”但不计入
  真实请求预算；
- 每次真实请求后立刻在 Step 7 登记调用计数与 Token；预算用尽即停止，不做“最后一次尝试”。

**通过条件**：当天计划内真实逻辑请求 = 2（1 probe + 1 live-decision）、真实请求失败回退 = 0、
总真实逻辑请求 ≤3（应急复查默认 0 且需 lead 明确批准），并逐笔登记完整（时间、用途、HTTP 尝试数、
Token/usage、结果与错误码）；超限或漏记视为失败。

## Step 2. 凭据与模型 ID 注入（只在当前 PowerShell 会话生效）

> 不要把值粘进脚本或提交到 Git；不要在本仓库创建 `.env`。

```powershell
# 2.1 授权开关（必须显式开启，默认 fail-closed）
$env:ZHIXUN_LLM_ENABLE_LIVE = "1"

# 2.2 网关与模型（值由队长按 Q05 提供，示例为占位符，不要原样使用）
$env:PYTRIO_BASE_URL           = "<批准 base URL，含 /v1 等路径前缀>"
$env:PYTRIO_MODEL_ID           = "<批准模型 ID>"
$env:PYTRIO_APPROVED_ENDPOINTS = "<批准 base URL，逗号分隔多个>"
$env:PYTRIO_APPROVED_MODELS    = "<批准模型 ID，逗号分隔>"

# 2.3 凭据（二选一）
$env:PYTRIO_API_KEY            = "<现场粘贴，完成后清空；不要回显>"
# 或使用只读 key 文件（推荐）：
# $env:PYTRIO_SECRET_FILE      = "<本机只读密钥文件路径，UTF-8 单行>"

# 2.4 可控参数（默认值即可；联调失败排查时再调）
$env:PYTRIO_TIMEOUT_S          = "20"
$env:PYTRIO_MAX_RETRIES        = "1"
$env:PYTRIO_MAX_OUTPUT_TOKENS  = "150"
```

**禁止**：`echo $env:PYTRIO_API_KEY`、把 Key 写进命令行参数、截图 Key 区域、把 Key 存进仓库文件。

## Step 3. 注入自检（脱敏；不发起请求）

```powershell
$out = & $py -X utf8 scripts\validate_llm_adapter.py --mode env-check | ConvertFrom-Json
$code = $LASTEXITCODE
$code
$out.env | ConvertTo-Json -Depth 5
```

**通过条件**：`$code = 0` 且 `$out.env.ready = true`，同时：
- `live_enabled = true`；
- `api_key_present = true`（只显示布尔）；
- `endpoint_approved = true`、`model_approved = true`；
- `approved_endpoints_count >= 1`、`approved_models_count >= 1`；
- `endpoint_masked` 与 `model_id` 与 Q05 批准值一致（**模型 ID 可显示，凭据不显示**）。

不通过时：不要绕过；检查注入变量名与批准清单是否一致（endpoint 需规范化尾部斜杠后完全匹配）。

## Step 4. 连通性探测（1 次真实请求，≤8 输出 Token；消耗极小额度）

```powershell
$out = & $py -X utf8 scripts\validate_llm_adapter.py --mode probe-pytrio | ConvertFrom-Json
$out | ConvertTo-Json -Depth 5
$LASTEXITCODE
```

**通过条件**：exit code = 0；`$out.ok = true`；`$out.probe.http_status = 200`；
`$out.probe.latency_ms` 有数值；`$out.probe.response_body_sha256` 记录（不保存完整响应正文）；
`$out.probe.model_id` 与注入值一致。
失败：`$out.probe.error.code` ∈ `{PROVIDER_TIMEOUT, PROVIDER_UNAVAILABLE, PROVIDER_AUTH_FAILED, PROVIDER_RATE_LIMITED, PROVIDER_RESPONSE_INVALID}`
→ 按错误码排查（鉴权/网络/网关/模型），**不要重复轰炸**；本次探针已消耗的调用要登记。

## Step 5. 端到端单轮真实建议（1 次真实请求；不训练、不发布）

```powershell
& $py -X utf8 scripts\validate_llm_adapter.py --mode live-decision --run-id d2-llm-live-20261113-01
$LASTEXITCODE
```

产物：`outputs\experiments\d2-llm\d2-llm-live-20261113-01\live\{decision_record.json,evidence_pack.json,decisions.jsonl}`。

**通过条件**：exit code = 0；stdout `ok = true`；`status` ∈ `{LIVE_DECISION, LIVE_DECISION_DEGRADED}`；
`live\decision_record.json`：
- `validation.structure.ok = true`（模型输出通过严格 schema）；或
  `reason_code` ∈ `{PROVIDER_TIMEOUT, PROVIDER_DEGRADED}` 且 `execution.final_action = "KEEP"`（降级接通也算链路可用，但必须如实记录）；
- `execution.final_action` ∈ `{KEEP, VALIDATED_NOT_EXECUTED}`（本轮没有 executor，不训练/不发布）；
- `provider.route = "PYTRIO"`、`provider.model_id` 与注入值一致、`provider.usage` 已记录
  （缺失时 `USAGE_UNKNOWN`，不得当 0）；
- `live\evidence_pack.json` 中无 `labels`/`per_sample`/`gate_labels` 等字段。

若模型输出被语义/权限拒绝（`reason_code` 为 `ILLEGAL_ACTION_REJECTED` 等）且最终 KEEP：
链路可用但**记录为模型行为问题**，不得改配置放宽校验来“通过”。

## Step 6. 失败回退验证

### 6.1 离线可复现（必做）

```powershell
& $py -X utf8 scripts\validate_llm_adapter.py --mode fault-injection --run-id d2-llm-fault-20261113
$LASTEXITCODE
```

**通过条件**：exit code = 0；`all_passed = true`（31 项检查）；`chain-b-fault-degrade` 覆盖
超时/非法 JSON 修复失败/未登记预设/Provider 不可用，全部回落规则 KEEP；`chain-c-budget-exhausted`
验证调用预算耗尽时 Provider 实际调用次数为 2（第 3 轮未调用）。

### 6.2 真实调用失败回退（网络失败注入，不产生外部调用；推荐）

用本机不可达端口作为“批准 endpoint”，验证 Provider 不可用时的降级与审计（数据不出本机）：

```powershell
# 保存现场（用于恢复）
$saved = @{
  url = $env:PYTRIO_BASE_URL
  approved = $env:PYTRIO_APPROVED_ENDPOINTS
  insecure = $env:PYTRIO_ALLOW_INSECURE_LOCALHOST
  timeout = $env:PYTRIO_TIMEOUT_S
}
# 覆盖为本地不可达地址（不产生任何外部网络请求）
$env:PYTRIO_BASE_URL           = "http://127.0.0.1:9/v1"
$env:PYTRIO_APPROVED_ENDPOINTS = "http://127.0.0.1:9/v1"
$env:PYTRIO_ALLOW_INSECURE_LOCALHOST = "1"
$env:PYTRIO_TIMEOUT_S          = "2"

& $py -X utf8 scripts\validate_llm_adapter.py --mode live-decision --run-id d2-llm-live-fallback-20261113
$code = $LASTEXITCODE

$rec = Get-Content outputs\experiments\d2-llm\d2-llm-live-fallback-20261113\live\decision_record.json -Raw | ConvertFrom-Json
$code
$rec.reason_code
$rec.execution.final_action
$rec.model_proposal

# 恢复现场
$env:PYTRIO_BASE_URL = $saved.url
$env:PYTRIO_APPROVED_ENDPOINTS = $saved.approved
$env:PYTRIO_ALLOW_INSECURE_LOCALHOST = $saved.insecure
$env:PYTRIO_TIMEOUT_S = $saved.timeout
```

**通过条件**：exit code = 0，stdout `status = LIVE_DECISION_DEGRADED`；`reason_code = PROVIDER_DEGRADED`；
`execution.final_action = "KEEP"`；`model_proposal = null`；`audit\decisions.jsonl` 有 1 条记录且含
`record_sha256`；未训练、未发布、未产生 PLATFORM 证据。**该步骤不消耗平台额度（请求未离开本机）。**

### 6.3 配置 fail-closed（无需网络）

```powershell
# 在一个新会话里不注入任何 PYTRIO_*，应被拒绝且不发请求
$env:ZHIXUN_LLM_ENABLE_LIVE = "0"
& $py -X utf8 scripts\validate_llm_adapter.py --mode env-check   # 期望 exit 3
& $py -X utf8 scripts\validate_llm_adapter.py --mode probe-pytrio # 期望 exit 3 且 status=BLOCKED
```

**通过条件**：两条命令均为 exit code 3，`probe-pytrio` 输出 `status = BLOCKED`，无网络请求。

## Step 7. 结果登记（本地，不写云端）

每个真实调用 run 登记以下内容到团队本轮交接（T5 证据索引可引用）：

| 项 | 内容 |
|---|---|
| run_id | `d2-llm-live-20261113-01` / `d2-llm-live-fallback-20261113` |
| 命令与参数 | 记录命令（不含凭据）与注入变量名，不记录值 |
| 结果 | `live\decision_record.json` 的 `status`、`reason_code`、`provider.usage`、`evidence.sha256` |
| 证据类别 | `PLATFORM_LLM`（LLM 路由真实，上下文为合成检查）→ 不是平台评测成绩，不得当作 `PLATFORM` |
| 成本 | 调用次数、Token（实测/估算分开）、发现的限流/错误码 |

**本轮禁止**：把上述记录同步到 SwanLab 云端或写成正式实验记录（需获准通道与授权，见 T5/成员 A 流程）。

## Step 8. 会话清理

```powershell
Remove-Item Env:ZHIXUN_LLM_ENABLE_LIVE -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_BASE_URL -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_MODEL_ID -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_APPROVED_ENDPOINTS -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_APPROVED_MODELS -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_SECRET_FILE -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_TIMEOUT_S -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_MAX_RETRIES -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_MAX_OUTPUT_TOKENS -ErrorAction SilentlyContinue
Remove-Item Env:PYTRIO_ALLOW_INSECURE_LOCALHOST -ErrorAction SilentlyContinue
```

若 Key 曾在终端/截图/日志中出现：立即联系队长轮换，并在本轮记录中登记“已轮换、未外传”。

---

## 验收矩阵

| # | 能力 | 命令 | 通过条件 | 证据 | 本轮状态（2026-11-12） |
|---|---|---|---|---|---|
| 1 | 配置契约（含 T1 预设绑定哈希复算） | `--mode validate-configs` | exit 0；all_passed=true（14 项） | stdout | 已通过（离线） |
| 2 | 离线决策链/故障回退 | `--mode demo-chains` / `--mode fault-injection` | exit 0；checks 全通过（34/31）；4 链/故障链 | `outputs/experiments/d2-llm/<run>/` | 已通过（离线） |
| 2b | T1 真实聚合证据链 | `--mode t1-evidence-chains` | exit 0；all_passed=true（29 项）；3 链/7 绑定；A_SIMULATED 输入 | `t1_evidence/` + `chains/` | 已通过（离线） |
| 3 | 凭据注入方式 | Step 2 + `--mode env-check` | ready=true，密钥不回显 | 脱敏 stdout | 待授权后执行 |
| 4 | 连通性探测 | `--mode probe-pytrio` | ok=true，HTTP 200，记录延迟/摘要；逻辑请求 1 次 | stdout（不保存正文） | 待授权后执行 |
| 5 | 模型 ID 注入校验 | Step 3 env-check 字段 | model_approved=true 且 model_id 与 Q05 一致 | 脱敏 stdout | 待授权后执行 |
| 6 | 端到端单轮建议 | `--mode live-decision` | ok=true；结构校验通过或降级记录；不训练/不发布；逻辑请求 1 次 | `live/decision_record.json` | 待授权后执行 |
| 7 | 真实失败回退 | Step 6.2（本地不可达注入，零外部请求） | exit 0；status=LIVE_DECISION_DEGRADED；reason=PROVIDER_DEGRADED；final_action=KEEP | `live/decision_record.json` + audit JSONL | 待授权后执行 |
| 8 | 配置 fail-closed | Step 6.3 | exit 3；status=BLOCKED；无请求 | stdout | 已通过（离线） |
| 9 | 真实请求预算 | Step 1c + Step 7 计数登记 | 计划内 2 次（1 probe + 1 live-decision）、回退 0 次、硬上限 ≤3 且逐笔登记 | 登记表/审计 | 本日为 0（未授权） |

## 未完成项 / 需 lead 决策

1. **Q05 精确模型 ID、base URL、额度与限流**：需队长提供；未提供前联调只能停在第 2 项。
2. **是否允许真实调用**：本清单所有真实调用步骤都需明确授权；先用 6.2 的本地失败注入验证回退（0 真实请求），
   再做 4/6 各 1 次最小调用；**当天计划内真实逻辑请求 = 2（1 probe + 1 live-decision）、真实回退 0 次、
   硬上限 ≤3**（Step 1c），用尽即停止并上报。
3. **模型选型**：正式规则为 PyTRiO Qwen3.8-27B 或 PyTRiO 训练模型；4B 仅会议口径，是否使用需书面确认。
4. **记录同步**：评测期是否允许 SwanLab 云端同步（Q08）未确认；本轮及联调期一律本地记录，不写云端。
5. **平台 SDK 契约（Q02/Q07 等）**：仍缺官方文档，不在 11-13 硬性目标内；取得后再执行
   `docs/platform-contract.md §6` 的解锁清单。
6. **菜单已绑定 T1 预注册预设**（`menu_version=2`，`task_registered`，源配置哈希每次复算）；
   但 T1 运行是规则策略执行、未经菜单调用，不得据此声称 Qwen/菜单已在真实运行中使用。
