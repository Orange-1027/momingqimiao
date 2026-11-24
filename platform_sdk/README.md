# 平台 SDK 入口与离线验收

## 官方 SDK 1.0.4 与平台配额

官方试运行镜像使用 [Dockerfile.r28](Dockerfile.r28) 和官方 SDK **1.0.4**，入口是 `/app/harness.py`，支持 `describe`、`train` 和 `predict`。赛事平台「Harness SDK 与使用文档」页面公布的 SDK 压缩包 SHA-256 为 `7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af`，与已核对的官方 1.0.4 下载包一致。以下资源和排查口径来自平台页面。

| 场景 | CPU | 内存 | 临时磁盘 |
|---|---|---|---|
| 完整试运行 | 优先 16 核（最多 4 个 Pod），满后 8 核（最多 6 个 Pod） | 每个 Pod 32 GiB | 每个 Pod 共 30 GiB，含 `/workspace` 的 22 GiB |
| 正式评测 | 2 核 | 4 GiB | 共 10 GiB |

一场完整试运行可能同时占用训练、预测和评测三个 Pod。两种规格合计的 10 个 Pod 槽位是资源池容量，单场实际分配和并发以平台诊断为准。排查退出码 137 时，同时查看平台的资源和运行诊断。

每轮结束前须通过 `rnd.model()` 或 SDK 传输层获得真实调用回执，并在 `rnd.finish(...)` 中引用本轮实际返回的 `model_call_ids`。保留父模型的轮次也适用。完整试运行如果因空调用列表报 `MODEL_CALL_REQUIRED`，在平台「评测运行」中打开「运行失败」查看修复建议。有可核实的进度时，页面会显示最后上报的数据集和轮次。并行运行时，应分别核对各数据集进度。

## 试运行日志与漂移观测

修复版镜像启用 `CONTEST_OBSERVE_ROUNDS=1`。固定配方照常运行。漂移观测用相邻两轮公开验证投影和已确认的模型继承关系，只记录统计信号，不触发训练、等待、晋升或额外模型请求。

| 日志事件 | 含义 |
|---|---|
| `round_worker_resources` / `round_worker_resources_at_finish` | 容器可见的 CPU 配额、内存上限及可用的内存峰值字段 |
| `round_stage_duration` | 各阶段墙钟和进程 CPU 秒数，含主干训练、辅助拟合、候选上传与宿主评分、Qwen 请求、状态上传、结束确认等 |
| `drift_observation` | 输入、标签和可比模型的性能变化。无可比上一轮时记录证据不足 |
| `prediction_worker_summary` | 预测进程的产物 ID、输出行数、处理耗时和进程存续时间。用平台记录区分候选评分和最终预测 |

事件写入 stderr。候选上传到评分回执是一段合并计时。进程启动前的排队时间以及宿主内部评分细节以平台记录为准。

## 历史 SDK 1.0.2 离线验收

以下本地命令使用仓库默认 `Dockerfile`。它装载首轮源码包固定的 `platform_sdk/sdk` 1.0.2，用于历史离线回归。官方 1.0.4 镜像的构建和验收见 [R28 交付手册](../deploy/R28_TRIAL_DELIVERY.md)。历史候选和回执见[当前交付事实](../docs/current-evidence.md)。本地统一 Harness 的入口仍在 `scripts/run_unified_harness.py`。

在 PowerShell 中从仓库根目录运行。将 `$baseline` 指向三个官方公开基线包的父目录，将 `$experiment` 指向一个新的实验目录。

```powershell
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py -m unittest discover -s tests/unit -p test_platform_round_decision.py -v
docker build --network none --provenance=false --sbom=false --platform linux/amd64 -t zhixun-r11-sdk:p0-offline platform_sdk
& $py platform_sdk/offline_smoke.py --image zhixun-r11-sdk:p0-offline --baseline $baseline --output (Join-Path $experiment 'image-smoke.json')
```

构建使用本地 `zhixun-r11-delivery:local` 基底镜像。SDK 测试可在 `platform_sdk/sdk` 下运行 `python -m unittest tests.test_sdk tests.test_contract_regressions tests.test_transport_regressions -v`。R11 本地镜像模拟使用只读根目录、断网、4 核和 8 GiB。真实宿主限额分别核实。该流程验证逐轮评分、状态保存和完成确认。每项任务首轮使用官方公开投影，其余轮次根据场景复用公开投影或构造公开特征夹具。夹具答案仅用于验证协议行为。

## 官方公开参考校准

`--official-reference` 接收由首轮正式报告提取的逐轮审计 JSON。每项使用第 1 轮的 `public_parent` 和 `public_candidate` 作基准，以三份官方公开包的首轮投影跑一轮本地宿主。父产物与新候选都通过镜像的实际 `predict` 入口逐条输出。标签只由本地评分器读取，预测进程只收特征。候选的全量评分送入 SDK 的候选回执，训练师仍使用确定性 KEEP 回执，以验证评分和完成确认。

```powershell
& $py platform_sdk/offline_smoke.py --baseline $baseline --official-reference $reference --output (Join-Path $experiment 'official-reference-parity.json')
```

输出包括参考来源摘要、有效样本数、父与候选的逐指标差值及 `reference_passed`。每项比较容差取绝对 `5.1e-7` 与相对 `1e-12` 中较大者，适配报告显示精度。评分对不上时仍写出差值并以非零状态退出。校准覆盖可重建的首轮公开投影。多轮晋升、保留、回滚和异常仍由原场景套件覆盖。

### 多轮验收

换版前可以用同一命令加 `--multiround`，在一次本地运行中完成首轮校准和三个任务的多轮回归。

```powershell
& $py platform_sdk/offline_smoke.py --baseline $baseline --official-reference $reference --multiround --output (Join-Path $experiment 'multiround-parity.json')
```

每项首轮在完整官方公开投影上按父和候选实际预测校准。后续使用最多 256 行公开特征构造受控投影，让每轮候选仍走自己声明的镜像预测入口并由宿主算分。受控场景验证连续晋升、合法保留、截断、守卫拒绝、回滚继承、缺分与分数不一致。第 7 轮先注入拒绝 ACK，验证该次晋升和状态不生效，再从已确认的父产物和状态继续同一轮。

`model_fixture` 记录合成模型回执的推理内容是否存在、请求的思考开关和发送的评分键。真实模型参数生效、机器评分字段和第二轮起的官方投影仍以平台证据为准。

## 动作和公开验证

- 每轮经 SDK 调用一次训练师，明确请求 `enable_thinking=False`，输出上限为 `min(256, rnd.max_output_tokens)`。SDK 允许传递 `response_format`，网关转发验证前使用提示限定 JSON 格式。
- 接受单个 `{"action":"KEEP"}`、`{"action":"PROMOTE"}` 或 `{"action":"ROLLBACK"}`，兼容外层空白和完整 Markdown 代码块。异常可见内容、截断和冲突动作触发保留。缺少 SDK 可引用的模型回执号时，由 SDK 报告轮次失败。
- 候选必须通过平台返回的公开验证摘要与同轮本地复算的一致性校验，并通过候选对父模型的配对守卫。数据集 C 同时要求 NASA Score 持平或改善。父模型以 SDK 本轮挂载及检查点摘要为准。
- 回滚目标限当前父模型晋升时的前任，由宿主宣告可恢复且须通过文件摘要、历史谱系和同轮公开验证配对校验。动作由训练师提出，选择随 `round_complete` 提交并等待 `round_ack`。
- `decision.json` 保存计划提交的选择与脱敏诊断。stderr 的 `decision_acknowledged` 在 SDK 收到完成确认后写入。

历史首轮已验收镜像标签为 `zhixun-r11-sdk:1.0.2`。要复现首轮代码，可在独立目录展开归档 `zhixun-engine-r11-sdk-source.zip` 中的 `platform_sdk/`。离线镜像使用单独标签，回退时可直接使用原标签或通过原归档重建。

## 训练前漂移分析

`CONTEST_TRAINING_POLICY=qwen` 启用自建评测中的分析闭环。此模式只读取当轮公开验证投影和宿主上一轮确认的状态。特征侧在归一化参数一致时比较均值和固定分箱的分布距离。标签侧比较类别占比或 RUL 分位数。性能侧按检查点摘要匹配同一模型的前后公开分数，晋升或回滚后优先引用上一轮最终选中产物的分数。分数与分布变化提供实验信号，现场物理原因仍需证据确认。首轮没有可比历史时记录 `INSUFFICIENT_EVIDENCE`。当前阈值用于本地试验。

训练前 Qwen 给出漂移类别、可核验的证据引用、WAIT 与 TRAIN 的比较、动作和简短原因。提示最多提供三轮已确认的实际训练动作和评分，标注为观察记录。有效 WAIT 本轮沿用父模型，只引用这次分析调用。有效 TRAIN 从当前父产物续训一轮，候选经宿主公开评分后，再走原有 KEEP／PROMOTE／ROLLBACK 和确定性守卫。结束记录包含漂移归类及训练原因。分析回执无效时本轮等待，保留父产物。`CONTEST_STRATEGY_THINKING=1` 可单独开启分析调用的思考请求，选模调用继续关闭。两次调用都遵守 SDK 提供的单次授权额度。

从工程根目录构建本地测试镜像并复验。官方宿主对同一轮两次模型调用和无候选结束的实际行为待验证。

```powershell
docker build --network none --pull=false --provenance=false --sbom=false --platform linux/amd64 --build-arg TRAINING_POLICY=qwen -t zhixun-r11-sdk:strategy-local platform_sdk
& $py platform_sdk/offline_smoke.py --image zhixun-r11-sdk:strategy-local --strategy --baseline $baseline --output (Join-Path $experiment 'strategy-smoke.json')
```

## 按需训练（R30 `CONTEST_ON_DEMAND`）

`CONTEST_ON_DEMAND=1` 把 R29 三套实验（A／B 的“已有正常拒绝”、C 的“稳定父模型”）合并成一个开关。开启后每轮先在本轮公开验证投影上复评当前父模型，再决定是否续训；只有**同一组合已由本提交正常训练、门控按实测性能拒绝、且当前父模型表现仍然稳定**时才跳过训练。关闭（未设置／`0`）时行为与 R28 固定训练完全一致。仓库代码默认关闭，R30 候选镜像 [Dockerfile.r30](Dockerfile.r30) 设 `CONTEST_ON_DEMAND=1`。

策略按任务分组，均为纯函数（[on_demand.py](on_demand.py)），输入只有本提交已确认的决策记录和本轮实测证据，不看轮次号：

| 任务 | 规则 | 跳过条件 |
|---|---|---|
| A | `prior_normal_rejection` | 最近一次产生候选的训练来自同一完整父产物（文件与检查点摘要）、同一 FIT 投影、同一验证投影和同一有效配方；该候选被门控按实测性能正常拒绝；其后轮次都是干净的 WAIT；当前父模型的 Macro-F1／Accuracy／六类召回都没有变差，且无漂移信号 |
| B | `prior_normal_rejection` | 同上；配方指纹含 R27 辅助模型是否启用、家族与融合空间，所以“数据相同但换了父模型”或“辅助模型刚启用”都会重新训练 |
| C | `stable_parent` | 上一轮选中的就是当前父模型，训练集与验证集投影、配方都与本轮相同，父模型自身已测指标没有变差，且无漂移信号（复现已验收的 C 稳定父模型策略） |

“正常拒绝”只认实测性能原因（`public_guard_rejected`、`gas_performance_risk`、`regression_performance_risk`、`per_device_degradation` 等并按数据集映射）。`*_evidence_insufficient`、`gate_legality_failed` 不算：证据不足不能证明再训练无用。以下情况一律重新训练：首轮、父模型继承或优化器状态未核验、父产物变化（含刚晋升）、训练集／验证集投影变化（含新增数据）、配方变化、上轮辅助模型未按配方训练、上轮训练中止或异常等待、父模型指标或类别召回退步、出现漂移信号。

WAIT 轮仍是一次完整合法回合：用 `rnd.model` 取本轮模型调用回执（`max_tokens<=32`、`temperature=0`、关闭思考；本地由仓库模拟宿主返回，真实网关回执待平台核验），经 `finish_wait` 保留父产物与状态，并在 `finish` 的 `model_call_ids` 中引用该回执。开关注入到每轮 `round_policy`（`on_demand`／`on_demand_source`），每轮另记 `on_demand_plan` 与 `on_demand_assessment`（动作、原因、参考轮次、父模型与参考指标、配方指纹）。

“保留父模型”不等于“可以继续跳过”。干净 WAIT 必须是本策略自己做出的 WAIT：决策记录 `on_demand.action="WAIT"`、无候选、`experiment.training_action="WAIT"` 且没有 `training_attempt`、父检查点摘要等于当前父产物。训练中止（`TRAIN_ABORTED`）或历史降级等异常回退虽然同样保留父模型，但本轮记为 `previous_round_training_aborted` 或 `previous_round_not_clean_wait` 并重新训练；C 的“上一轮训练并保留父模型”仍属正常回合。

`CONTEST_ON_DEMAND` 只作用于 `CONTEST_TRAINING_POLICY=legacy`、`CONTEST_R25_MODE=fixed`、使用冻结默认臂且本轮没有历史回放的回合；Qwen 分析、R25 `rule`、注入实验臂和 `CONTEST_GAS_HISTORY=state` 都不受影响。

本地十轮验收（A／B／C 各 2 核 4 GiB，与固定训练对照，另跑关闭开关的同一镜像）见 [R30 交付手册](../deploy/R30_ON_DEMAND_DELIVERY.md) 与 [R30 验收记录](../docs/r30-on-demand-admission.md)，命令为 `python deploy/run_r30_acceptance.py --baseline <三个公开包的父目录>`。

## 本轮新增验收命令

默认 Dockerfile 的身份口径见同目录 `DELIVERY.md`。身份清单 `delivery-identity.json` 由 `delivery_identity.py` 生成，不得手改。改版（有意变更 runtime 源文件/官方 SDK 期望）时才运行 `--write`，日常核对只运行 `--check`。

```powershell
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

# 身份清单核对：源码/Dockerfile COPY/官方 SDK pristine/依赖/配置及历史交付来源，漂移退出 1
& $py platform_sdk/delivery_identity.py --check

# 本轮回归测试（入口冻结、COPY 双向覆盖、策略默认值、.gitignore 审查）
& $py -m unittest tests.unit.test_platform_delivery_identity -v

# 镜像构建与验收入口（构建证据另存；清单不记录 image ID）
docker build --network none --provenance=false --sbom=false --platform linux/amd64 -t zhixun-r11-sdk:delivery-local platform_sdk
& $py platform_sdk/offline_smoke.py --image zhixun-r11-sdk:delivery-local --baseline $baseline --output (Join-Path $experiment 'image-smoke.json')
```

构建前保证 `platform_sdk` 的 COPY 目录无手工残留的 `__pycache__`/字节码；现役清单覆盖 40 个 runtime 源文件及 18 个 pristine SDK 文件（R28 新增嵌套家族后端 `aux_family.py`、`r28_bearing_family.py`，R30 新增按需训练策略 `on_demand.py`）。`platform_sdk/.dockerignore` 已排除解释器缓存与主机侧工具（`delivery_identity.py`、`offline_smoke.py` 等），它们不属于 runtime 交付身份。

## 历史第二轮 R6 配方与回放勘误

首轮 445 行 FIT、未开启历史回放的缩减臂在官方公开投影上遭守卫拒绝，结论为 `R6_CURRENT_ROUND_ONLY_REJECTED`。完整历史回放在该次正式语义下未评估，状态为 `R6_FULL_HISTORY_REPLAY_NOT_EVALUATED`。R2B 本地实现按 `public_train_only` 回放历史 train，并使用原生持久化载体。数据使用口径允许所有获准历史数据进入后续训练，包括此前的公开 validation。Batch3–8 开发回放保留为研究证据。当前默认 `CONTEST_GAS_RECIPE=legacy`、`CONTEST_GAS_HISTORY=off`，候选身份与默认预测开关见[当前交付事实](../docs/current-evidence.md)。P0 镜像和原拒绝记录保留作历史回退与负结果证据。
