# 平台 SDK 入口与离线验收

`platform_sdk/` 的原版 SDK 固定为 1.0.2，以首轮源码包为来源。当前本地 R18 候选沿用这一版本；第二次官方试运行曾使用 1.0.4。核对候选、规则与回执请查[当前交付事实](../docs/current-evidence.md)。镜像继续用 `/app/harness.py` 作为入口，由 SDK 处理 `describe`、`train` 和 `predict`。本地统一 Harness 的入口仍在 `scripts/run_unified_harness.py`。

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

## 本轮新增验收命令

唯一正式入口与身份口径见同目录 `DELIVERY.md`；身份清单 `delivery-identity.json` 由 `delivery_identity.py` 生成，不得手改。改版（有意变更 runtime 源文件/官方 SDK 期望）时才运行 `--write`，日常核对只运行 `--check`。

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

构建前保证 `platform_sdk` 的 COPY 目录无手工残留的 `__pycache__`/字节码；现役清单覆盖 39 个 runtime 源文件及 18 个 pristine SDK 文件（R28 新增嵌套家族后端 `aux_family.py`、`r28_bearing_family.py`）。`platform_sdk/.dockerignore` 已排除解释器缓存与主机侧工具（`delivery_identity.py`、`offline_smoke.py` 等），它们不属于 runtime 交付身份。

## 历史第二轮 R6 配方与回放勘误

首轮 445 行 FIT、未开启历史回放的缩减臂在官方公开投影上遭守卫拒绝，结论为 `R6_CURRENT_ROUND_ONLY_REJECTED`。完整历史回放在该次正式语义下未评估，状态为 `R6_FULL_HISTORY_REPLAY_NOT_EVALUATED`。R2B 本地实现按 `public_train_only` 回放历史 train，并使用原生持久化载体。数据使用口径允许所有获准历史数据进入后续训练，包括此前的公开 validation。Batch3–8 开发回放保留为研究证据。当前默认 `CONTEST_GAS_RECIPE=legacy`、`CONTEST_GAS_HISTORY=off`，候选身份与默认预测开关见[当前交付事实](../docs/current-evidence.md)。P0 镜像和原拒绝记录保留作历史回退与负结果证据。
