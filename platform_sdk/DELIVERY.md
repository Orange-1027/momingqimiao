# 平台交付身份与四条执行链

本文件记录默认 Dockerfile 的 SDK 1.0.2 历史兼容链及其身份清单。官方 SDK 1.0.4 的交付流程见 [R28 交付手册](../deploy/R28_TRIAL_DELIVERY.md)，完整试运行、正式评测的资源配额及失败排查见 [SDK 接入说明](README.md)。历史部署与平台回执见[当前交付事实](../docs/current-evidence.md)。`delivery-identity.json` 记录默认 Dockerfile 构建源码的固定摘要，历史镜像 ID 和 tar 摘要见[构建记录](../deploy/candidate-build.json)。

## 1. 四条链

### 1.1 历史交付入口（SDK 1.0.2）

宿主 Workspace v2 调用 `python3 /app/harness.py <describe|train|predict>`；镜像 `ENTRYPOINT ["python3", "/app/harness.py"]`，默认 `CMD ["describe"]`。完整调用链：

`/app/harness.py`（官方 SDK `sdk/template/harness.py` 原样拷贝）→ `contest_harness.cli.main`（官方 SDK 1.0.2，未改动）→ `CONTEST_SUBMISSION` 指定的提交模块（默认 `contest_submission`，镜像 `ENV CONTEST_SUBMISSION=contest_submission`）→ `Round` / JSONL 协议 `contest.harness.workspace.v2` → `finish` 与宿主 `round_ack`。

- `describe` 返回 `protocol` / `sdk` / `sdk_version` / `tasks(classification, regression)`。
- `train` 由 SDK `Round.start` 读取宿主轮次；提交模块输出候选或 WAIT，结束必须调用 `rnd.finish(...)`。
- `predict` 走 SDK `serve_predictions`，按 `PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]` 以独立进程运行。
- 官方任务接口不变：三命令、JSONL、Round/样本接口、官方 SDK 1.0.2 均未改（18 个官方 SDK 文件的 sha256 已固定为 pristine 期望值）。

### 1.2 本地研究链（不是交付入口）

`src/zhixun_engine/**` + `scripts/run_unified_harness.py`：延迟反馈、前向影子门控、预算/配方、SwanLab/SQLite 等研究闭环。它不进入 `platform_sdk` 的 SDK 适配层构建上下文。R11 基座另含本地 Harness；正式运行证据来自 §1.1 的入口和对应宿主回执。

### 1.3 历史实验链（只读）

`outputs/experiments/**` 等历史归档只读：不是当前镜像状态证明。首轮源码包 tar SHA `3ab36da4…`、P0 镜像 ID `e13f568b…`、当时 R11 策略镜像 ID `5231cbb2…` 是三个不同状态，不可互换。历史 R6 等元数据目录/配置出现过身份不一致（固定目录是初始副本、嵌套摘要未刷新），只能作为历史证据引用，不能用于当前镜像的打包/回滚身份。

### 1.4 历史兼容镜像构建

构建上下文 `platform_sdk/`，定义文件 `platform_sdk/Dockerfile`：

- `ARG BASE_IMAGE=zhixun-r11-delivery:local`（`FROM ${BASE_IMAGE}`）；依赖由该 base image 提供（其构建输入为 `requirements.lock.txt` 的 main 环境口径与 `deploy/delivery/Dockerfile`）。
- 当前 R30 runtime 源文件共 **40** 个（R25 起 33→35，R27 起 35→37，R28 新增 `aux_family.py` 与 `r28_bearing_family.py`，R30 新增 `on_demand.py`），逐文件 SHA-256 见清单 `source_files`。官方 SDK 1.0.2 按原离线方式安装。
- 构建上下文过滤：`platform_sdk/.dockerignore` 只排除 `__pycache__`/字节码、主机侧工具（`delivery_identity.py`、`offline_smoke.py` 等）与密钥；这些都不是 runtime 文件，不在 `source_files` 清单内。
- 构建命令模板：`docker build --network none --provenance=false --sbom=false --platform linux/amd64 -t <local-tag> platform_sdk`。
- **清单不记录 image ID**：docker tag 是可变量，image ID / `docker save` tar digest 由实际构建后的证据记录；不得用 tag 或 tar 摘要冒充源码/镜像身份。

## 2. 策略开关与默认值（源码与镜像一致）

| 开关 | 默认 | 允许值 | 源码读取位置（清单 `read_at`） | 镜像绑定 |
|---|---|---|---|---|
| `CONTEST_TRAINING_POLICY` | `legacy` | `legacy` / `qwen` | `platform_sdk/contest_submission.py:round_policy` | `ARG TRAINING_POLICY=legacy` → `ENV CONTEST_TRAINING_POLICY=${TRAINING_POLICY}` |
| `CONTEST_STRATEGY_THINKING` | `0`（不请求；`default_requested=false`） | `0` / `1` | `platform_sdk/training_strategy.py:strategy_thinking` | 镜像未固定该 ENV，沿用源码默认 |
| `CONTEST_GAS_RECIPE` | `legacy` | `legacy` / `r6_boundary_hard` / `r6_boundary_hard_nocalib` | `platform_sdk/contest_submission.py:gas_recipe_switch` | 镜像未固定该 ENV，沿用源码默认（仅数据集 A 生效） |
| `CONTEST_GAS_HISTORY` | `off` | `off` / `state` | `platform_sdk/contest_submission.py:history_switch` | 镜像未固定该 ENV，沿用源码默认（仅数据集 A 生效） |
| `CONTEST_GAS_HISTORY_PROJECTION` | 未指定 | `cumulative` / `incremental` | 选择 `state` 时由正式入口读取 | 指定值须与组织方确认的宿主模式一致 |
| `DECISION_TOKEN_LIMIT` | `256` | 常量 | `platform_sdk/contest_submission.py:DECISION_TOKEN_LIMIT` | 单轮请求 `min(256, rnd.max_output_tokens)` |

R4 的 `state` 路径按宿主 `start.run_id`、数据集、上轮次与投影模式绑定历史池。每次 `finish` 携带 `configuration.history_commit`。后续轮只从宿主 `history()` 的已完成检查点记录接受该字段，并要求记录的 `selected_artifact_id` 与承诺一致。候选和 state 声明规范池及 `gas_history/fit-ids.json`，后者保留已获准的别名 ID 摘要。恢复要求模型 ID、checkpoint SHA、Adam SHA、steps、池指纹和 ID 摘要全部匹配。SDK 公开接口只保证 history 记录有 ID，真实宿主能否回显这份承诺仍需确认。

完整池按有效行的首次获准顺序消费一次。重复行去重，内容冲突、裁剪、历史未确认或校验失败记录 `DEGRADED` 并中止该轮，保持原父，跳过 FIT 和候选选择。完整池经 KEEP 或 WAIT 仍可提交，ROLLBACK 单独回退模型身份。legacy 的默认开关保持 `off`。

- `legacy`（默认）：每轮固定小步续训 + 当轮公开验证配对守卫 + KEEP/PROMOTE/ROLLBACK。R18 默认仍采用 legacy 训练策略，预测侧另有 B 校准和 aux 开关。
- `qwen`（可选）：训练前先做公开证据漂移诊断，可 WAIT 不训练；评分后的动作调用始终 `enable_thinking=False`。
- `r6_boundary_hard`（可选，第二轮迁移）：气体 R6 研究的合法子集迁移到正式训练/预测入口，冻结配置在 `baselines/configs/A.json:training_recipes`；`r6_boundary_hard_nocalib` 是只含训练机制、不含先验校准的消融臂。B/C 数据集即使设置了该开关也继续走 legacy（记录 `recipe_registered_for_dataset_A_only`）。

### 2.1 气体 R6 配方迁移（第二轮，默认关闭）

第二轮把研究 R6（boundary-hard）中**能在正式合同内合法复现**的机制迁移进 `baselines/train.py` / `baselines/model.py`，不新建 runtime 文件、不替换默认基线：

- 已迁移：当前父模型对**本轮获准 FIT 池**的 margin 难例权重 + 冻结 class46 类配额同总样本数重采样；inverse-sqrt 类权重；label smoothing 0.05；冻结训练预算（5 epochs / lr 3e-3 / batch 128 / seed 42）；由**本轮 FIT 标签**先验 + 冻结常数生成的先验校准（`p'_c ∝ p_c b_c`），该校准写入 checkpoint 元数据并只由正式 `predict` 入口应用。
- **历史回放（R2B 勘误）**。首轮真实记录显示当前阶段公开投影会变化，A train 从 445 行增至约 3,073–3,200 行。曾获准的历史 train 可以按数据资格、身份和容量条件持久化。SDK 公开的历史检查点记录与原始训练样本是不同接口；提交模块通过 `/state`、父产物 `code_paths` 或 `restore_artifact` 管理材料。R2B 已实现 `CONTEST_GAS_HISTORY=state`，默认 off。64 文件/64 MiB 属当前 1.0.2 接口和旧公告口径，真实宿主 `rnd.limits` 待核。
- 开关默认 `legacy` / `off`；新配方与历史回放的数值与研究工作线程逐项等价测试见 R2B 报告与 `tests/unit/test_platform_gas_recipe.py`、`tests/unit/test_platform_gas_history.py`。回退只需不设置开关（源码回退锚点为第一轮 P0 快照）。
- **第二轮判定（R2B 修订范围）**：`R6_CURRENT_ROUND_ONLY_REJECTED`——仅第 1 轮 445 行 FIT、无历史回放的缩减配方在公开验证投影上 S1/S2 = 0.708668/0.684734，低于 legacy 0.715074 与同预算对照 0.725782，正式 `public_gate`/`candidate_guard` 原样拒绝（负结果与原始机器证据保留）；`R6_FULL_HISTORY_REPLAY_NOT_EVALUATED`——含跨轮历史回放的完整 R6 未在正式语义下评估，R2B 已用 Batch3–8 做工程等价与前向时序重放（DEV_REPLAY，非独立证据）。现役默认配置仍为 `legacy` 和 history `off`。P0 `sha256:13fbf76c…` 为当期历史基线，当前本地候选身份见[构建记录](../deploy/candidate-build.json)。
- 校准继承语义：先验校准写入 checkpoint 元数据，是模型产物的一部分；legacy 续训若从一个带校准的父模型出发会沿用该父的预测合同（当时缩减 R6 臂被守卫拒绝，未获得晋升证据）。recipe 分支则在训练结束时显式写入/清除候选自身的校准块。
- 策略 smoke 的 `thinking_requested=true` 是显式传 `CONTEST_STRATEGY_THINKING=1` 的验收模式，不等于本默认，也不等于 Gateway 实际生效参数。若 T2 调整符号名，`read_at` 随 `--write` 自动更新，以 JSON 为准。

### 2.2 历史 FIT 回放（R2B，默认关闭，`CONTEST_GAS_HISTORY=state`）

- **合法性与接口**。按队内最新确认，所有已获准使用的历史数据均可用于后续训练，包括先前公开的 validation。样本转入训练后，后续独立评分应使用未参与该模型拟合的样本。隐藏、未来未释放标签和仅获本地研究资格的数据不得进入正式 FIT、拟合校准或回放。`/state` 是跨轮状态载体，真实宿主回传与容量仍需核验。
- **R2B 实现范围**。当前 `CONTEST_GAS_HISTORY=state` 只有 `scope=public_train_only` 路径，回放历轮平台下发的 `/data/train.jsonl`。历史 validation 进入后续 FIT 需要扩展数据角色和回放实现。样本首次出现轮次记为 `source_round`，只有 `source_round <= 当前轮` 才可回放（资格/前沿校验）。
- **持久化**：合并池以 `gas_history/{pool.npz,manifest.json}` 写入 `/workspace` 的 state 工作区并在结束时 `rnd.save_state`；同一轮另复制到候选目录并以 `code_paths` 声明，供下一轮 `/previous` 父产物回退读取；`restore_artifact` 可作更早产物的最后回退。加载时校验 manifest/npz sha、行数、类计数、逐行内容摘要；损坏/缺失 → 空池 + 显式 `fallback_reason`（不伪造成功）。
- **池顺序（canonical，`history_pool_order_then_new_current_rows_in_file_order`）**：前序池保持原有顺序在前，本轮只有去重后幸存的**新行**按 `/data/train` 文件顺序追加；第 N 轮池 = `[初始化行..., event1..., ..., eventN...]`，与冻结研究前沿顺序一致（边界难例重采样依赖拟合池顺序/RNG/索引）。同 id 同内容跳过；同 id 不同内容保守保留历史行并记 `conflict`；不同 id 同内容跳过；不因重发而改写已有行的 `source_round`。
- **去重与容量**：先 sample id 再行内容 sha256 去重；冻结容量 `max_samples=8000`、`per_class_cap=3000`、`max_state_bytes=16MiB`、salt 冻结；**caps 是本 SDK 的安全上限、不是研究语义**（R2B 前沿池 2935/3096/5593 行、最大类 1492、5593 行 npz ≈5.5MB，均不被裁剪；旧 400 会误裁）。序列化后字节数超限时按确定性顺序裁剪。SDK 接口硬上限 64 文件/64MiB/次；宿主 `rnd.limits` 真实值 **UNKNOWN**。
- **关键未验证合同 C1**：后续轮 `/data` 是“累计重发（含历史行）”还是“仅当前阶段增量”。累计→当轮数据即含历史，state 只做去重/审计；增量→必须靠上述持久化。两种假设下本实现均安全（去重保证不重复计入），但**真实宿主行为需一次运行判定**（不读隐藏测试）。

## 3. 身份种类（不可互换）

| 种类 | 作用域 | 清单位置 | 说明 |
|---|---|---|---|
| `source_sha256` | 进入镜像的 runtime 源文件 | `source_files` | 按文件字节重算；改一个字节 → `--check` drift |
| `sdk_pristine` | 官方 SDK 1.0.2（18 个文件） | `sdk_pristine.files` | 期望值从首轮送测源码 zip 计算；`--check` 证明官方 SDK 未被改动 |
| `dependency_lock` | `requirements.lock.txt`、`sdk/pyproject.toml` | `dependency` | 只记依赖声明身份，不复制整份依赖 |
| `config_sha256` | `platform_sdk/baselines/configs/{A,B,C}.json` | `config_files` | sha256 + profile/task/target_unit |
| `image_id` | 实际构建出的镜像 | 不在清单内（只记构建入口与 base tag） | image ID ≠ docker tag ≠ tar digest，由构建证据记录，不伪造 |
| `checkpoint_sha256` | 运行时 `checkpoint.npz` | 不在清单内 | 由 SDK 轮次校验；与源码/镜像身份不可互换（跨 OS ZIP `create_system` 元数据差异需固定） |
| `recipe_sha256` | 冻结气体配方对象（仅 A，第二轮） | `platform_sdk/baselines/configs/A.json:training_recipes`（清单 `config_files` 的 A.json sha256 覆盖） | 规范化 JSON 的 sha256；训练报告/decision 记录 `recipe_id`、budget、mechanisms、`calibration_boost_sha256`、`fit_ids_sha256`。legacy 路径不产生这些字段 |
| `history_pool_sha256` | 历史 FIT 池（仅 A，R2B，开关 `CONTEST_GAS_HISTORY=state`） | 运行时产物：state/候选目录 `gas_history/{pool.npz,manifest.json}` | `manifest` 固定 `npz_sha256`、`pool_fingerprint`、逐行内容摘要、资格与去重统计；训练报告/decision 记录 `pool_source`、`manifest_sha256`、`merged_ids_sha256`。开关为 off 时不产生这些字段 |

核对命令：

```powershell
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
$env:PYTHONUTF8 = '1'; $env:PYTHONDONTWRITEBYTECODE = '1'
& $py platform_sdk/delivery_identity.py --check      # 0=一致 1=drift 2=无法核对
& $py platform_sdk/delivery_identity.py --write      # 仅有意改版时运行（命令行输出重算后的身份）
& $py platform_sdk/delivery_identity.py --json (Join-Path $env:TEMP 'delivery-identity.recomputed.json')
& $py -m unittest tests.unit.test_platform_delivery_identity -v
```

`--check` 同时校验：清单与工作区重算一致、Dockerfile COPY 与 `source_files` 双向覆盖、COPY 不含 data/outputs/密钥、官方 SDK 与 pristine 一致、清单不含时间戳/主机绝对路径/被排除路径。可报告的来源、COPY 或 SDK 漂移退出 1。缺失清单等无法核对的情况由命令报告具体错误；可用退出值见命令说明。

## 4. 本地验收命令（不联网、不改历史）

```powershell
# 1) 身份清单与单元测试（先通过）
& $py platform_sdk/delivery_identity.py --check
& $py -m unittest tests.unit.test_platform_delivery_identity -v

# 2) 构建离线镜像（本机验证；正式构建证据另行记录）
docker build --network none --provenance=false --sbom=false --platform linux/amd64 -t zhixun-r11-sdk:delivery-local platform_sdk

# 3) 镜像验收（legacy 默认 / qwen 策略镜像各一条；$baseline、$experiment 见 README）
& $py platform_sdk/offline_smoke.py --image zhixun-r11-sdk:delivery-local --baseline $baseline --output (Join-Path $experiment 'image-smoke.json')
& $py platform_sdk/offline_smoke.py --image zhixun-r11-sdk:strategy-local --strategy --baseline $baseline --output (Join-Path $experiment 'strategy-smoke.json')

# 4) 第二轮：可选气体R6配方的镜像级验收（默认关闭；负结果仍可复现）
& $py platform_sdk/offline_recipe_check.py --baseline $baseline --image <r2-image-tag> --output (Join-Path $experiment 'recipe-image-check.json')

# 5) R2B：历史 FIT 回放的镜像级验收（默认关闭；官方公开数据分轮切分，不读隐藏/batch9-10）
& $py platform_sdk/offline_history_check.py --baseline $baseline --image <r2b-image-tag> --output (Join-Path $experiment 'history-image-check.json')
```

构建前请保证 COPY 目录无手工残留的 `__pycache__`/字节码；`platform_sdk/.dockerignore` 已排除解释器缓存与主机侧工具，当前清单固定 39 个 runtime 源文件的身份，不把解释器缓存当源码。

## 5. 当前候选的真实宿主待验证项

第二次官方试运行已有回执。下列条目需要当前候选的宿主证据，R18 候选的本地容器与网关试验分别记录。

1. **`enable_thinking` / `response_format` 是否被网关生效**：本地只记录请求的 `requested` 值；没有原始返回就无法证明提供方实际参数。
2. **宿主 candidate summary 原始字段**：字段名、单位、精度、样本投影均无真实脱敏样例；缺字段时守卫保守 KEEP（可能导致三任务都不晋升）。
3. **ACK 语义**：`round_ack` 语义与失败事务未验证（接受/拒绝、重复请求是否幂等、断流后能否安全继续）。
4. **真晋升后下一轮父挂载**：PROMOTE 后下一轮宿主的 parent ID/SHA/Adam 步数与本轮 declared 是否连续，尚无一次真实闭环。
5. 其余：真宿主是否允许回滚到前任、同轮两次模型调用与无候选 WAIT 的宿主行为；无合法机会时不强造。
6. **R6 迁移专用**：宿主候选评分是否经由提交模块的 `predict` 入口（从而包含 checkpoint 内的先验校准）未验证。若宿主用官方 baseline 代码直接加载 checkpoint 评分，本地与宿主指标会不一致，`candidate_guard` 会以 `host_local_metrics_disagree` 保守 KEEP；本地验收不能替代该真实合同确认。

## 6. 版本风险与边界

- 本仓 `main` 已建立本地 Git 基线。清单中的 `git.status=unversioned_no_commits` 是 R18 创建时的来源记录。复现需同时核对 Git 版本、交付身份和[固定资源恢复清单](../fixed-runtime-resources.json)。
- `data/`、`outputs/`、`logs/`、`.env`、`*.npz`、`*.sqlite*` 不进入清单也不进入源码身份；`.gitignore` 已排除这些动态产物且不误伤源码/configs/tests/platform_sdk。
- 清单绑定的是最终 runtime 文件的 sha256。若 T1/T2 之后继续修改 `contest_submission.py` / `round_decision.py` / `training_strategy.py` / `lineage.py` / `baselines/history.py`，必须先重跑 `--write` 再 `--check`；不得为通过检查而放宽 sha 校验或排除 runtime 文件（drift 是设计特性）。
- **R2B 版本变化**：runtime 源文件 24→25（新增 `baselines/history.py`）；A.json 新增 `history_replay` 块（`training_recipes` 冻结对象未改，recipe identity sha 不变）；`policy` 新增 `gas_history`。第一轮 P0 与第二轮 R2 的已验收身份分别保留在 `outputs/experiments/r2-20261118/` 快照中，不互相替代。
- **R2B 历史回放边界**。当前实现仅纳入历轮平台下发的 `/data/train` 公开投影。赛事数据口径允许已获准的历史 validation 用于后续训练，现有回放不收集该来源。真实宿主累计/增量语义（C1）、state 实际上限与跨轮内容恢复尚未验证，详见 §5 的宿主未验证项和[当前交付事实](../docs/current-evidence.md)。
