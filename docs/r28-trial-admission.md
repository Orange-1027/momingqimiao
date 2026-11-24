# R28 官方平台试运行准入报告（A_SIMULATED 交付准备）

- 阶段：R28 正式验收（`535f750` / 标签 `r28-accepted`）之后的**官方试运行准备**。本轮不修改已验收算法与训练策略。
- 目标：把 R28 有效系统整理为可实际提交的官方交付镜像与 TAR，并在消耗试运行机会前完成工程准入检查。
- 结论：**READY（附残余风险）**。上传文件与平台测试操作见 §7。
- 证据：`deploy/r28-candidate-build.json`、`deploy/r28-docker-acceptance.json`、`deploy/R28_TRIAL_DELIVERY.md`、`outputs/experiments/r28-preflight/**`。

## 0. 本轮定位与边界

- 未发起官方试运行、未进行正式提交、**未消耗任何平台额度**；未调用 PyTRiO（预检中的模型接口均为离线 stub）。
- 未打开锁定终测、未修改 R20 数据协议、未修改 R28 算法/训练配方；仅做**交付打包与兼容性修复**（见 §6）。
- 接入协议使用官方 SDK 1.0.4（`outputs/deliveries/trial2-20261118/sdk-original/HARNESS_SDK.md`）。完整试运行的资源分配、正式评测配额与失败排查以平台页面为准，见 [SDK 接入说明](../platform_sdk/README.md)。下文的 2 核 / 4 GiB 是本次本地验收配置，与正式评测的 CPU、内存配额一致。

## 1. 冻结核验

| 项 | 结果 |
|---|---|
| R28 算法基线 | Git `535f750`，标签 `r28-accepted`；`outputs/experiments/r28-final-20261124/acceptance.json` = PASS |
| 工作区 | R28 验收时仅 `platform_sdk/delivery-identity.json` 为约定内的未提交清单；本轮交付修复在此基础上独立提交，R28 算法文件除 §6 的序列化修复外未改动 |
| A/B/C 生效模型 | A 纯 MLP（`0ef89ec6…`，macro-F1 0.963866）；B 固定 `mlp_sqrt_ens3`（`2c661bd6…`，RMSE 615.9101，−3.25%）；C 固定 HGB sqrt-target（`9889b11a…`，RMSE 47.1582，−7.48%） |
| 训练策略 | 生产 `CONTEST_R25_MODE=fixed`（与 R28 最终模拟一致）；R27 辅助模型注册默认 A off / B fixed start5 raw / C fixed start1 sqrt |
| 交付身份 | 代码提交后 `delivery_identity.py --write`/`--check` PASS（39 runtime 源文件，drift 0），清单保留为未提交修改（R27 起的自引用约定） |
| Git 提交 | 算法基线 `535f750`（标签 `r28-accepted`）；交付提交以标签 **`r28-trial-delivery`** 为准（含交付修复 `0be40a3`、验收记录 `e953bf4` 与文档提交）。验收时 `delivery-identity.json`（重新渲染后的自引用清单）sha256 = `8422a7c68cc406c6f0e1e437ff0cb47c1cfaaac79f775803f5ed1adb50b1fd7e`（HEAD=`3c55b94`）；最终文档提交后按约定再次 `--write` 渲染并保持 `--check` PASS，清单本身保持为工作区唯一未提交修改 |
| 产物合同 | 候选 ≤64 文件 / ≤512MiB（官方 1.0.4）；实测 B 3 文件 95,805 B、C 4 文件 213,757 B；state 累计 ≤512MiB |
| 数据协议 | 梯度训练只读当轮 `/data/train`；公开验证只用于测量、选择与门控。`baselines/train.py:1027` 显式拒绝 train/validation id 交集；B 校准为冻结常数 0.995（不拟合验证标签）。本地 R20 high-utilization 中验证行进入后续 FIT 属平台释放时序，不是把当轮验证并入梯度训练 |
| 主 checkpoint 继承 | 每轮从平台父 checkpoint 真实续训；10 轮链的 lineage/parent-sha 逐轮连续（§4） |

## 2. 交付镜像

官方试运行沿第二次官方试运行的同一构建谱系：官方 SDK 1.0.4 + 官方 numpy 1.26.4 解释器环境，交付物为 **Docker 镜像 TAR**（不是源码 TAR）。

| 项 | 值 |
|---|---|
| 构建入口 | `python deploy/build_r28.py`（离线、固定输入） |
| Dockerfile | `platform_sdk/Dockerfile.r28`（sha256 记录在 `deploy/r28-candidate-build.json`） |
| 基础镜像 | `zhixun-r11-sdk:official-trial2-sdk104-20261118` = `sha256:2a877a24e11557465d3145e9461510f8ee79a7dd56188fa55b073216aad8d32b`（官方 SDK 1.0.4 + 官方 numpy 1.26.4 环境来源，构建记录含完整 ID） |
| 依赖镜像 | `zhixun-r11-delivery:local` = `sha256:a4fb38029ab4fe4f1e7544c4aaf793f831284d7047a76b32ab5b83dc4b6dd92b`（scikit-learn 1.5.2 / scipy 1.17.1 / joblib 1.6.0 运行时栈来源） |
| Python 组装基座 | `python:3.11-slim` = `sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535`（避免继承 trial2 镜像的 qwen/state/thinking 等发布环境变量） |
| 正式候选镜像 | `zhixun-r28-sdk:trial-candidate` = `sha256:9eb3a032fb2eec1b62fa62ec06fa15b04f53e961030c2780787f916484fa6c28`，586,941,395 B（559.7 MiB，≤2 GiB） |
| 对照镜像 | `zhixun-r28-sdk:trial-parity` = `sha256:23bbfb547a388928cecc8fc258326a54f0deeccb74e6a2003b708c301fafe761`（仅追加 `CONTEST_R27_MODE=off`、`CONTEST_B_TEMPER=off`，用于十轮/回滚状态机验证） |
| 运行环境 | 入口 `python3 /app/harness.py describe|train|predict`；`USER 65534:65534`；官方 env python 3.11.18 / numpy 1.26.4 / `contest_harness` 1.0.4；新增 sklearn 1.5.2 / scipy 1.17.1 / joblib 1.6.0 / cloudpickle 3.1.2 / threadpoolctl 3.8.0；`/app` 28 个文件与仓库逐哈希一致、无 `.pyc`、无宿主绝对路径、无凭据 |
| 运行策略 | `CONTEST_TRIAL2=1`、`CONTEST_TRAINING_POLICY=legacy`、`CONTEST_R25_MODE=fixed`、`CONTEST_GAS_HISTORY=off`、`CONTEST_AUX_MODE=off`；**不设置** 任何 `CONTEST_R27_*`（使用注册交付默认）；不设置 `CONTEST_STRATEGY_THINKING`（代码默认 False，source=default） |

**正式交付 TAR**

| 项 | 值 |
|---|---|
| 路径 | `outputs/deliveries/r28-trial-20261123/harness-r28-trial-candidate.tar` |
| 大小 | **136,129,024 B（129.8 MiB）** |
| SHA-256 | **`92eb6c1514bde32df684ca0e2f803196af87e2cefb66eb4253fba1fd35cfc92a`** |
| 格式 | Docker/containerd OCI 归档（`index.json` + `blobs/sha256/…`，29 个成员）；OCI root digest = `sha256:9eb3a032…` = 镜像 ID |
| 加载校验 | `docker load -i <tar>` 返回 `Loaded image: zhixun-r28-sdk:trial-candidate`，镜像 ID 与保存前一致；加载后 `describe` 正常 |

## 3. SDK / 接口核验

- `describe`：`{"protocol":"contest.harness.workspace.v2","model_access":"host_gateway_rpc","sdk":"contest_harness","sdk_version":"1.0.4","tasks":["classification","regression"]}`。
- 镜像内安装的是官方 **1.0.4**（9 个模块与第二次官方试运行镜像内官方源码逐哈希一致，独立审计 PASS）；仓库 `platform_sdk/sdk` 的 1.0.2 源码**未**安装进本镜像（1.0.2 为 inline-base64 64MiB 上传，官方 1.0.4 为 chunked-v1 512MiB）。
- 训练/预测/状态/产物合同：`predict_argv` 固定入口；候选目录 ≤64 文件 / ≤512MiB；状态 ≤512MiB；KEEP/PROMOTE/ROLLBACK 与 `model_call_ids` 约束均沿用已验收实现；官方 numpy 1.26.4 环境被保留用于官方 CPU 包。
- PyTRiO：镜像不含任何 Key；平台在运行时注入网关/密钥，Harness 通过 `rnd.model()` 调用。预检仅使用离线 stub（`real_qwen_calls=0`），未消耗额度。

## 4. 十轮继承、晋升与回滚的实际验证（在最终镜像内）

验证器：`deploy/verify_r19_container.py`（SDK 1.0.4 正式预检工具），本地容器均按 2 核 / 4 GiB、`--network none`、只读根文件系统运行。

| 场景 | 镜像 | 结果 |
|---|---|---|
| A/B/C 各 10 轮（30 轮） | `trial-parity` | **PASS**；A/B/C lineage chain 全部通过（父 checkpoint sha 逐轮连续、继承 MATCH）、每轮预测 1200 行；总墙钟 182.8 s（3 任务并行） |
| A/B/C 各 10 轮（交付默认，含 B/C 嵌套家族） | `trial-candidate` | **PASS**；lineage chain 全部通过；B 在 R5 附加 `mlp_sqrt_ens3`（w=1.0）并 PROMOTE、C 在 R1 附加 `hgb`（w=0.5）并 PROMOTE，后续轮次由冻结门控 KEEP；总墙钟 124.4 s；覆盖**首轮冷启动**与**第十轮完整结束** |
| PROMOTE / ROLLBACK / WAIT 动作链（3 轮，含合成回滚投影） | candidate 与 parity | **PASS**；回滚后 lineage `source=rollback`，链通过 |
| 选择回复截断后重试（truncated → retry） | candidate | **PASS**（2×PASS，链通过） |
| R27 基线复现（R28 验收时） | 本地 | 4/4 PASS（E1-A `0ef89ec6`、E1-B `b31786fb`、E2-B `44c90413`、E1-C `77d9f162`），与本交付模型身份一致 |

## 5. 本地资源与依赖核验（2 核 / 4 GiB）

| 工作负载（镜像内实测） | 墙钟 | cgroup 峰值内存 | 4 GiB 余量 |
|---|---:|---:|---:|
| `describe` | 0.66 s | — | — |
| C 第 10 轮主 MLP 续训（214,269 FIT 行 / 5 epoch / lr 2e-4） | 18.2 s | 493.4 MiB | 8.3× |
| C 嵌套 HGB 训练（214,269 行，冻结默认参数） | 2.6 s | 161.3 MiB | 25.4× |
| C 全长预测（28,752 行，含模型+嵌套载荷加载） | 1.9 s | 101.8 MiB | 40.2× |

> 预测口径说明：上表 1.9 s 为容器内**批量**预测（`.predict(x)`，28,752 行一次调用，其中预测循环 0.15 s、加载 0.93 s）。平台正式 predict 为**逐行流式**（每行写出并刷新）；独立审计在 2C/4GiB 容器内实测逐行路径约 0.87 ms/行（28,752 行约 25 s，峰值 ≤ 107 MiB），仍远低于 4 GiB 与合理时限。

- 依赖：仅官方 numpy 1.26.4 + 新增 sklearn 栈；无 GPU、无网络调用、无外部绝对路径；`/workspace` 可写、根文件系统只读。
- 体量：镜像 559.7 MiB（≤2 GiB 平台镜像口径），TAR 129.8 MiB；候选产物与 state 远低于 1.0.4 限制。
- 时间预算：官方未公布单次试运行的墙钟上限；按上述单轮耗时估算，三任务各 10 轮的总训练工作量约为 15–20 分钟（不含平台调度），需在平台实际额度下观察。这是主要残余风险之一。

## 6. 本轮交付修复（非算法变更）

1. **C 嵌套 HGB 载荷跨 numpy 版本可移植（兼容性修复）**：sklearn 在 fit 后保留 `_feature_subsample_rng`（`numpy.random.Generator`）；numpy 2.x 序列化出的该类对象在官方 numpy 1.26.4 环境无法反序列化，predict 会安静回退主 MLP（安全但损失 C 收益）。修复仅在 `aux_family.HistGradientBoostingBackend.save` 的**序列化副本**中剥离该 predict 无关属性并记录 `serialization` 元数据；内存模型不变、预测不变。冻结行验证：转换前后 512 行预测逐位相同（Δ=0）；镜像内新训练载荷 `contains_numpy_rng=false` 且加载/预测 Δ=0。**注意**：官方试运行每轮候选都在镜像内训练，天然使用 numpy 1.26.4，本修复主要消除"本地产物在官方环境不可用"的交付风险并让准入证据可以使用被验收的精确 C 模型。
2. **镜像构建上下文卫生**：`platform_sdk/.dockerignore` 增加 `**/__pycache__/`、`**/*.py[cod]`；正式镜像 `/app` 为 28 个纯净源文件、0 个 `.pyc`、0 个宿主路径。
3. **官方发布环境变量隔离**：最终镜像从 `python:3.11-slim` 干净组装（仅复制官方 `/opt/official` 与官方 entry 模板），不继承 trial2 镜像的 `CONTEST_TRAINING_POLICY=qwen`、`CONTEST_GAS_HISTORY=state`、`CONTEST_STRATEGY_THINKING=0` 等发布变量；R28 交付默认与 R28 十轮模拟一致。
4. **官方环境补 sklearn 运行时栈**：官方 `/opt/official` 仅含 numpy；C 的 HGB 需要 sklearn。已按固定依赖镜像把 sklearn 1.5.2 / scipy 1.17.1 / joblib 1.6.0 / cloudpickle / threadpoolctl 复制进官方环境，容器内实测 import/fit/predict/joblib 往返、以及官方 predict 入口均正常。
5. **预检工具**：`platform_sdk/offline_smoke.py` 的容器资源上限改为可由 `CONTEST_SMOKE_CPUS`/`CONTEST_SMOKE_MEMORY` 覆盖（默认 4C/8G 不变），用于在本地按正式评测的 2 核 / 4 GiB 资源口径重放十轮和回滚链。

修复后的回归验证：受影响单测 43 项通过（`test_r28_sklearn_hgb.py` 新增可移植性断言）；R28 C 十轮配对重跑（修复后代码、同配方/种子）结果见 §7 附注；A/B 与 R28 其它指标未受影响（不经该序列化路径）。

## 7. 准入结论与平台操作

**结论：READY（附残余风险）。**

1. **上传文件**：`D:\zhixun-engine\outputs\deliveries\r28-trial-20261123\harness-r28-trial-candidate.tar`（136,129,024 B，SHA-256 `92eb6c1514bde32df684ca0e2f803196af87e2cefb66eb4253fba1fd35cfc92a`）。按第二次官方试运行的口径，平台"Harness 镜像"字段应填该镜像 TAR 的文件与摘要（不是源码 ZIP）。
2. **平台测试操作**：在官方平台的试运行入口选择 **Harness/镜像试运行（`describe` → `train`/`predict` 的完整十轮流程）**；不要选择"源码提交"或"正式评测/提交"；本次仅使用试运行机会。`describe` 自检可通过 `python3 /app/harness.py describe` 复现。
3. **上传前自检（可选，约 1 分钟）**：`docker load -i <tar>` → 镜像 ID 应为 `sha256:9eb3a032…`；`docker run --rm <image> describe` 输出 `sdk_version=1.0.4`。
4. **观察重点**：平台首轮冷启动是否成功、`describe` 是否被平台接受、A/B/C 十轮是否完整跑完、隐藏公开回执与本地 `A_SIMULATED` 的差距；若平台时间预算不足，优先保留已验收的 KEEP/回退语义，不调整配方。

**残余风险（已知、未阻塞）**

- 官方单次试运行墙钟/额度上限未公布；本机 2C/4GiB 实测单轮工作量约 20–60 s（含平台调度外），推断可完成，但需以平台实际为准。
- 官方隐藏评分数据不可本地验证；交付默认与 R28 A_SIMULATED 验收一致，但不能保证隐藏集收益。
- 平台侧 `Q02/Q07/Q08/Q09` 等字段（提交格式/评分脚本/记录同步/时限）仍以平台公告与回执为准；本报告只使用已确认的 1.0.4 合同。
- PyTRiO 密钥/网关由平台注入；本地无法验证真实 Qwen 往返（预检为离线 stub，未消耗额度）。
- 仓库内 `platform_sdk/sdk` 仍为 1.0.2 源码（历史交付身份）；本官方试运行镜像不使用它（镜像内为官方 1.0.4）。
- R28 本地候选产物（numpy 2.x 序列化）不随镜像上传，官方流程在镜像内重新训练；`outputs/experiments/r28-preflight/converted/` 中的可移植 C 载荷仅用于准入证据复算。

## 8. 复现命令

```powershell
cd D:\zhixun-engine
# 1) 构建正式候选镜像 + 对照镜像（需 Docker Desktop）
python deploy/build_r28.py
# 2) 生成 TAR 并校验（或使用已有 TAR 校验）
docker save -o outputs/deliveries/r28-trial-20261123/harness-r28-trial-candidate.tar zhixun-r28-sdk:trial-candidate
# 3) 交付验收（镜像身份/环境/文件哈希/卫生/HGB/evidence/TAR 加载）
python deploy/run_r28_acceptance.py
# 4) 十轮 / 回滚 / 选择重试（本地按正式评测的 2 核 / 4 GiB 验收）
$env:CONTEST_SMOKE_CPUS='2'; $env:CONTEST_SMOKE_MEMORY='4g'
python deploy/verify_r19_container.py --image zhixun-r28-sdk:trial-candidate --baseline 'D:\Users\1713810750\北京市“人工智能+”创新赛\baseline' --output outputs/experiments/r28-preflight/reference/sdk-candidate-10-official-envelope --rounds 10
python deploy/verify_r19_container.py --image zhixun-r28-sdk:trial-candidate --baseline 'D:\Users\1713810750\北京市“人工智能+”创新赛\baseline' --output outputs/experiments/r28-preflight/reference/sdk-candidate-actions-v2 --actions-only
```

## 9. 附注：交付修复后的 C 回归

- 修复仅改变 HGB 载荷序列化（剥离 predict 无关的 fit-time RNG），不改变模型配方。为满足"受影响的配对验证需重跑"的要求，在修复后的代码上重跑 C 十轮配对：期望 selected sha `9889b11a…`、最终 RMSE `47.15817464654847`、NASA `1.9176e9`、MAE `33.7518` 与 R28 验收完全一致；结果见 `outputs/experiments/r28-preflight/regression/E1h-C/` 与 `deploy/r28-docker-acceptance.json` 中的 `serialization_regression` 条目。
