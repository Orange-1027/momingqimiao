# R30 按需训练候选交付手册（镜像 + TAR）

本目录的 R30 候选在已验收的 R28 提速版（`zhixun-r28-sdk:trial-efficient-20261123` / `cb622beb…`）之上，只增加“按需训练”开关：候选镜像默认开启 `CONTEST_ON_DEMAND=1`，关闭即回到 R28 提速版的固定训练行为。准入报告见 [docs/r30-on-demand-admission.md](../docs/r30-on-demand-admission.md)，构建记录见 `deploy/r30-candidate-build.json`，验收记录见 `deploy/r30-acceptance.json`。

本轮交接的验收范围是**本地与打包**；平台提交由队长确认，未消耗任何官方试运行次数。

## 上传什么

| 字段 | 值 |
|---|---|
| 文件 | `outputs/deliveries/r30-on-demand-20261124/harness-r30-on-demand-20261124.tar` |
| 字节 | **136,140,288**（129.8 MiB） |
| SHA-256 | **`b0eefddf0c199ff7bbbeb92cb75daf623b1110264cbf81c48a7b69b4d97fccf7`** |
| 格式 | Docker/containerd OCI 镜像归档（`docker save`；`index.json` + `blobs/sha256/...`），不是源码包 |
| 镜像 tag / ID | `zhixun-r30-sdk:trial-on-demand-20261124` / **`sha256:10e0a29d9b4f21801f68f547adabddf54eb80ee51ef8d1198497c4579d5d15ba`** |
| 开关关闭对照镜像 | `zhixun-r30-sdk:trial-on-demand-off-20261124` / `sha256:8dc68e8e0135d4cdb565f2cb9b17f3faa0a249e4286d709fc41777f8ebabae5d`（`FROM` 候选 + `ENV CONTEST_ON_DEMAND=0`，仅用于本地对照，不单独交付） |
| git | 算法基线 `48ff95d`（含 R28 提速改动）+ 本轮未提交改动；交付身份清单 `platform_sdk/delivery-identity.json` 按 R27 起的约定保持未提交（`--check` OK / drift 0，40 个 runtime 源文件，本轮渲染 sha256 `92b8fe53b8b0bc09d5ea38f036df9a97ba7cf2c213c316d8566a1c8a372a5b1c`，清单被 `.dockerignore` 排除，不影响镜像/TAR 身份） |
| Dockerfile | `platform_sdk/Dockerfile.r30`，sha256 `b6832940dabb4b1de07ae098acca10d13d9c5c8f86066c1fc03f93719b7d7306`；除新增 `on_demand.py` 与 `CONTEST_ON_DEMAND=1` 外与 `Dockerfile.r28`（sha256 `7ec0464c…`）逐行相同 |

## 本地核验（上传前）

```powershell
cd D:\zhixun-engine
docker load -i outputs\deliveries\r30-on-demand-20261124\harness-r30-on-demand-20261124.tar
docker image inspect zhixun-r30-sdk:trial-on-demand-20261124 --format "{{.Id}}"
# 期望 sha256:10e0a29d9b4f21801f68f547adabddf54eb80ee51ef8d1198497c4579d5d15ba
docker run --rm --network none zhixun-r30-sdk:trial-on-demand-20261124 describe
# 期望 {"protocol":"contest.harness.workspace.v2","model_access":"host_gateway_rpc","sdk":"contest_harness","sdk_version":"1.0.4","tasks":["classification","regression"]}
Get-FileHash outputs\deliveries\r30-on-demand-20261124\harness-r30-on-demand-20261124.tar -Algorithm SHA256
# 期望 B0EEFDDF0C199FF7BBBEB92CB75DAF623B1110264CBF81C48A7B69B4D97FCCF7
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
& $py platform_sdk/delivery_identity.py --check
& $py deploy/run_r30_acceptance.py --baseline <三个公开包的父目录>
```

验收脚本会重跑 36 项策略用例、A/B/C 三条开链与三条关闭链（2 核 / 4 GiB），并写 `deploy/r30-acceptance.json`。完整重跑约 20 分钟。

## 镜像内容

- 官方运行时：`python 3.11.18`、`numpy 1.26.4`、官方 `contest_harness 1.0.4`（安装在 `/opt/official`，来自官方 trial2 镜像 `sha256:2a877a24…`）；最终镜像由 `python:3.11-slim` 干净组装，不继承 trial2 的发布环境变量。
- `/app` 运行时：R28 的 39 个 runtime 文件 + 新增 `on_demand.py`（40 个），构建记录逐文件 SHA-256；含 `baselines/**`、`aux/**` 与 sklearn 运行栈（sklearn 1.5.2 / scipy 1.17.1 / joblib 1.6.0）。
- 交付默认值（未注入任何 `CONTEST_R27_*`）：A `off`；B `fixed` + `mlp_sqrt_ens3` 从第 5 轮起；C `fixed` + `hgb` sqrt 目标从第 1 轮起；`CONTEST_TRAINING_POLICY=legacy`、`CONTEST_R25_MODE=fixed`、`CONTEST_TRIAL2=1`、`CONTEST_GAS_HISTORY=off`、`CONTEST_OBSERVE_ROUNDS=1`、**`CONTEST_ON_DEMAND=1`**。
- `USER 65534`，入口 `python3 /app/harness.py describe|train|predict`，无凭据、无宿主绝对路径、无字节码缓存。

## 本轮本地验收结果

| 任务 | 跳过轮次 | 晋升轮次 | 最终公开指标 | 最终模型文件 |
|---|---|---|---|---|
| A | 2、4 | 6–10 | macro_f1 0.949609 | `48ba8fed…` |
| B | 4、7、9、10 | 1、2、5 | rmse 394.7751 | `91b00ac4…` + 辅助 `837df8e1…`、`92ac5e70…` |
| C | 2、3 | 1、4、5、6 | rmse 47.1582 | `0e97eda2…` + 辅助 `14b6112b…`、`7e8b7dc6…` |

三项的最终模型文件与 R29 实验记录逐字节一致；每轮父产物、状态交接、候选文件、fit 选项与门控结果与固定对照一致；8 个 WAIT 轮都走通了 SDK 模型调用路径并在 `finish` 引用了本轮回执（本地由仓库模拟宿主返回）；开关关闭对照 30 轮全部训练且与固定对照完全一致。详见准入报告 §4–§6。

## 平台试运行要做什么

按 **Harness/镜像试运行**跑（`describe` → 每数据集十轮），不要提交源码 ZIP。候选镜像自带开关，无需设置环境变量；若平台允许注入环境变量，`CONTEST_ON_DEMAND=0` 可退回固定训练。

需要平台侧确认的点：真实网关是否接受“无候选 + 单次小额度调用”的 WAIT 回合（是否报 `MODEL_CALL_REQUIRED`）、宿主打分键与精度、状态上传配额与回读、以及 2 核 / 4 GiB 下的墙钟上限。这些在本地模拟宿主上无法闭环。

## 回退方法

现有提速版保留为回退包，未改动：

| 字段 | 值 |
|---|---|
| 回退 TAR | `outputs/deliveries/r28-efficiency-20261123/harness-r28-trial-efficient-20261123.tar` |
| 字节 / SHA-256 | 136,133,120 / `676b95c4e147b77cd4e3c452fb1b9046b4677fb2d60fa69f044db5c89ed5f7a7` |
| 镜像 tag / ID | `zhixun-r28-sdk:trial-efficient-20261123` / `sha256:cb622beb51e16cfc0a4ba42a61e8b54874ed574937d68b50caf89c8e6da22b32` |
| 构建记录 | `outputs/experiments/r28-efficiency-20261123/build.json`（Dockerfile.r28 sha256 `7ec0464c…`，与当前仓库一致，可按 `deploy/build_r28.py` 重建） |

回退方式（任选其一）：

1. **平台侧**：在“Harness 镜像”字段改回上面的 R28 提速版 TAR，重新跑试运行。
2. **开关侧**：用候选镜像派生一层 `ENV CONTEST_ON_DEMAND=0`（`docker build` 单行 Dockerfile），或由运行环境注入 `CONTEST_ON_DEMAND=0`；行为等于 R28 提速版（本地已按此跑完三条十轮对照）。
3. **本地**：`docker load -i` 回退 TAR，使用 `zhixun-r28-sdk:trial-efficient-20261123` 标签。

R28 原生交付包（`r28-trial-20261123`，`92eb6c15…`）与 R28 修复版仍保留在 `outputs/deliveries/` 下，作为更早的回退层级。

## 残余风险

见准入报告 §9。要点：WAIT 回合的真实网关行为、宿主动限与墙钟、宿主打分字段与 fixed-six 定义、状态上传配额。镜像内没有 OCI provenance LABEL（与 R28 一致），身份由镜像 ID、`/app` 文件摘要、构建记录与 TAR SHA-256 固定。
