# 智训引擎（ZhiXun Engine）· 工业模型自主训练与安全部署

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB)](正式版本/requirements.txt)
[![SDK 1.0.5](https://img.shields.io/badge/Contest%20SDK-1.0.5-2563EB)](正式版本/README.md)
[![正式提交版本 v5.4](https://img.shields.io/badge/正式提交版本-v5.4-16A34A)](正式版本/)

> **本仓库以正式提交版本 v5.4 为核心。** 竞赛最终提交的镜像源码、可复现 Dockerfile、依赖锁定、
> 逐文件 SHA-256 核验清单与云端实验归档均位于 **[`正式版本/`](./正式版本/)**；其中的 46 个运行文件
> 与提交镜像 `zhixun-v54:final-20261130` 的 `/app` 逐字节一致。仓库其余目录是 SDK 接口、通用引擎、
> 研发脚本与历史归档，提交结论、方法与复现步骤见 **[`正式版本/README.md`](./正式版本/README.md)**。

**核验入口**：[正式版本说明](./正式版本/README.md) · [SHA-256 核验清单](./正式版本/SHA256SUMS.txt) · [SwanLab 实验索引](./正式版本/swanlab_urls_v54.json) · [提交镜像等价 Dockerfile](./正式版本/Dockerfile)

---

## 一、正式提交版本总览（v5.4）

**镜像与源码一致性声明**：[`正式版本/app/`](./正式版本/app/) 下的全部 **46 个源码与配置文件** 均直接提取自最终正式提交的 Docker 镜像 `zhixun-v54:final-20261130`（容器路径 `/app`），逐文件 SHA-256 哈希与容器内完全一致（详见 [`正式版本/SHA256SUMS.txt`](./正式版本/SHA256SUMS.txt)）。

| 项目 | 正式提交配置 |
| :--- | :--- |
| **提交版本** | `v5.4`（正式提交版本，镜像封版日期 `2026-11-30`） |
| **镜像标签（Image Tag）** | `zhixun-v54:final-20261130` |
| **镜像归档 SHA-256** | `0e17e2afeacaf883d9b17714846633ed9c4dded59f629c0d642063439862d3d3`（`130.07 MiB`） |
| **接口协议与 SDK** | `contest.harness.workspace.v2` / `contest_harness 1.0.5` |
| **统一入口与运行模式** | `CONTEST_SUBMISSION=p9_c_stage3_submission` / `CONTEST_STAGE31_MODE=combined-fast-io` |
| **核心运行环境** | Python 3.11.18、`numpy 1.26.4`、`scipy 1.17.1`、`scikit-learn 1.5.2`、`joblib 1.6.0` |

### 正式版本目录内容

| 路径 | 内容 |
| :--- | :--- |
| [`正式版本/app/`](./正式版本/app/) | 46 个运行文件，与提交镜像 `/app` 逐字节一致（`harness.py`、`p9_c_stage3_submission.py`、`v50_families.py`、`baselines/` 等） |
| [`正式版本/Dockerfile`](./正式版本/Dockerfile) · [`Dockerfile.incremental`](./正式版本/Dockerfile.incremental) | 独立等价构建 / 提交时所用增量构建 |
| [`正式版本/requirements.txt`](./正式版本/requirements.txt) | 镜像内精确锁定的 6 项 Python 依赖 |
| [`正式版本/SHA256SUMS.txt`](./正式版本/SHA256SUMS.txt) | `app/` 下 46 个文件的逐文件核验清单 |
| [`正式版本/模型配置_v5.4.txt`](./正式版本/模型配置_v5.4.txt) | 正式提交版本模型配置与版本说明 |
| [`正式版本/swanlab_urls_v54.json`](./正式版本/swanlab_urls_v54.json) | v5.4 本地 10 轮复现实验索引与指标 |
| [`正式版本/README.md`](./正式版本/README.md) | 架构、方法、复现与合规完整说明 |

### 三项工业漂移流核心方案

| 任务 | 预测目标 | 核心方法（v5.4） | 详细说明 |
| :--- | :--- | :--- | :--- |
| **A · 气体传感器漂移识别** | 六类气体分类（Macro-F1） | `gas_v50_drift_adaptive`：冷启动 256D 漂移不变表示集成（`<800`）+ 多批次 464D 阵列特征与近因加权 SVC/融合自适应（`>=800`） | [查看详情](./正式版本/README.md#1-任务-a--气体传感器漂移识别gas_v50_drift_adaptive) |
| **B · 轴承剩余寿命预测** | 剩余寿命，分钟（RMSE） | `bearing_v50_phys_sqrt_ens`：无源元数据（NO-META）单调片段划分、`sqrt` 空间 102D 物理特征 HGB（75%）+ MLP（25%）近因融合 | [查看详情](./正式版本/README.md#2-任务-b--轴承剩余寿命预测bearing_v50_phys_sqrt_ens) |
| **C · 发动机剩余寿命预测** | 剩余寿命，循环（RMSE） | `engine_v50_verified_lin_ssm`：纯线性 RMSE 指标对齐、Physics-v2 104D HGB+Ridge-RFF 底座与三重因果物理门控线性 StreamSSM | [查看详情](./正式版本/README.md#3-任务-c--发动机剩余寿命预测engine_v50_verified_lin_ssm) |

### SwanLab 云端实验归档

项目主页：**https://swanlab.cn/@ly5432528/zhixun-engine**（本地索引见 [`正式版本/swanlab_urls_v54.json`](./正式版本/swanlab_urls_v54.json)）

| 任务 | SwanLab 实验名称 | 云端直达链接 | 本地 10 轮无元数据复现摘要 |
| :--- | :--- | :--- | :--- |
| **任务 A（气体识别）** | `v5.4-final-taskA-gas-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/nhr3javt | 6 阶段均为正收益，`meanG=0.665`，`minG=+0.146`，`b7-10 Macro-F1=0.9950` |
| **任务 B（轴承寿命）** | `v5.4-final-taskB-bearing-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/s6ptgao1 | R1/R5/R8 均正常晋级，`val_RMSE: 479.63 → 457.81 → 445.81`，`Bearing3_5=16.45`，`ALL5=28.93` |
| **任务 C（发动机寿命）** | `v5.4-final-taskC-engine-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/tyrlfzmf | 6 项流式场景均为正收益（`FullOrd 54.70`、`2ndHalf 51.13`、`EndOnly 38.95`）；N=1 与批推理最大偏差 `8.67e-07` |

### 一致性核验与复现

```bash
# 1. 导入提交镜像归档并确认标签
docker load -i <提交镜像归档>.tar
docker image ls zhixun-v54

# 2. 核验仓库 正式版本/app/ 与提交镜像 /app 逐字节一致（在仓库根目录执行）
docker run --rm --entrypoint python3 zhixun-v54:final-20261130 -c "
import hashlib, pathlib
root = pathlib.Path('/app')
for p in sorted(root.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and (len(p.parts) < 3 or p.parts[2] != 'aux'):
        print(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  app/{p.relative_to(root).as_posix()}')
" | diff -u 正式版本/SHA256SUMS.txt -

# 3. 离线只读受限容器接口协议验证（2 核 / 4 GiB RAM / 无网 / 只读根文件系统）
docker run --rm --cpus=2 --memory=4g --network=none --read-only \
  --tmpfs /tmp --tmpfs /workspace \
  zhixun-v54:final-20261130 describe
```

> 详细合规声明（数据零泄漏、父模型 SHA-256 血统继承、宿主机 `rnd.model()` 网关回执及受限资源压测记录）见 [`正式版本/README.md#六合规声明`](./正式版本/README.md#六合规声明)。

### 合规与安全边界

- **数据**：训练与特征统计量拟合仅使用当轮授权 `/data/train.jsonl`，评估与选择仅使用 `/data/validation.jsonl`，不使用外部训练数据。
- **继承**：每轮校验并继承官方 `/previous/checkpoint.npz`，核验 SHA-256 与优化器血统状态。
- **网关**：每轮真实调用宿主机 `rnd.model()`，完整记录非空 `model_call_ids`。
- **运行环境**：离线无网（`--network=none`）、只读根文件系统（`--read-only`）、仅写 `/workspace`，在 2 核 / 4 GiB RAM 下完成 A/B/C 训练、流式预测与边界输入压测。

---

## 二、系统架构

工业传感器会随时间、设备与工况变化，固定模型在漂移场景、少数类别、长寿命设备或新工况上易积累退化风险。智训引擎基于竞赛的公开开发流，围绕三类工业任务实现可复现的监测、训练、验证与部署决策闭环：

```mermaid
flowchart LR
    D["当轮已授权 FIT 与公开验证"] --> H["Harness / SDK"]
    P["父模型与血统校验状态"] --> H
    H --> M["表现评估、漂移检测与机会识别"]
    M --> G["客观指标门控与模型网关诊断"]
    G --> T["候选训练：漂移自适应、物理特征与线性状态空间融合"]
    T --> V["同父配对验证、风险与资源约束门控"]
    V --> S["SDK 择优切换在役模型并持久化恢复状态"]
    V --> F["结构化回执与预算控制"]
    F --> G
    S --> E["密封回执、SHA-256 校验与 SwanLab 归档"]
```

- **接口与轮次**：`harness.py` 提供 `describe` / `train` / `predict`，遵循 `contest.harness.workspace.v2`；每轮仅使用挂载的 `/data/train.jsonl`、`/data/validation.jsonl` 与 `/previous/checkpoint.npz`，只写 `/workspace`。
- **调度与路由**：任务 A/B 由 `p7_runtime.py` 与 `p7_submission.py` 调度，任务 C 由 `p9_c_stage3_submission.py` 路由到单槽 `AUX_ONLY` 执行；客观指标对齐门控与同父配对验证决定候选晋级。
- **安全设计**：任务 B 采用 NO-META 设计；任务 C 以三重 Cycle-1 因果物理门控约束线性 StreamSSM 激活，兼顾非标准流稳健性与推理开销。

---

## 三、仓库目录导航

| 目录 / 文件 | 职责说明 |
| :--- | :--- |
| **[`正式版本/`](./正式版本/)** | **最终正式提交版本（v5.4）**：与提交镜像 `/app` 逐字节一致的 46 个运行文件、`Dockerfile`、`SHA256SUMS.txt`、模型配置及 SwanLab 索引 |
| [`src/zhixun_engine/`](./src/zhixun_engine) | 通用引擎核心：Harness、漂移监测、实验框架、证据记录与模型适配 |
| [`platform_sdk/`](./platform_sdk) | 竞赛 SDK 接口、训练/推理入口、基线与恢复机制 |
| [`configs/`](./configs) · [`scripts/`](./scripts) | 数据协议配置、评测、复现与源码打包工具 |
| [`deploy/`](./deploy) · [`tests/`](./tests) | 历史交付配置、SDK 回归及验收测试 |
| [`archive/r32/`](./archive/r32/) | **R32 研发阶段归档**：统一收纳 `r32-p0`、`r32-p1`、`r32-p2`、`r32-p3`、`r32-team`（含历史知识许可、专家数据、LoRA 研究与对照实验脚本） |
| [`docs/`](./docs) | 竞赛验收口径与阶段工程文档 |
| [`data/`](./data) · [`logs/`](./logs) · [`outputs/`](./outputs) | 数据接入目录与运行产物目录（原始数据、日志与实验输出默认不提交 Git） |
| [`requirements.lock.txt`](./requirements.lock.txt) · [`fixed-runtime-resources.json`](./fixed-runtime-resources.json) | 环境锁定与固定启动资源清单 |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`THIRD_PARTY.md`](./THIRD_PARTY.md) | 团队协作规范、第三方组件与许可说明 |

`正式版本/` 是唯一的提交事实来源；`archive/r32/` 与 `deploy/` 中的 R28/R30 材料是历史阶段记录，仅用于追溯研发脉络，不代表当前提交内容。

---

## 四、研发阶段记录（历史基线对照）

正式提交版本沿 R20 公开开发流与 R32 各阶段研究（P0–P9-C，此前稳定基线 `zhixun-r32-p9-c-stage31:trial-20261129-final`）迭代而来。前期 R20/R32 研发阶段的公开开发流对照与 Qwen3.8-27B LoRA 后训练验证资产已统一归档至 [`archive/r32/`](./archive/r32/)（验收口径见 [`docs/contest-source.md`](./docs/contest-source.md)）：

| 早期开发对照状态（R20 公开流） | 固定父模型 | 专家在役 | 强规则在役 |
| --- | ---: | ---: | ---: |
| A R6 · Macro-F1 ↑ | 0.703578 | 0.873325 | 0.929672 |
| B R8 · RMSE（分钟）↓ | 394.775100 | 394.775100 | 394.775100 |
| C R7 · RMSE（循环）↓ | 51.006912 | 47.131504 | 47.131504 |

- 当前提交事实以 [`正式版本/README.md`](./正式版本/README.md) 为准；[`docs/current-evidence.md`](./docs/current-evidence.md) 记录截至 2026-11-20 的历史交付事实与勘误，早于 v5.4。
- 团队协作规范见 [`CONTRIBUTING.md`](./CONTRIBUTING.md)，第三方组件与许可说明见 [`THIRD_PARTY.md`](./THIRD_PARTY.md)。
- 历史阶段环境配置与对照启动方式见 [`archive/r32/r32-team/README.md`](./archive/r32/r32-team/README.md)，历史交付手册见 [`deploy/README.md`](./deploy/README.md)。

---

<sub>正式提交版本 v5.4 · 镜像 `zhixun-v54:final-20261130` · `正式版本/` 46 个文件可逐字节核验</sub>
