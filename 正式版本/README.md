# 智训引擎（ZhiXun Engine）正式提交版本 — v5.4 终极合体版

> **镜像与源码一致性声明**：本目录 `app/` 下的全部 **46 个源码与配置文件** 均直接提取自最终正式提交的 Docker 镜像 `zhixun-v54:final-20261130`（`/app`），逐文件 SHA-256 哈希与容器内完全一致（见 [SHA256SUMS.txt](./SHA256SUMS.txt)）。

---

## 一、提交版本与镜像校验信息

| 项目 | 值 |
| :--- | :--- |
| **提交版本** | `v5.4 终极合体版` |
| **镜像标签（Image Tag）** | `zhixun-v54:final-20261130` |
| **提交镜像包大小** | `136,389,120 bytes` (`130.07 MiB`) |
| **提交 `harness.tar` SHA-256** | `0e17e2afeacaf883d9b17714846633ed9c4dded59f629c0d642063439862d3d3` |
| **协议与 SDK 版本** | `contest.harness.workspace.v2` / `contest_harness 1.0.5` |
| **统一入口模块** | `CONTEST_SUBMISSION=p9_c_stage3_submission` |
| **运行加速模式** | `CONTEST_STAGE31_MODE=combined-fast-io` |
| **Python / 依赖环境** | Python 3.11.18、`numpy 1.26.4`、`scipy 1.17.1`、`scikit-learn 1.5.2`、`joblib 1.6.0` |

---

## 二、目录结构

```text
正式版本/
├── README.md                       # 本说明文档（架构、复现、合规与 SwanLab 归档索引）
├── Dockerfile                      # 与提交镜像等价的独立构建 Dockerfile
├── Dockerfile.incremental          # 提交时基于上一版底座镜像的增量构建 Dockerfile（8 个核心更新文件）
├── requirements.txt                # 容器内精确锁定的 Python 依赖版本
├── SHA256SUMS.txt                  # app/ 下全部 46 个文件的 SHA-256 清单（与提交镜像 /app 一致）
├── 模型配置_5.4_终极合体版.txt       # 平台提交作品配置文档原文
├── swanlab_urls_v54.json           # v5.4 本地 10 轮复现同步至 SwanLab 的全部链接与汇总指标
└── app/                            # 与提交镜像 /app 逐字节一致的完整运行代码
    ├── harness.py                  # SDK 1.0.5 CLI 入口（describe / train / predict）
    ├── p9_c_stage3_submission.py   # A/B/C 统一路由入口
    ├── v50_families.py             # v5.4 三大核心工业漂移模型族（核心新增）
    ├── aux_family.py               # 模型族注册中心
    ├── r27_aux.py                  # 辅助模型训练、合法融合与持久化层
    ├── round_decision.py           # 客观指标对齐门控（RMSE / Macro-F1）与安全漂移适应条款
    ├── p7_runtime.py               # 任务 A/B 运行时策略、零增量 WAIT 短路与单槽达标早停
    ├── p7_submission.py            # 任务 A/B 训练与流式推理执行器
    ├── p9_c_stage3_harness.py      # 任务 C 单槽 AUX_ONLY 调度、血统链与 SHA-256 清单校验
    ├── stage3_qwen_advisor.py      # 宿主机网关 Qwen 诊断调用与凭证校验
    ├── baselines/                  # 官方基线模型、数据读取与指标模块
    └── ...                         # 其余推理加速、血统校验、历史与风险策略模块
```

*(注：容器内 `/app/aux/` 仅为遗留的只读说明文件且环境变量 `CONTEST_AUX_MODE=off` 未启用；因 Windows NTFS 保留设备名限制未纳入 Git 路径，不影响任何代码执行与构建。)*

---

## 三、核心算法与工程优化说明

`v5.4` 基于前期 22.075 正式基线（`zhixun-r32-p9-c-stage31:trial-20261129-final`）开展多轮离线消融与平台试运行迭代，融合了三项任务在实测中各自表现最优的组件：

### 1. 任务 A · 气体识别（`gas_v50_drift_adaptive`）
- **小样本期（`< 800` 行，对应前期冷启动）**：采用 256 维 `l2_row + z-score` 漂移不变特征 + `RBF-SVC / Cosine-KNN / LogReg` 集成，解决原高维树模型过拟合导致前期漂移阶段出现负收益的问题。
- **多批次漂移期（`>= 800` 行）**：提取 464 维传感器阵列漂移不变特征，引入按样本到达顺序的近因加权（`recency_power=2.8, floor=0.35, SVC C=10.0`），并在累计验证高分饱和区（`>= 0.94`）启用安全漂移适应放行与高权重优先选择，防止后期漂移轮次被冻结或被旧基线 MLP 稀释。

### 2. 任务 B · 轴承剩余寿命预测（`bearing_v50_phys_sqrt_ens`）
- **严格 NO-META 安全**：不依赖任何源元数据字段，仅利用授权训练集内 `y` 倒计时特征识别新增轴承片段。
- **异构融合 + 近因适应**：在 `sqrt` 目标空间融合 **75% 等权双深度 102D 物理特征 HGB** 与 **25% 标准化截断（`[-6, 6]`）102D 物理 MLP（96, 48）**，对后期新增轴承片段施加 `2.0x` 近因加权；锁定辅助融合权重 `1.00`，并移除过拟合外推特征（116D/Ridge-RFF）。
- **全周期响应**：移除不必要的过度否决项并配置 `delta_fit >= 30` 漂移放行，实现第 1 轮即刻晋级，且第 5/8 轮新工况轴承到达后及时晋级吸收漂移。

### 3. 任务 C · 发动机寿命预测（`engine_v50_verified_lin_ssm`）
- **严格对齐官方 RMSE 指标**：移除原 0% 权重 NASA/MAE 门控否决、消除 `sqrt` 空间 Jensen 偏差与 `quantile=0.38` 下偏头，全面切换为纯线性 RMSE 目标（`identity` / `raw` 空间）。
- **三重 Cycle-1 物理安全门控线性 StreamSSM**：以 Physics-v2 104D 无状态线性 HGB + Ridge-RFF 为底座，仅当流式轨迹同时通过以下三项因果物理校验时才激活线性状态空间滤波：
  1. `g_start` 健康起点校验（`start_rul_lo=125.0`）：拦截中后期截断窗口阶段误触发；
  2. `g_mono` 单调退化方向校验：拦截逆序流；
  3. `g_smooth` 严格单周期平滑度校验（`maha <= 2.9, dh <= 0.19`）：拦截降采样与乱序流。
- **单槽高效执行**：锁定单槽 `AUX_ONLY` 运行并采用 100k 近期分层采样（45% 最新到达 + 55% 历史），杜绝退回旧不稳定模型，同时大幅压低 CPU 消耗；原生 Linux 容器内 N=1 流式推理约 `0.31 ms/行`。

---

## 四、云端实验记录（SwanLab 归档）

项目主页：**https://swanlab.cn/@ly5432528/zhixun-engine**

以下三条云端记录均为使用本目录 `v5.4` 完整代码在本地执行无元数据（NO-META）10 轮全流复现并实时同步的归档实验（详细汇总见 [swanlab_urls_v54.json](./swanlab_urls_v54.json)）：

| 任务 | SwanLab Run 名称 | 云端直达链接 | 本地 10 轮复现关键指标 |
| :--- | :--- | :--- | :--- |
| **任务 A（气体识别）** | `v5.4-final-taskA-gas-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/nhr3javt | 6 阶段全正收益，`meanG=0.665`，`minG=+0.146`，`b7-10 Macro-F1=0.9950` |
| **任务 B（轴承寿命）** | `v5.4-final-taskB-bearing-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/s6ptgao1 | R1/R5/R8 全晋级，`val_RMSE: 479.63 → 457.81 → 445.81`，`Bearing3_5=16.45`，`ALL5=28.93` |
| **任务 C（发动机寿命）** | `v5.4-final-taskC-engine-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/tyrlfzmf | 单槽全正收益：`FullOrd 54.70 (+16.9%)`、`2ndHalf 51.13 (+1.8%)`、`Sub5 63.32 (+5.0%)`、`RevOrd 60.88 (+7.5%)`、`Shuf 60.82 (+7.6%)`、`EndOnly 38.95 (+12.6%)`；N=1 与批推理最大误差 `8.67e-07` |

---

## 五、核验与复现命令

### 1. 核验仓库代码与提交镜像 `/app` 逐字节一致
```bash
# 在提交镜像中计算 /app 逐文件 SHA-256 并与本目录 SHA256SUMS.txt 核对
docker run --rm --entrypoint python3 zhixun-v54:final-20261130 -c "
import hashlib, pathlib
root = pathlib.Path('/app')
for p in sorted(root.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and (len(p.parts) < 3 or p.parts[2] != 'aux'):
        print(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  app/{p.relative_to(root).as_posix()}')
" | diff -u SHA256SUMS.txt -
```

### 2. 离线只读容器协议验证
```bash
docker run --rm --cpus=2 --memory=4g --network=none --read-only \
  --tmpfs /tmp --tmpfs /workspace \
  zhixun-v54:final-20261130 describe
```

---

## 六、合规声明

- **零外部训练数据**：所有模型参数与特征统计量仅从平台当轮授权的 `/data/train.jsonl` 拟合，仅在 `/data/validation.jsonl` 上做评估与选择，严禁任何标签/元数据/未来信息泄漏。
- **严格血统继承**：每轮严格校验并继承官方 `/previous/checkpoint.npz`（SHA-256 与优化器状态完整核验）。
- **真实模型网关调用**：每轮真实调用宿主机 `rnd.model()` 并记录非空 `model_call_ids`。
- **严格沙箱与资源合规**：全程离线（`--network=none`）、只读根文件系统（`--read-only`）、仅写 `/workspace`，在正式规格 `2 核 / 4 GiB RAM` 下通过 A/B/C 训练、流式预测与极端离群值压测，候选产物文件数 ≤ 5（上限 64）、体积 ≤ 2.6 MiB（上限 512 MiB），无任何硬编码 API Key。
