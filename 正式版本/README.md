# 智训引擎（ZhiXun Engine）正式提交版本（v5.4）

> **镜像与源码一致性声明**：本目录 `app/` 下的全部 **46 个源码与配置文件** 均直接提取自正式提交的 Docker 镜像 `zhixun-v54:final-20261130`（容器路径 `/app`），逐文件 SHA-256 哈希与容器内完全一致（校验清单见 [SHA256SUMS.txt](./SHA256SUMS.txt)）。

---

## 一、版本与镜像校验信息

| 项目 | 值 |
| :--- | :--- |
| **提交版本** | `v5.4`（正式提交版本） |
| **镜像标签（Image Tag）** | `zhixun-v54:final-20261130` |
| **镜像归档体积** | `136,389,120 bytes` (`130.07 MiB`) |
| **镜像归档 SHA-256** | `0e17e2afeacaf883d9b17714846633ed9c4dded59f629c0d642063439862d3d3` |
| **接口协议与 SDK** | `contest.harness.workspace.v2` / `contest_harness 1.0.5` |
| **统一入口模块** | `CONTEST_SUBMISSION=p9_c_stage3_submission` |
| **运行时模式** | `CONTEST_STAGE31_MODE=combined-fast-io` |
| **基础运行环境** | Python 3.11.18、`numpy 1.26.4`、`scipy 1.17.1`、`scikit-learn 1.5.2`、`joblib 1.6.0` |

---

## 二、目录结构

```text
正式版本/
├── README.md                       # 本说明文档（架构、复现、合规与实验归档索引）
├── Dockerfile                      # 独立构建 Dockerfile（与提交镜像环境等价）
├── Dockerfile.incremental          # 提交构建所用的增量 Dockerfile（核心 8 个更新模块）
├── requirements.txt                # 镜像内精确锁定的 Python 依赖清单
├── SHA256SUMS.txt                  # app/ 下全部 46 个文件的 SHA-256 核验清单
├── 模型配置_v5.4.txt                # 正式提交版本模型配置说明
├── swanlab_urls_v54.json           # v5.4 本地 10 轮复现同步至 SwanLab 的实验索引与指标
└── app/                            # 与正式提交镜像 /app 逐字节一致的完整运行代码
    ├── harness.py                  # SDK 1.0.5 CLI 入口（describe / train / predict）
    ├── p9_c_stage3_submission.py   # A/B/C 三任务统一路由入口
    ├── v50_families.py             # v5.4 三项工业漂移流模型族实现
    ├── aux_family.py               # 辅助模型族注册表
    ├── r27_aux.py                  # 辅助模型训练、合法融合与持久化管理
    ├── round_decision.py           # 客观指标对齐门控（Macro-F1 / RMSE）与漂移适应策略
    ├── p7_runtime.py               # 任务 A/B 运行时调度、零增量 WAIT 短路与早停机制
    ├── p7_submission.py            # 任务 A/B 训练与流式推理执行器
    ├── p9_c_stage3_harness.py      # 任务 C 单槽 AUX_ONLY 调度、血统链与 SHA-256 校验
    ├── stage3_qwen_advisor.py      # 宿主机模型网关诊断调用与回执记录
    ├── baselines/                  # 官方基线模型、数据读取与评估模块
    └── ...                         # 其余推理加速、血统校验与风险控制模块
```

*(注：镜像内 `/app/aux/` 为早期遗留的只读说明目录且环境变量 `CONTEST_AUX_MODE=off` 默认关闭；因 Windows NTFS 保留设备名限制未纳入 Git 路径，不影响代码运行与构建复现。)*

---

## 三、核心方法与工程设计

`v5.4` 在前期稳定基线（`zhixun-r32-p9-c-stage31:trial-20261129-final`）之上，结合多轮离线全流消融与平台试运行评测，针对三项工业漂移流任务分别完成了模型表示、门控策略与计算效率的协同优化：

### 1. 任务 A · 气体传感器漂移识别（`gas_v50_drift_adaptive`）
- **冷启动小样本阶段（`< 800` 样本）**：采用 256 维 `l2_row + z-score` 漂移不变表示与 `RBF-SVC / Cosine-KNN / LogReg` 概率集成，缓解初期小样本过拟合引起的阶段性退化。
- **多批次漂移阶段（`>= 800` 样本）**：构造 464 维传感器阵列漂移不变特征，引入基于样本到达顺序的近因加权（`recency_power=2.8, floor=0.35, SVC C=10.0`），并在累计验证高分饱和区（`>= 0.94`）启用安全漂移适应放行与高融合权重优先机制，确保后期漂移批次能够持续更新。

### 2. 任务 B · 轴承剩余寿命预测（`bearing_v50_phys_sqrt_ens`）
- **无源元数据（NO-META）安全设计**：不依赖任何外部或源元数据字段，仅根据授权训练集目标值的单调递减特征划分新增退化片段。
- **异构融合与近因适应**：在 `sqrt` 目标空间融合 **75% 等权双深度 102D 物理特征 HGB** 与 **25% 标准化截断（`[-6, 6]`）102D 物理特征 MLP（96, 48）**，对新增轴承片段施加 `2.0x` 近因权重，锁定辅助融合权重为 `1.00`，并移除易导致域外外推失真的高维特征。
- **全周期漂移响应**：启用 `delta_fit >= 30` 漂移适应放行条件，保证首轮即刻完成有效更新，且中后期新工况轴承到达后能够及时晋级。

### 3. 任务 C · 发动机剩余寿命预测（`engine_v50_verified_lin_ssm`）
- **指标严格对齐**：移除非考核辅助指标门控限制，消除 `sqrt` 目标空间变换偏差与非对称分位点偏置，统一采用纯线性 RMSE 目标（`identity` / `raw` 融合空间）。
- **三重 Cycle-1 因果物理安全门控线性 StreamSSM**：以 Physics-v2 104D 无状态线性 HGB + Ridge-RFF 为稳健底座，仅当流式样本同时满足以下三项因果物理判据时激活线性状态空间滤波：
  1. `g_start` 健康起点判据（`start_rul_lo=125.0`）：避免中后期截断窗口样本误激活状态累积；
  2. `g_mono` 单调退化方向判据：识别并隔离逆序轨迹；
  3. `g_smooth` 单周期平滑度判据（`maha <= 2.9, dh <= 0.19`）：识别并隔离降采样及乱序输入流。
- **单槽高效执行**：固定采用单槽 `AUX_ONLY` 调度及 100k 分层近期采样（45% 最新样本 + 55% 历史样本），避免无效候选切换与冗余计算；原生 Linux 容器下 N=1 流式推理延迟约 `0.31 ms/样本`。

---

## 四、云端实验记录（SwanLab 归档）

项目主页：**https://swanlab.cn/@ly5432528/zhixun-engine**

以下三条云端实验记录均为使用本目录 `v5.4` 源码在本地执行无元数据（NO-META）10 轮全流复现并同步上传的归档记录（索引文件见 [swanlab_urls_v54.json](./swanlab_urls_v54.json)）：

| 任务 | SwanLab 实验名称 | 云端直达链接 | 本地 10 轮复现摘要 |
| :--- | :--- | :--- | :--- |
| **任务 A（气体识别）** | `v5.4-final-taskA-gas-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/nhr3javt | 6 阶段均为正收益，`meanG=0.665`，`minG=+0.146`，`b7-10 Macro-F1=0.9950` |
| **任务 B（轴承寿命）** | `v5.4-final-taskB-bearing-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/s6ptgao1 | R1/R5/R8 均正常晋级，`val_RMSE: 479.63 → 457.81 → 445.81`，`Bearing3_5=16.45`，`ALL5=28.93` |
| **任务 C（发动机寿命）** | `v5.4-final-taskC-engine-10r` | https://swanlab.cn/@ly5432528/zhixun-engine/runs/tyrlfzmf | 6 项流式场景均为正收益：`FullOrd 54.70 (+16.9%)`、`2ndHalf 51.13 (+1.8%)`、`Sub5 63.32 (+5.0%)`、`RevOrd 60.88 (+7.5%)`、`Shuf 60.82 (+7.6%)`、`EndOnly 38.95 (+12.6%)`；N=1 与批推理最大偏差 `8.67e-07` |

---

## 五、一致性核验与复现命令

### 1. 核验仓库代码与提交镜像 `/app` 逐字节一致
```bash
docker run --rm --entrypoint python3 zhixun-v54:final-20261130 -c "
import hashlib, pathlib
root = pathlib.Path('/app')
for p in sorted(root.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and (len(p.parts) < 3 or p.parts[2] != 'aux'):
        print(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  app/{p.relative_to(root).as_posix()}')
" | diff -u SHA256SUMS.txt -
```

### 2. 离线只读容器接口协议验证
```bash
docker run --rm --cpus=2 --memory=4g --network=none --read-only \
  --tmpfs /tmp --tmpfs /workspace \
  zhixun-v54:final-20261130 describe
```

---

## 六、合规声明

- **数据合规**：所有模型训练与特征统计量拟合仅使用平台当轮授权的 `/data/train.jsonl`，评估与模型选择仅使用 `/data/validation.jsonl`，不使用任何外部训练数据，不存在任何标签或元数据泄漏。
- **继承合规**：每轮严格校验并继承官方 `/previous/checkpoint.npz`（完整核验 SHA-256 与优化器血统状态）。
- **网关调用合规**：每轮真实调用宿主机 `rnd.model()` 网关接口并完整记录非空 `model_call_ids`。
- **运行环境合规**：全程满足离线无网（`--network=none`）、只读根文件系统（`--read-only`）、仅写 `/workspace` 约束；在 `2 核 / 4 GiB RAM` 资源规格下完成 A/B/C 训练、流式预测与边界输入压测，产物文件数 ≤ 5、体积 ≤ 2.6 MiB，且不含任何硬编码密钥。
