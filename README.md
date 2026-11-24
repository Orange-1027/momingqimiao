# 智训引擎 · 工业模型自主训练与安全部署

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB)](r32-team/requirements.lock)
[![SDK 1.0.4](https://img.shields.io/badge/Frozen%20SDK-1.0.4-2563EB)](deploy/R30_ON_DEMAND_DELIVERY.md)

工业传感器会随时间、设备与工况变化，固定模型可能在少数类别、长寿命设备或新工况上积累风险。智训引擎基于竞赛的公开开发流，围绕三类工业任务实现可复现的监测、训练、验证和部署决策。

| 任务 | 预测目标 | 验证重点 |
| --- | --- | --- |
| A · 气体识别 | 六类传感器气体分类 | 固定六类 Macro-F1、逐类召回及配对风险 |
| B · 轴承 | 剩余寿命，分钟 | RMSE、最差设备、长寿命分层及严重高估 |
| C · 发动机 | 剩余寿命，循环 | RMSE、NASA 惩罚、逐工况风险及严重高估 |

## 系统架构

```mermaid
flowchart LR
    D["R20 已授权 FIT 和公开验证"] --> H["Harness / SDK"]
    P["父模型与训练状态"] --> H
    H --> M["表现评估、漂移与机会识别"]
    M --> G["冻结规则或研发 Qwen 规划"]
    K["经过审核的历史方法和先前事件"] --> G
    G --> T["候选训练：MLP、树、集成与辅助融合"]
    T --> V["同父配对验证、风险和资源门"]
    V --> S["SDK 选择在役模型并保留恢复状态"]
    V --> F["结构化反馈和有预算的修订"]
    F --> G
    S --> E["密封回执、SwanLab、专家数据审查"]
```

Harness 管理数据时序、训练预算和候选工件。部署选择由既定门控决定，合格后才更新在役状态。冻结按需策略提供规则路径；研发路径接入 Qwen 规划、序贯反馈、合法历史检索和辅助模型注册。历史案例按逻辑轮次及权限过滤，专家示范与同父反事实进入审查队列。

## 实验结果

本表来自 R20 公开开发数据，在相同父模型与验证投影下比较保留原模型、专家候选和冻结强规则。各任务使用各自量纲。

| 开发状态 | 固定父模型 | 专家在役 | 强规则在役 |
| --- | ---: | ---: | ---: |
| A R6 · Macro-F1 ↑ | 0.703578 | 0.873325 | 0.929672 |
| B R8 · RMSE（分钟）↓ | 394.775100 | 394.775100 | 394.775100 |
| C R7 · RMSE（循环）↓ | 51.006912 | 47.131504 | 47.131504 |

Windows Python 3.11 完成 9 个格点，Linux 容器在 2 核、4 GiB 下完成 6 个格点，公共格点在役结果一致。A 的辅助树试验出现候选 F1 提升而乙醇召回门控失败。逐臂指标、风险和工作量见 [SwanLab 实验](https://swanlab.cn/@zhixun-momingqimiao-2026/zhixun-engine/runs/0n49176s/chart) 和 [验收口径](docs/contest-source.md)。

**Qwen 后训练**已完成真实 Qwen3.8-27B LoRA 的训练、导出、下载和服务回载。26 条 A/B 样例、4 个优化步的研究验证了管线。在已测 A/C 开发状态，adapter 与原始 Qwen 的在役主指标持平。C 属于训练来源留出，独立泛化仍待验证。冻结规则继续提供生产参照。

## 快速启动

使用 Python 3.11。Windows（含历史 AUX 路径的检出方式）、WSL/Linux、授权投影与父模型的准备方法见 [团队启动](r32-team/README.md)。

```sh
python -m pip install -r r32-team/requirements.lock
python -m pip check
docker build -t zhixun-r32-team:py311 r32-team
docker run --rm --cpus 2 --memory 4g zhixun-r32-team:py311
```

得到团队批准的挂载后，用两条命令运行 C 的公开开发对照。尖括号是本机路径占位符。

```text
python r32-p3/preflight.py --task C --event 7 --historical <mount>/history --r30 <mount>/r30
python r32-p3/runner.py --author local --task C --event 7 --arm rule --design r32-team/design.json --historical <mount>/history --r30 <mount>/r30 --runs <runs>
```

打包源码使用 `python scripts/package_contest_source.py --ref HEAD --output <source.zip>`。正式生产构建入口见 [冻结镜像工程说明](deploy/R30_ON_DEMAND_DELIVERY.md)。

## 目录导航

| 位置 | 职责 |
| --- | --- |
| [src/zhixun_engine](src/zhixun_engine) | Harness、漂移、实验、证据与模型适配 |
| [platform_sdk](platform_sdk) | 竞赛 SDK、训练预测入口、行业候选、门控与恢复 |
| [configs](configs) · [scripts](scripts) | 冻结数据协议、模型配置、评测、复现及训练工具 |
| [r32-p1](r32-p1) · [r32-p2](r32-p2) | 历史知识许可、专家数据及 LoRA 研究 |
| [r32-p3](r32-p3) · [r32-team](r32-team) | 预登记、实验交换、审查、Python 锁定及团队环境 |
| [deploy](deploy) · [tests](tests) | 交付配置、SDK 回归及验收 |

团队同步规则见 [贡献指南](CONTRIBUTING.md)，第三方组件见 [来源和许可说明](THIRD_PARTY.md)。
