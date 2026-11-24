# 智训引擎 (ZhiXun Engine)

面向工业场景的智能学习与模型自主进化系统。

## Development Environment

- Python 3.11.9
- Git
- Windows 11

## Architecture

- Core: Unified Harness
- Tasks: Gas Sensor Drift / Bearing Degradation / Engine RUL
- LLM: Qwen API
- Experiment Tracking: SwanLab
- Storage: SQLite

## Project Status

工程已建立本地 Git 基线，包含统一 Harness、三任务研究适配器和 SDK 容器入口。R18 有本地构建与验收记录，官方试运行结论以平台回执为准。工程的固定启动文件按 [恢复清单](fixed-runtime-resources.json) 使用受控制品恢复。R27 验收基线提交 `2799e70`（标签 `r27-accepted-2799e70`）；R28 在 R27 工程上继续，最终验收记录见 [R28 总说明与验收](docs/r28-uplift.md)（标签 `r28-accepted`，验收 PASS / A_SIMULATED）；R28 官方试运行交付与准入见 [R28 试运行准入报告](docs/r28-trial-admission.md)（READY，附残余风险；交付 TAR 摘要与平台操作见 [交付手册](deploy/R28_TRIAL_DELIVERY.md)）。R30 在 R28 提速版上把 R29 的三套按需训练实验合并为一个可关闭开关（`CONTEST_ON_DEMAND`），A/B/C 十轮本地验收与开关关闭对照均 PASS，见 [R30 准入报告](docs/r30-on-demand-admission.md) 与 [R30 交付手册](deploy/R30_ON_DEMAND_DELIVERY.md)（平台提交待队长确认）。

- [当前交付事实与历史勘误](docs/current-evidence.md)
- [R28 轴承长寿命误差攻关与发动机多模型优化](docs/r28-uplift.md)
- [R28 官方试运行准入报告](docs/r28-trial-admission.md)
- [R30 按需训练准入报告](docs/r30-on-demand-admission.md)
- [平台 SDK 入口与离线验收](platform_sdk/README.md)
- [部署入口、R30/R28 交付手册与候选记录](deploy/README.md)

## 工作目录边界

本仓库用于团队 GitHub 协作、Linux 验证和比赛系统提交，保留系统源码、运行配置、依赖声明、数据接口、验证脚本、测试，以及必要的部署与使用说明。

按用途划分文件：系统执行或 Qwen 决策所需的文件与图片留在本工程，不以扩展名区分。只供人阅读、汇报、答辩或开发辅助使用的实验报告、文献分析、操作教学、网页截图、人工结论模板和外部工具工作提示词放在创新赛资料目录。本机位置：

```text
D:\Users\1713810750\北京市“人工智能+”创新赛\配套材料\项目工作资料\
  SwanLab\
  提示词\
  数据审计与切分\
  实验报告\
```

上面是本机资料位置，不是运行代码中的固定路径。仅供人使用的报告通过 `--report-dir` 或 `ZHIXUN_REPORT_DIR` 接收外部输出位置；Linux 环境使用对应挂载路径。系统运行及 Qwen 决策所需的报告、摘要与图像仍写入工程运行目录。

- `configs/`：实际供系统读取的配置、协议版本、切分清单、Prompt和工具/上下文schema。
- `scripts/`、`tests/`：系统运行、数据校验、复现与部署所需工具。
- `docs/`：必要的系统接口、配置或部署说明；仅供人阅读的实验报告和教学素材放在外部资料目录。
- `logs/`、`outputs/`：系统产生的日志、状态、模型、指标、诊断摘要、图像、候选比较和决策历史。供后续执行或 Qwen 使用的文件保留在这里，不依赖外部人工报告；这些动态输出默认不提交 GitHub 或装入初始镜像。
- `.venv/`：本机虚拟环境，不随仓库共享或直接迁往 Linux；目标环境按依赖声明重建。

原始数据按配置引用本地目录或目标环境挂载点，不为共享仓库重复复制整套数据。模型制品是否允许随比赛包提交，按官方要求另行处理。

文件放在工程中与是否纳入 Git/镜像是不同决定。启动必需的固定资源和获准初始上下文按清单交付；需要迁移运行历史时另行保存一致性状态快照。

## R32 团队研发

参见 [团队启动 README](r32-team/README.md)。
