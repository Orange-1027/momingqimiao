# R32-P3 并行研发接口

## 基线

所有研发分支从本共享提交建立，历史基线为 `e658784`。R20 固定协议、SDK、冻结 R30 父产物和已有 R32 资产继续使用原目录和散列。代码、合法数据和工件采用三个独立传输渠道。项目 Git 历史无本任务配置的远端时，可使用验收输出中的源码 bundle。

本批实验环境是 Python 3.14、NumPy 2.4.5、SciPy 1.17.1、scikit-learn 1.8.0、joblib 1.5.3 和 psutil 7.2.2。研究记录可用 SwanLab 0.10.5。PyTRiO 0.2.9 由原有研究环境提供，固定工业实验无需调用。跨平台差异记录为单独复现层，现有 `requirements.lock.txt` 按冻结工程用途使用。安装与启动路径由各电脑配置，数据和密钥不进 Git。

## 跑一次真实实验

1. 创建独立分支 `codex/r32-p3/<handle>-<topic>`，在执行前提交候选实现和实际用到的设计文件。
2. 挂载历史公开投影与 R30 归档。B/C 的投影入口为 `r31-p4/projections/<task>/rNN/`（同目录 release.json、train.jsonl、validation.jsonl）。A R5/R6 复用 `r31-p3/matched/rNN/G2` 的轮次回执和投影。A R2 用 P2 的 `prepare_a2` 生成前两轮合法投影。父归档要带 `<task>-on/initial`、目标前一轮 summary 与 state、选中候选目录及相应 R30 先前回执。R30 的原始运行档案保持只读。
3. 运行 preflight 确认协议、成员、文件散列、父工件和运行环境。当前例子只用 R20 high_utilization，所有终测文件保持隔离。
4. 以 `gas-study.json` 或 `stop-study.json` 的结构写研究臂。先登记诊断、预期假设、可测结果、选择理由、数据/模型/预算，再运行 SDK。每条臂产生一个团队命名空间实验 ID。对共享父和种子事先约定，独立重复用独立 ID 并声明复现目的。
5. `runner.py` 支持 R31 现有工具的一步候选、登记过的第二步候选及强规则。新模型可以在自己的分支适配 SDK 候选接口。自写训练入口可先执行 `ledger.py register <plan> --runs <runs>`，完成后用 `ledger.py finish --registration-dir ... --receipt ... --conditions ... --review ...` 接收同结构回执。保留真实失败和待修订结论。

```text
python -X utf8 r32-p3/preflight.py --task A --event 6 --historical <history> --r30 <R30-archive>
python -X utf8 r32-p3/runner.py --author <handle> --task A --event 6 --arm tree --design r32-p3/gas-study.json --historical <history> --r30 <R30-archive> --runs <runs>
```

## 交接和增量导入

```text
python -X utf8 r32-p3/transfer.py pack <evidence.zip> <runs/experiment/record.json> [...]
python -X utf8 r32-p3/transfer.py unpack <evidence.zip> <inbox>
python -X utf8 r32-p3/ledger.py ingest --db <working-experiments.sqlite> --base-db <P1/experiments.sqlite> <inbox/experiment/record.json> [...]
python -X utf8 r32-p3/review.py isolation --db <working-experiments.sqlite>
python -X utf8 r32-p3/catalog.py --db <working-experiments.sqlite> --base-kb <P1/knowledge.sqlite> --output <catalog>
```

首次导入复制 P1，之后按新封包追加，也可省略 `--base-db`。相同 ID 与字节散列重投幂等，冲突 ID 拒绝。不同 ID 的相同语义签名归为重复组，原记录和复现成本仍保留。组键和来源保护基于任务、逻辑事件、训练/验证成员、父工件、原始来源组及继承链。隔离审核发现跨分区重叠时先修正分组，保留历史评估用途。开发臂、来源留出与独立验证分别记录。

每次交接包括 Git 提交、证据 ZIP、法定可共享的模型工件清单和本次复现结论。证据 ZIP 只打包密封的记录。数据和工件另走队内已有授权渠道，发送双方核对字节 SHA-256。模型清单包含候选主件、辅助件、配置、SDK 输入要求、实际选择与许可状态。缺少授权的权重只同步清单和散列。Gateway 原始回执仅在合法授权范围另行传输。共享前审查记录中的字段是否可以在团队间流转。

`record.py --db <working DB> --links <new JSON>` 记录 SwanLab 汇总。用 `review.py swanlab --db ... <links>` 绑定 bundle/run/step。用 `review.py review --db ... <review.json>` 追加同行审查。审查文件包含 bundle_id、reviewer、technical_conclusion、risk_boundary、next_hypothesis 和 disposition。建议值是 development_only、needs_evidence、holdout_only、rejected。导出的示范和偏好、奖励默认进入审查队列。知识增量写入 P1 兼容数据库的 `p3_knowledge_candidates`，供后续审核。只有单独通过权限、时间和来源审核的知识才能走运行时检索。

记录工具将模型机制配对和 Qwen/LoRA 配对分开。实际在役主指标使用 SDK 选中产物，候选分、风险门控、资源成本、逐类/逐设备/逐 FD 与最差组同时记录。停止反事实必须复核相同首候选、合法信息、机会和预算。工件与日志保留在运行目录。
