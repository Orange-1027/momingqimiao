# R32-P1 研发入口

本目录实现 R32-P0 冻结证据的复核、专家示范构建、R20 时序检索及 R31 固定父状态对照。冻结生产、R31 规划器和 P0 交付源文件保留原版本。

## 复现

使用具备 SQLite FTS5 的 Python 3.11 或更高版本。实验额外使用 R31 环境里的 NumPy、scikit-learn、psutil 和 PyTRiO。下列路径参数来自本机挂载。

```powershell
python -X utf8 r32-p1/build.py --p0 <冻结P0交付目录> --historical <历史实验目录> --output <新产物目录>
python -X utf8 r32-p1/knowledge.py <P0知识库.SQLite> <新产物目录>/knowledge.sqlite --cases <新产物目录>/released_cases.jsonl
python -m unittest discover -s r32-p1 -p 'test_*.py'
```

`build.py` 从 P0 SQLite 中已索引的 training.json 和受控轮次读取证据。运行需指向包含对应历史文件的挂载。输出目录必须是新目录。关系标为 `verified_round_membership_only` 时，散列证实原始回执属于该轮。轮次、候选执行和晋升分别检查。

`knowledge.py` 生成 SQLite 副本。运行时只查方法和有明确用途授权的先前事件摘要。具体经验必须具有冻结协议、准确的早期 FIT 与验证 ID、共享验证来源和兼容的工具菜单。原始 P0 条目可在离线接口查看。知识条目用于提出假设，候选仍经原 SDK 门控。

固定状态预注册见 `design.json`。对每个任务的每个臂启动独立进程，避免共享状态和硬件占用干扰。Qwen 臂使用已配置的 PyTRiO 研究 Gateway。规则臂使用 SDK 本地 ACK。

```powershell
$env:ZHIXUN_LLM_ENABLE_LIVE='1'
python -X utf8 r32-p1/run.py --historical <历史实验目录> --r30 <冻结R30归档> --knowledge <新知识库> --output <实验根>/matched/A/G2 --task A --arm G2
python -X utf8 r32-p1/verify.py <实验根>
```

方法与案例的 G2 扩展复跑存放在 `matched-cases`。使用不带 `--cases` 的库可复现方法卡消融。验证程序比较父制品散列、投影、预算和种子，并重算成功 Gateway 回执散列。报告目录由使用方显式指定。运行记录和数据库属于运行输出。
