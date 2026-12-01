# R32-P2 研发入口

`design.json` 冻结专家干预、上限与分组。`heldout.json` 为 C 的来源留出专项题。`development.json` 冻结 A R6 已见来源复跑。P1 的样本原始处置与冻结 SDK 文件不变。

- `run.py` 运行一条固定父路径。E 执行预登记首候选并有条件继续，S 只执行该首候选，X 比较等预算机制，R 复用强规则，Q0/QK/QL 分别是原始、检索、adapter。QL 从环境变量 `ZHIXUN_R32_P2_ADAPTER` 接收研究 sampler URI。模型调用遵循现有 `ZHIXUN_LLM_ENABLE_LIVE=1` 开关。A R2 从 `prepare_a2(directory, baseline, data)` 生成并以 `--a2-projection <directory>/r02` 传入，其他状态读取已存在的验证投影。A R6 已见来源的三个 Qwen 臂需要 `--development-eval`。
- `dataset.py` 从 A/B 实做回执和重新审查的方法构建研究数据。使用 `--root <R32-P2运行根> --prior <P1 verified-data> --historical <历史运行根> --output <新语料目录>`。
- `lora.py --dataset <已封存语料目录> --output <新适配器运行目录>` 按封存语料执行预算受限的 PyTRiO 研究 SFT。可用 `--download-only --output <已有适配器运行目录>` 恢复制品下载，无需重训。下载归档须保留在运行目录。
- `evaluate.py --run-root <R32-P2运行根> --knowledge <P1 knowledge.sqlite> --output <专项输出>` 跑专项选择题。严格 JSON 格式和内容在 `audit.py` 中独立计分。
- `screen_history.py <P1 verified-data> <输出JSON>` 对 P1 事件做训练价值筛选，保留原处置。
- `audit.py <R32-P2运行根>` 核验工件、数据投影、原始 Gateway 回执和完整矩阵，输出偏好、机会及奖励分析。
- `record.py <R32-P2运行根> --mode online` 按既定 SwanLab 研究配置发布汇总。

运行数据路径通过参数注入。脚本以每臂独立进程执行。输出中的原始 Qwen 回执、候选工件与适配器只属于研究运行目录。
