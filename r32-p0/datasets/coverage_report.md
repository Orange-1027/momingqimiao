# R32-P0 数据集构建覆盖报告（agent-data）

生成时间：2026-11-24T15:47:51+08:00　脚本：`build_datasets.py`　Schema：`r32p0-datasets-v1`

## 覆盖范围

- 数据协议：A（gas，10 batch/13910 行）、B（XJTU-SY，15 台/9216 文件）、C（C-MAPSS，train 160359/test 104897/RUL 707）。
- 协议版本：pre_R20_legacy 与 R20_high_utilization 分字段隔离；本数据集事实/样本均标注协议，不混算成绩。
- 实验轮次：D0–R31-P4 统一库（experiments 1491 / real 1143 / steps 11889 / candidates 9746 / qwen_calls 700，构建时点）。
- Qwen 调用：R31-P12/P2/P3/P4 真实 Gateway success 回执全部入索引；本数据只选用可解析 JSON 的成功回执，失败回执保留原始库。
- 专项评估：P3 9 + P4 25 原样结构化；新增 14 条 dev-only 候选。

## 数量与质量

- SFT：234 条（facts 74 / diagnosis 94 / feedback 66）；A+B 高质量 233 条；剔除 34 题重叠 + 已知缺陷后建议可训练 188 条。
- label_kind：{'raw_fact': 204, 'curated_label': 30}；quality_grade：{'A': 128, 'B': 105, 'C': 1}。
- 严格有效偏好对：4/4（无评估来源重叠 0 对）。
- 奖励记录：49（{'reward_definition': 5, 'counterfactual_reward': 4, 'opportunity_table': 2, 'reproducibility_evidence': 36, 'chain_reward_trajectory': 2}）。
- 评估题：34 + 14。

## 缺失与限制

- timeout/error 回执：30/17 条保留在原始库，未进入 SFT；未补造任何数据。
- R31-P2 早期部分 batch 只有有限响应，部分计划未执行（plan_unlinked），质量降为 B。
- 偏好对全部与 34 题来源重叠，训练前必须隔离；无重叠的严格对为 0。
- GRPO 低方差条件全满足的反事实：2 条，其余为单次执行。
- 官方评分脚本 Q07、SDK 字段映射、B 包标签解释待确认；本地口径不等于官方口径。

## 校验结果

- 结构/可追溯/时序/终测隔离/重叠声明：{"structure": true, "traceability": true, "temporal_leakage": true, "terminal_isolation": true, "eval_overlap_declared": true, "pair_validation": true, "eval_34_sha256": true}。
- 泄漏检查：True（errors 0 / warnings 6）。
- 报告：`checks/leakage_report.json`、`checks/eval_overlap_matrix.json`、`checks/pair_validation_summary.json`。

## 复现

```powershell
python build_datasets.py            # 全量构建 + 两个校验器
python build_datasets.py --incremental
python validate_pairs.py
python check_leakage.py
```
