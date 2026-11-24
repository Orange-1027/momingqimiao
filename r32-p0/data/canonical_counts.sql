-- R32-P0 统计口径（可复现）
-- 用法: sqlite3 r32p0_experiments.sqlite < canonical_counts.sql

-- 0) 总览
SELECT 'experiments_total', COUNT(*) FROM experiments;
SELECT 'experiments_real_industrial_training', COUNT(*) FROM experiments WHERE is_real_industrial_training=1;
SELECT 'experiments_with_full_trajectory', COUNT(DISTINCT experiment_uid) FROM experiments
  WHERE quality_grade IN ('Q2','Q3') AND experiment_uid IN (SELECT experiment_uid FROM steps);
SELECT 'steps_total', COUNT(*) FROM steps;

-- 1) 历史真实工业训练实验数量（按实验单元口径：chain/arm/run 各计 1）
SELECT round, COUNT(*) FROM experiments
  WHERE is_real_industrial_training=1 GROUP BY round ORDER BY MIN(round_index);
SELECT 'real_industrial_training_total', COUNT(*) FROM experiments WHERE is_real_industrial_training=1;

-- 1b) 真实工业训练（按任务 A/B/C 口径）
SELECT task, COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY task;

-- 2) 可恢复完整实验轨迹数量（Q2/Q3 且有 step 或容器完整）
SELECT 'recoverable_full_trajectory', COUNT(*) FROM experiments
  WHERE quality_grade IN ('Q2','Q3')
    AND (n_steps>0 OR extra_json LIKE '%"recoverability": "full"%');
SELECT quality_grade, COUNT(*) FROM experiments GROUP BY quality_grade;

-- 3) 有效知识条目数量
SELECT 'knowledge_items', COUNT(*) FROM knowledge_items;

-- 4) 高质量 SFT 候选样本数量
SELECT 'sft_candidates', COUNT(*) FROM dataset_samples WHERE dataset_role='sft';

-- 5) 严格有效的偏好候选对数量
SELECT 'preference_pairs_valid', COUNT(*) FROM preference_pairs WHERE valid=1;

-- 6) 独立合法评估状态数量
SELECT 'independent_legal_states', COUNT(DISTINCT parent_state) FROM eval_states;

-- 7) Qwen 后训练准入条件
SELECT 'qwen_calls_real_total', COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway';
SELECT 'qwen_calls_real_success', COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' AND status='success';
SELECT round, COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' GROUP BY round;

-- 8) 混淆风险检查
SELECT 'swanlab_runs', COUNT(*) FROM swanlab_runs;
SELECT 'swanlab_linked_to_experiment', COUNT(*) FROM swanlab_runs WHERE linked_experiment_uid IS NOT NULL;
SELECT 'mock_experiments', COUNT(*) FROM experiments WHERE experiment_kind='mock_run';
SELECT protocol, COUNT(*) FROM experiments GROUP BY protocol;
SELECT scope, COUNT(*) FROM experiments GROUP BY scope;
