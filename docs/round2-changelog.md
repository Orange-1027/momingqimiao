# 第二轮修改清单（2026-11-12 下午）与交付变化

本文件是 2026-11-12 下午第二轮工作的变更台账：新增/修改文件、配置与协议、依赖、
失败记录与保留证据、DEFERRED 清单。T7/T8/T9/T10/T12 已完成并纳入证据；
T11（d2-hetero）与 T13（d3-closedloop 真实 run）进行中，收到 unlock 后由 T5 更新为最终版。

证据类别口径沿用 `A_SIMULATED` / `SYNTHETIC_ONLY` / `MOCK_PLATFORM` / `PLATFORM` 四类定义
（见 `docs/requirements-trace.md` 第一节）；本轮新增运行均为本地离线证据（`PLATFORM` 仅指
既有 17 条 SwanLab 记录，本轮零云端写入）。

## 0. 本轮口径冻结（两处冻结决定 + 指标命名冻结）

以下三项对 `docs/requirements-trace.md`、`docs/delivery-index.md` 与本文件同时生效，
后续复述不得改写（除非提升协议/口径版本并重新登记）。

### 0.1 发动机 dev 事件清单冻结

- **权威设计**：发动机开发流以 `configs/data_splits/rul.json` 的 `streams/dev/events` 为准
  —— 12 个 dev 事件 `rul-dev-01..12`；同文件另有 gate 2 个事件、final 4 个事件，共 18 条 arrival_sequence。
- **既有对照构造**：T3 的 8 个整机事件（`dev_D1..D8`，FD002/FD004 各 4 组）是既有对照构造，
  不是新的权威事件清单；它与 12 事件设计的关系是「更粗的整机分组对照」，只用于官方 checkpoint
  接续/小预算训练的对照报告，不改变 `configs/data_splits/rul.json` 的权威角色。
- 引用要求：后续窗口/诊断/异构对照若使用 8 事件，必须标注「既有对照构造」并说明与 12 事件设计的对应关系。

### 0.2 轴承目标冻结

- **冻结目标**：轴承任务按官方包的 **34 维特征→分钟级 RUL 回归**（`target_unit=minutes`；
  RMSE/MAE、逐设备/最差设备、高估率）冻结。
- **偏差说明保留**：旧手册/旧配置的「正常/早期退化/严重退化三分类」设计不再作为交付目标，
  只作为历史偏差说明保留；可与 34 维 RUL 回归并列引用，但不得冒充当前目标。
- 依据：`configs/data_splits/bearing.json` 与官方 `cpu-b-rul-20261110-v1` 任务包；轴承 3_5 保持未读。

### 0.3 气体指标命名冻结

气体诊断/晋升后监测统一使用以下名称与公式（`metric_policy_id=gas-fixed6-r2` 之下）：

| 冻结名称 | 公式 | 说明 |
|---|---|---|
| `support_share_c4` | `support(class4) / n_samples` | 真值支持占比；**占比 ≠ 精确率** |
| `precision_c4` | `true_positive(class4) / predicted_support(class4)` | 精确率；分母为 0 时不可判（null+reason），不得按 0/1 补齐 |
| `false_alarm_rate_c4` | `(predicted_support(class4) - true_positive(class4)) / (n_samples - support(class4))` | 误报率；分母为真值非 class4 样本数；缺支持时不可判 |

r2 实测参照（E2 现役；dev-03=batch5 → dev-04=batch6）：`support_share_c4` 23.35% → 1.26%；
`precision_c4` 95.45% → 5.59%；`false_alarm_rate_c4` 1.32% → 17.83%。
dev-04 的 **405 条 class4 误报中 399 条真值为甲苯（class6）**——乙醛误报主要来自甲苯被错判为乙醛。
复述时不得把「占比」或「误报率」写成「精度」。

## 1. 依赖变化

| 项 | 变化 | 版本/位置 | 校验 |
|---|---|---|---|
| 主环境 `.venv` 新增 | **xgboost==3.2.0**（Lead 装入；pip 缓存可用） | `requirements.lock.txt` `[ENV main]` 44 个包 | `scripts/verify_dependencies.py` → PASS（main 44/44） |
| 官方 worker `.venv-d01` | 不变 | 仍为 3 包（numpy==1.26.4、pip、setuptools） | PASS（worker 3/3） |
| Python | 不变 | 主/worker 均 3.11.9 | PASS |
| 锁定时间 | 2026-11-12T05:42:02Z（北京时间 13:42） | 两段 `locked_at_utc` 同步刷新 | — |

## 2. 新增/修改文件清单（T7/T8/T9/T10/T12 已完成；T11/T13 进行中）

| 类别 | 路径 | 说明 |
|---|---|---|
| 新依赖 | `requirements.lock.txt` | 新增 xgboost 3.2.0（主环境 44 包；worker 3 包不变） |
| 学习/证据层（新模块） | `src/zhixun_engine/learning/__init__.py`、`src/zhixun_engine/learning/drift.py`、`src/zhixun_engine/learning/reference.py`、`src/zhixun_engine/learning/gate.py` | 漂移/参照/门控证据处理模块（本轮新增 `learning/`） |
| 数据源接口 | `src/zhixun_engine/harness/data_source.py`、`scripts/run_data_source_acceptance.py`、`scripts/run_unified_harness_ds.py`、`docs/data-source.md` | T7：启动只读清单、两阶段解析、四类反馈、访问审计、恢复 |
| 诊断 | `src/zhixun_engine/tasks/gas/diagnostics.py`、`scripts/run_gas_batch56_diagnosis.py`、`configs/diagnostics/gas_reference.json`、`docs/gas-diagnostics.md` | T8：批5→6 诊断、31 证据 ID、指标命名冻结落地 |
| 窗口/趋势 | `src/zhixun_engine/tasks/engine_rul/window.py`、`src/zhixun_engine/tasks/bearing/trend.py`、`scripts/run_engine_window_diagnosis.py`、`scripts/run_bearing_trend_diagnosis.py`、`docs/historical-windows.md` | T10：30 周期因果窗口、跨快照趋势、恢复一致性 |
| 证据解释 | `src/zhixun_engine/harness/drift_explainer.py`、`scripts/run_drift_explainer_demo.py`、`configs/llm/explanation_schema.json`、`scripts/run_drift_explainer_demo.py`、`docs/drift-explainer.md`、`tests/unit/test_drift_explainer.py` | T9：白名单证据解释与结构化提案（35/35 checks；已完成） |
| 回放选择 | `src/zhixun_engine/tasks/gas/replay_selection.py`、`scripts/run_gas_replay_selection.py`、`docs/gas-replay-selection.md` | T12：单变量 DEV_CONTROL 回放选择（REJECT） |
| 测试 | `tests/unit/test_data_source.py`、`tests/unit/test_gas_diagnostics.py`、`tests/unit/test_gas_replay_selection.py`、`tests/unit/test_drift_explainer.py`、`tests/unit/test_learning_gate.py` | 各任务合成夹具测试 |
| 异构对照 | `src/zhixun_engine/tasks/gas/xgboost_model.py`（及 tasks/bearing|engine_rul 树回归模块，按实际文件）、`scripts/run_gas_xgboost_comparison.py`、`scripts/run_bearing_tree_comparison.py`、`scripts/run_engine_tree_comparison.py`、`docs/hetero-comparisons.md`、`tests/unit/test_hetero_models.py` | T11：气体 XGBoost / 轴承树回归 / 发动机单周期 vs 30 周期（13/15/17 checks；已验收） |
| 闭环监测回滚 | `src/zhixun_engine/harness/gas_closedloop_monitor.py`、`scripts/run_gas_closedloop_monitor.py`、`configs/data_splits/gas_closedloop_monitor_r1.json`、`docs/gas-closedloop-monitor.md`、`tests/unit/test_gas_closedloop_monitor.py`、`tests/unit/test_learning_gate.py` | T13：闭环+晋升后监测/告警/回滚（26/26 真实 DEV_REPLAY + 14/14 合成回滚；已验收） |
| 交付文档 | `docs/requirements-trace.md`、`docs/delivery-index.md`、`docs/round2-changelog.md` | 本轮口径冻结、证据扩写、依赖变化、修正记录 |

## 3. 本轮运行清单（T7/T8/T9/T10/T12 已验收；T11/T13 进行中）

| 任务 | 运行族 | run-id | 关键指标 | checks | 状态 |
|---|---|---|---|---|---|
| T7 数据源接口 | `outputs/experiments/d2-datasource/` | `d2-datasource-acceptance-20261112`（16/16）、`unified-ds-mock-20261112`（11/11）、`unified-ds-real-20261112`（11/11）；汇总 `summary.json` | 启动/未来批打开 0；封存前标签拒绝；篡改封存失败；3 中断点 exit=70+resume 等价；四类反馈（score_only 训练 blocked） | 16/16、11/11、11/11 PASS | 已验收 |
| T8 诊断 | `outputs/experiments/d2-diagnosis/` | `gas-diagnosis-batch56-20261112T062743Z-08e2e49c`（31/31；首跑 `...T062703Z-bfd7c96f` 30/30 superseded） | 31 个证据 ID 逐位复算一致；batch5 STABLE / batch6 DEGRADED（precision_c4 5.59%、false_alarm_rate_c4 17.83%） | 31/31 PASS | 已验收 |
| T9 证据解释 | `outputs/experiments/d2-explain/` | `d2-explain-20261112T070504Z-ea9df0e5`（35/35） | 四场景+负向/边界；T8 证据 ID 绑定；MockProvider 零网络；确定性复跑一致 | 35/35 PASS | 已验收 |
| T10 窗口/趋势 | `outputs/experiments/d2-windows/` | `engine-window-20261112T063828Z-f7c0d602`（25/25；3 次 FAILED + 1 次 INCOMPLETE 保留）；`bearing-trend-20261112T061036Z-b4ad2c53`（14/14） | 12 事件权威/529 整机/119,204 窗口/短前缀 15,341/恢复等价；轴承 12 根/8,711 快照按整根分组 | 25/25、14/14 PASS | 已验收 |
| T11 异构对照 | `outputs/experiments/d2-hetero/` | `gas-xgb-20261112T073053Z-0bea8f06`（13/13）、`bearing-tree-20261112T072544Z-80a7a8b5`（15/15）、`engine-tree-20261112T073327Z-49d340d8`（17/17） | 气体 XGB 0.6463<full-layer 0.6841（不采纳）；轴承 RMSE −8.10% 但 1_4 +26.15%/审计高估 +11.54pp → NOT_COMPETITIVE；发动机 30 周期摘要 −26.79% 但比官方 MLP 单周期 +18.8% → KEEP | 13/13、15/15、17/17 PASS | 已验收 |
| T12 回放选择 | `outputs/experiments/d2-gas-replay/` | `gas-replay-20261112T062958Z-9e3a0833`（17/17，预注册 `sha256:688d2378…`；前两次 15/16、16/16 superseded） | 两臂 FPR≈0 导致 Δ≤−5pp 不可达、处理臂未改善 → **REJECT/不建议采纳** | 17/17 PASS | 已验收（REJECT） |
| T13 闭环监测回滚 | `outputs/experiments/d3-closedloop/` | `gas-closedloop-20261112T073411Z-412f22d6`（26/26，DEV_REPLAY）、`synth-rollback-20261112T070747Z-60be12ba`（14/14） | 逐批 E0→E2（0.5939→0.5939、0.4893→0.4893、0.5225→0.8028、0.3228→0.6071、0.3267→0.6118、0.2664→0.3187）；D4 双告警但回滚条件不满足→记录并继续；无 ROLLBACK 执行（预算保留）；batch9/10 打开 0 | 26/26、14/14 PASS | 已验收 |

## 4. 失败记录与保留证据（T7/T8/T9/T10/T12 已完成）

- **保留的失败/不完整运行**（不删除、不改写，均在 `pending-sync` 中标记 superseded/run_status）：
  - `outputs/experiments/d2-windows/engine-window-20261112T061058Z-f3349903/result.json` —— FAILED；
  - `outputs/experiments/d2-windows/engine-window-20261112T063426Z-1d4c10ff/result.json` —— FAILED；
  - `outputs/experiments/d2-windows/engine-window-20261112T063703Z-f9fea05e/result.json` —— FAILED（结果保留作调试证据）；
  - `outputs/experiments/d2-windows/engine-window-20261112T061201Z-03753cd4/` —— INCOMPLETE（无 result.json，按 plan 证据登记）；
  - `outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062703Z-bfd7c96f/` —— 30/30 首跑，被 08e2e49c 取代；
  - `outputs/experiments/d2-gas-replay/gas-replay-20261112T062101Z-c4a113d2/`（15/16）、`...T062558Z-40597240/`（16/16）—— 被 9e3a0833 取代。
- T12 结论为 **REJECT**（不是系统失败）：两臂评估批 FPR 为 0 或很低，预注册 ΔFPR≤−5pp 数学不可达；处理臂未改善，
  保留为「不建议采纳」的诚实负结果。
- T9 的 Provider 超时/非法建议场景走规则回落并留痕（见 `outputs/experiments/d2-explain/` 的 scenarios 与 audit）。
- T11/T13 的失败/拒绝/回退记录在各自完成后补入（当前进行中）。

## 5. 文档修正记录

- **2026-11-12 下午**：T1 气体 r2 此前在部分文档被误写为「同批晋升与回滚各一次」，
  实为 **1 次晋升（`promotions[0].allowed=true`）、1 次回退检查未触发
  （`rollbacks[0].triggered=false`，code=ROLLBACK_NOT_TRIGGERED）**；旧域保持 Δ=+0.165958 不变。
  依据 `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json`。
- **2026-11-12 下午**：依赖锁更新（xgboost 3.2.0）；新增本轮口径冻结（发动机 12 事件权威、
  轴承 34 维分钟 RUL、气体类 4 指标命名）。

## 6. DEFERRED 清单（本轮不承诺交付，如实标注）

1. 真实平台提交、正式回执与 10 轮真实计次：无正式 SDK 许可，本轮零云端/零真实平台。
2. 真实 PyTRiO/Qwen 调用：本轮用 MockProvider；2026-11-13 联调清单另行承接。
3. Linux/WSL/镜像构建与 4 核 8 GB 资源限额实测：后续交付项。
4. 隐藏 B 包评测流：不可获取，不伪造。
5. batch9/10、轴承 3_5、发动机 locked test/RUL：保持未读，不进入任何训练/评估。
6. 官方评分脚本、静态基线实现与《实验记录规范》全文：待官方提供。

## 7. 自检结果（中间态，最终轮更新）

| 检查 | 当前结果 |
|---|---|
| 依赖锁（xgboost 已入锁） | PASS（main 44/44、worker 3/3；锁生成 2026-11-12T05:42:02Z） |
| 离线导出（含本轮新运行与 superseded 标记） | PASS：派生记录 **90 条**、覆盖 14 族、0 条 incomplete、1 条按请求排除；交付路径 **162/162** 存在；`checks.json` 全 PASS、脱敏 PASS、零云端写入 |
| 交付路径自检 | PASS（`delivery-manifest.json` **176/176** 路径存在） |
| 全量单测 | 最终 **384 项 OK（skip 6）**；`tests.unit.test_delivery_evidence` 24/24 OK |
| T11/T13 只读资源复核 | PASS（`outputs/experiments/d2-evidence/round2/resources.json`，5 个运行，不重跑） |
| 零云端写入 | PASS（本轮保持零云端写入） |
| batch9/10、3_5、locked test/RUL 未读自检 | PASS（各任务 checks 内断言；T7 真实只读 batch3→4；T10 发动机 test/RUL 与 3_5 未读） |
