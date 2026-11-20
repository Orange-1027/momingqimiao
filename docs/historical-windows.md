# 历史窗口与趋势诊断（T10 / task-8）

本文档对应共享任务板 **task-8**：补上发动机 30 周期历史窗口、轴承跨快照趋势诊断，
以及给闭环任务（T13）使用的气体整批时序参照。**证据类别 `A_SIMULATED`；不训练、不预测
（除官方 checkpoint 单周期推理做残差诊断）、不晋升；不得外推为 `B_OFFICIAL`。**

- 仓库：`D:/zhixun-engine`；数据根与基线根分别由 `--data-root`/`ZHIXUN_DATA_ROOT` 与
  `--zip-dir`/`BASELINE_ROOT` 注入，脚本不写死本机路径。
- 官方模型执行（仅发动机单周期残差）在 numpy 1.26.4 的 `.venv-d01` worker 内完成；
  主环境 `.venv` 只做窗口/趋势分析与指标汇总。

## 0. 本轮 Lead 冻结的三项口径（写作依据）

1. **发动机事件清单**：本轮统一以 `configs/data_splits/rul.json` 的 `streams.dev`
   （**12 事件**）及其 `roles`/`arrival_sequence` 为权威设计。T3 使用的 8 个整机事件
   （FD002 222–260 / FD004 212–249 四批 + FD001 86–100 审计 + FD003 86–100 门控，来自
   `configs/m0/manifest.v1.json` simulation.C）是**另一套已有对照实验的事件构造**；
   两者版本不同、**不可混用或互相替换**。本文 all engine 数字均标注所用版本：
   `configs/data_splits/rul.json streams.dev (12 events) / zxe-data-split/2026-11-11-r3`。
2. **轴承目标**：官方包 `cpu-b-rul-*` 实为 **34 维 → 分钟 RUL 回归**（与手册的退化分类
   设计不同）；本轮冻结为"回归"（与 T3 一致），**不再把三分类健康标签放进正式路径**。
   B-RUL 标签来源保守登记 `draft`（见 `docs/three-task-training.md` §2）。
3. **指标命名**：气体漂移/诊断专用 `support_share_c4` / `precision_c4` /
   `false_alarm_rate_c4`（Lead 冻结）；**本文件发动机/轴承诊断不使用这三个口径**，
   发动机用 RMSE/MAE/overestimate_rate/positive_error_p95（cycles），
   轴承用同口径（minutes）。

## 1. 发动机：30 周期因果滑窗（rul.json 设计）

### 1.1 冻结窗口规格（`configs/data_splits/rul.json` windowing）

| 项 | 值 | 实现位置 |
| --- | --- | --- |
| 窗口宽度 | `width_cycles=30` | `src/zhixun_engine/tasks/engine_rul/window.py` |
| 步长 | `stride=1` | 同上 |
| 最小前缀 | `min_prefix=1`（cycle1 起每周期出窗） | 同上 |
| 因果 | `causal_only`：窗口只含 `cycle<=t` | `Window` 构造校验 |
| 不跨整机 | `no_cross_unit`：窗口按整机 key 分组 | `WindowStateManager` 按 unit_key 隔离 |
| 短序列 | 用已有前缀，不填充未来值；记录 `valid_len`/`is_short` | 统计只用有效行 |
| 跨批状态 | 每台最多保留 **29** 个已见周期尾部 + hash | `WindowStateManager.state_json/save_state/load_state` |
| 摘要维度 | 单周期 24 维；30 周期摘要 **170** 维（24 特征×7 统计 + valid_len + is_short） | `summary_vector` |

事件定义（权威版本）：`rul.json streams.dev` 12 事件，按到达序：

| order | event | 整机范围 | fit_eligible_from_round |
| --- | --- | --- | --- |
| 1–6 | rul-dev-01..06 | FD002 train 1–43 / 44–86 / 87–129 / 130–172 / 173–215 / 216–260 | 1..6 |
| 7–12 | rul-dev-07..12 | FD004 train 1–42 / 43–84 / 85–126 / 127–167 / 168–208 / 209–249 | 7..12 |

本轮诊断数据角色：`init_valid=FD001 train 61–80`（20 台）+ 上述 12 事件（509 台），
共 **529 台 / 119204 周期**。`init_fit`、`candidate_gate`（FD003 1–100）、
`old_domain_audit`（FD001 81–100）、`locked_final`（官方 test 707 + RUL_FD00x）
**不进入窗口诊断**；官方 test/RUL 真值文件从未读取（checks 内验证只读 `train_FD00x.txt`）。

### 1.2 结果（canonical run）

Run：`outputs/experiments/d2-windows/engine-window-20261112T063828Z-f7c0d602`
（`result.json`/`checks.json`/`plan.json`/`tables/`/`recovery/`；checks 全 true）。

- 窗口：**119204 个** = 529 台 × 各台每周期 1 窗；短前缀 15341 个（valid_len 1..29 各 529 个），
  全长 30 的窗口 103863 个；`valid_len` 直方图 `1→529, 2→529, …, 29→529, 30→103863`。
- 因果/不跨机/不填未来值：逐窗校验通过（`causal_windows_only`、`no_cross_unit_windows`、
  `short_prefix_uses_existing_prefix_no_fill`、`valid_len_equals_min_width_cycle` = true）。
- 跨批拼接 ≡ 完整历史：把每台周期切成 `[1,5,24,剩余]` 人工投递子批，逐机窗口结构摘要
  与一次性完整历史一致（聚合 digest 相等）。
- 断点恢复：多机状态管理器 phase1（每台前 12 周期）→保存→重载→phase2；
  - 保存/加载往返状态 hash 一致（`save_load_roundtrip_ok=true`）；
  - phase2 后最终状态 hash == 连续运行 == 完整历史尾部 hash（`final_state_consistent=true`）；
  - 恢复后逐机窗口摘要 == 完整历史（`windows_equal_to_full_history=true`）；
  - 同批重复输入被拒绝（`duplicate_phase1_replay_rejected=true`，游标不重复推进）；
  - 每台尾部 ≤29（`tail_bound_ok=true`），529 台全部比较。
  - 状态 hash：`25f148be70338ace7c254d2dec30e198a1de1a2224c4a90a579d7461f9327961`
    （`recovery/state_after_phase1.json` + `recovery/consistency.json`）。

单周期残差（官方 C checkpoint，单位 cycles；e=预测−真实，e>0=高估）：

| 分组 | n | RMSE | MAE | overestimate_rate | overestimate_p95 |
| --- | --- | --- | --- | --- | --- |
| overall | 119204 | 54.392 | 39.874 | 0.5399 | 73.361 |
| init_valid（FD001 61–80） | 4196 | 52.789 | — | 0.5708 | 76.490 |
| dev_stream（12 事件） | 115008 | 54.450 | — | 0.5387 | 73.196 |
| FD001 | 4196 | 52.789 | — | — | — |
| FD002 | 53759 | 45.777 | — | — | — |
| FD004 | 61249 | 61.054 | — | — | — |

按窗口有效长度分桶（**短前缀诊断对照**）：

| 窗口 valid_len 桶 | n | RMSE | overestimate_rate | overestimate_p95 |
| --- | --- | --- | --- | --- |
| `prefix_1_9`（cycle 1–9） | 4761 | **85.220** | 0.1414 | 25.467 |
| `prefix_10_29`（cycle 10–29） | 10580 | **76.638** | 0.2123 | 40.202 |
| `full_30`（cycle ≥30） | 103863 | **49.641** | 0.5915 | 76.042 |

事实：早期周期（短前缀）单周期预测误差显著更大（RMSE 85.2/76.6 vs 49.6），
但高估率更低（14.1%/21.2% vs 59.2%）——历史不足与"晚预测"风险的方向不同，
不能只看总体 RMSE；这也说明 30 周期摘要（含均值/斜率）与单周期输入信息量不同（见 §1.3）。
按工况（6 个确定性分箱）：RMSE 53.56–55.66，overestimate_rate 0.489–0.616，
overestimate_p95 64.4–81.6；按事件：RMSE 41.23（rul-dev-05）～69.02（rul-dev-11）。
事件/工况完整表在 `tables/residual_by_group.json`。

### 1.3 单周期输入 vs 30 周期历史摘要（只做事实对照）

| 项 | 单周期输入 | 30 周期历史摘要 |
| --- | --- | --- |
| 维度 | 24（settings 3 + sensors 21，官方顺序 sensors→settings） | **170** = 24 特征 × {mean,std,min,max,last,slope,delta_first_last} + valid_len + is_short |
| 窗口数 | 119204 | 119204 |
| 与真值 RUL 的 Pearson 相关（按特征） | 24 个特征各自 last 值 | window mean 在 **22/24** 特征上 |corr| 高于单周期 last；window slope 在 **17/24** 特征上更高 |
| 摘要增益最大的特征（index:Δ|corr|） | — | 13: +0.092、10: +0.077、15: +0.058、3: +0.055、2: +0.043 |

注：以上只是特征/诊断事实，**不是模型对照**；单周期 vs 30 周期摘要的模型对照由 task-11
用本模块 `window.py`/`summary_vector` 另做（本 run 不训练任何模型）。

### 1.4 资源

| 项 | 值 |
| --- | --- |
| 全流程墙钟 | 64.2s（含 119204 行特征请求/预测、3 条窗口路径与恢复验证） |
| 预测 worker 墙钟 | 28.1s；模型 predict 0.835s |
| 预测 worker 峰值 RSS（psutil 20ms 采样） | 332.3MB（worker 自报 349.2MB） |
| 分析进程峰值 RSS | 660.8MB（119204 行记录 + 窗口摘要累加器；未驻留全部窗口矩阵） |

## 2. 轴承：跨快照趋势诊断（同整根轴承、可比工况内）

### 2.1 冻结目标与数据边界

- 官方包 `cpu-b-rul-20261110-v1` = **34 维 → 分钟 RUL 回归**（`task=regression`,
  `target_unit=minutes`, 24 隐单元）；本轮冻结为回归，**不使用三分类健康标签**
  （与手册退化分类设计的偏差保留登记）。B-RUL 的 `status=draft` provenance 见
  `docs/three-task-training.md` §2。
- 数据：官方 B 包内公开 JSONL 全部 8711 行（init_fit 9 根/7032 行 + init_valid 3 根/1679 行）。
  `Bearing3_5` 不在包内公开数据且锁定——本脚本不构造其路径、不读取。
- 趋势只在**同一根轴承内部**跨快照计算（按整根分组，不跨轴承拼接）；不同轴承只在
  **同一振动工况内**做并列统计，不跨工况汇池。快照数 <50 的轴承标 `INSUFFICIENT_SUPPORT`，
  其数值只作记录、不进入工况汇池统计（本轮 Bearing2_4=42 快照属此类）。
- 包内无显式包络特征：以 `spectral_rms` 与 `band3_energy_6k_12k` 作为高频/包络能量**代理**，
  产物中 `envelope_proxy=true` 标注。

### 2.2 结果（canonical run）

Run：`outputs/experiments/d2-windows/bearing-trend-20261112T061036Z-b4ad2c53`
（`result.json`/`checks.json`/`plan.json`/`tables/`；checks 全 true）。

汇总：12 根轴承（init_fit 9 + init_valid 3）、8711 快照、3 个可比工况、
每根 14 条趋势序列（2 通道 × 7 字段：rms/kurtosis/crest_factor/margin_factor/
spectral_centroid/spectral_rms/band3_energy_6k_12k）。

| 轴承 | 角色 | 工况 | 快照 | RMS 漂移 | RMS 相对漂移 | OLS 斜率/快照 | R² | 方向 | 峭度方向 | 支持 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bearing1_1 | init_fit | 35Hz12kN | 123 | 6.704 | 1189% | 0.03143 | 0.745 | UP | UP | OK |
| Bearing1_2 | init_fit | 35Hz12kN | 161 | 6.345 | 1024% | 0.02498 | 0.813 | UP | UP | OK |
| Bearing1_3 | init_fit | 35Hz12kN | 158 | 3.474 | 701% | 0.01422 | 0.571 | UP | UP | OK |
| Bearing1_4 | init_valid | 35Hz12kN | 122 | 1.590 | 344% | 0.00157 | 0.131 | UP | UP | OK |
| Bearing2_1 | init_fit | 37.5Hz11kN | 491 | 6.721 | 1527% | 0.00185 | 0.139 | UP | UP | OK |
| Bearing2_2 | init_fit | 37.5Hz11kN | 161 | 7.150 | 1389% | 0.02627 | 0.781 | UP | DOWN | OK |
| Bearing2_3 | init_fit | 37.5Hz11kN | 533 | 4.608 | 1062% | 0.00815 | 0.778 | UP | UP | OK |
| Bearing2_4 | init_valid | 37.5Hz11kN | 42 | 5.793 | 1078% | 0.11865 | 0.625 | UP | DOWN | **INSUFFICIENT** |
| Bearing3_1 | init_fit | 40Hz10kN | 2538 | 8.615 | 1690% | 0.00022 | 0.103 | UP | UP | OK |
| Bearing3_2 | init_fit | 40Hz10kN | 2496 | 4.864 | 550% | 0.00049 | 0.497 | UP | DOWN | OK |
| Bearing3_3 | init_fit | 40Hz10kN | 371 | 4.419 | 819% | 0.00362 | 0.171 | UP | UP | OK |
| Bearing3_4 | init_valid | 40Hz10kN | 1515 | 3.737 | 686% | 0.00070 | 0.128 | UP | UP | OK |

关键事实：

- 有趋势支持的 11 根轴承中，**水平 RMS 全部为 UP**（11/11）；水平峭度 9/12 为 UP。
- 35Hz12kN 工况内水平 RMS 相对漂移中位数 8.63（=863%，min 3.44 / max 11.89，count=4）。
- 长轨迹（3_1 2538 / 3_2 2496）RMS 相对漂移大但 R² 低（0.10/0.50）——漂移非单调线性，
  与薄设备（2_4 42 快照）一样需按支持数与曲线形状解释，不能只报"全部退化"。
- 逐工况聚合只在同工况内计算：35Hz12kN / 37.5Hz11kN / 40Hz10kN 的汇总互不混池
  （`condition_aggregation_within_condition_only=true`）。
- 资源：全流程墙钟 1.0s，分析进程峰值 RSS 76.7MB。

## 3. 气体整批时序参照（供 T13 引用；本轮不实跑）

依据 `configs/data_splits/gas.json`（zxe-data-split/2026-11-11-r3）与
`configs/data_protocol.json`（zxe-data-protocol/2026-11-11-r3）：

### 3.1 批次到达序（`arrival_sequence`，全局 order）

| order | unit | 角色 | event | 预测/标签时点 |
| --- | --- | --- | --- | --- |
| 1 | gas.batch4 | dev_stream | gas-dev-01 | 先封存→标签开放→评分 |
| 2 | gas.batch5 | dev_stream | gas-dev-02 | 同上 |
| 3 | gas.batch6 | dev_stream | gas-dev-03 | 同上 |
| 4 | gas.batch7 | candidate_gate | gas-gate-01 | 到达后才可用于门控 |
| 5 | gas.batch8 | candidate_gate | gas-gate-02 | 到达后才可用于门控 |
| 6 | gas.batch9 | locked_final | gas-final-01 | 终测评分才读标签 |
| 7 | gas.batch10 | locked_final | gas-final-02 | 终测评分才读标签 |

训练/参照角色（不在到达序里，部署前固定）：
`init_fit = gas.batch1+2 去掉 old_domain_b12 = 1349 行`；
`init_valid = gas.batch3 = 1586 行`；`old_domain_audit = old_domain_b12 = 340 行`
（batch1 90 + batch2 250，逐单位×逐类别分层留出）。

### 3.2 时间语义（不得把批内行号当时间）

- **批级时间**：batch1→batch10 按 UCI 官方"批次-月份"表总体对应采集月份递增
  （batch1=月1–2、batch2=月3/4/8/9/10、…、batch9=月24/30、batch10=月36；各批覆盖月份
  有交叠、非连续均匀，`natural_time_evidence=documented_convention_only`）。
- **批内行序不是时间顺序**：batch1–6 行序基本按类别成块、batch7–10 逐行频繁换类，
  文件无时间戳；因此**禁止**把 `行号/行索引` 当采集时间、禁止按行号做时间切分或回放排序。
- 历史批作为**冻结参照**：init_fit 的特征标准化/参照分箱一旦冻结不再随新批改变；
  init_valid 只做初始化验证，不进入后续 FIT/REPLAY；old_domain_audit 只做遗忘审计，
  **不得**进入训练/回放/诊断建议/阈值标定（F02）。

### 3.3 已评分样本按时序进入回放的规则（建议，T13 可引用；本轮不实跑）

```text
回放资格: 事件 e 已评分 且 round >= e.fit_eligible_from_round
        且 e.role == dev_stream（batch4/5/6；gate/locked 永不回放，old_domain 永不回放）
时间口径: 排序主键 = 事件到达 order（1..3），不得用行号/文件偏移当时间
样本选取: 事件内确定性 sha256 排序（salt 登记在预注册文件中），
        逐类上限 per_class_cap=400（与 T1 r2 预注册一致），达到上限即停
回放预算: 每事件 ≤ 2000 行、整个闭环 ≤ 6000 行（建议值；须在新预注册文件中冻结后才生效）
禁止: 回放该事件自身标签到该事件预测；回放门控/锁定/旧域数据；跨事件打乱到达顺序
```

> 以上为**参照性建议**，本轮没有执行任何气体回放运行；T13 若采用必须先写预注册文件
> （含回放资格、排序 salt、配额与总预算）再运行，并保持 `round >= fit_eligible_from_round`。

## 4. 复现命令

```powershell
# 0) 本地路径环境（脚本只读 env/参数，不写死本机路径）
. D:\zhixun-engine\logs\set_env.ps1

# 1) 发动机 30 周期窗口诊断（12 事件权威版本；官方 test/RUL 不读）
.\.venv\Scripts\python.exe scripts\run_engine_window_diagnosis.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

# 2) 轴承跨快照趋势诊断（同整根轴承、可比工况内；3_5 不读）
.\.venv\Scripts\python.exe scripts\run_bearing_trend_diagnosis.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

# 3) 合成单测（30 周期/短前缀/跨批/恢复/趋势分组，不依赖原始数据）
.\.venv\Scripts\python.exe -m unittest tests.unit.test_windows -q
```

两个入口都支持 `--run-id`；输出目录已存在时拒绝覆盖（新实验新 ID）。

## 5. 产物索引与 checks

| 路径 | 内容 |
| --- | --- |
| `src/zhixun_engine/tasks/engine_rul/window.py` | 30 周期因果窗、170 维摘要、跨批状态（29 尾+hash）、恢复 |
| `src/zhixun_engine/tasks/bearing/trend.py` | 整根轴承趋势指标（斜率/漂移/秩相关/早晚期）、工况内聚合 |
| `scripts/run_engine_window_diagnosis.py` | 发动机窗口诊断入口（残差/一致性/资源） |
| `scripts/run_bearing_trend_diagnosis.py` | 轴承趋势诊断入口 |
| `tests/unit/test_windows.py` | 15 项合成单测 |
| `outputs/experiments/d2-windows/engine-window-20261112T063828Z-f7c0d602/` | plan/result/checks、`tables/`（逐整机表/残差表/单周期 vs 摘要）、`recovery/`、预测请求与封存 |
| `outputs/experiments/d2-windows/bearing-trend-20261112T061036Z-b4ad2c53/` | plan/result/checks、`tables/`（逐轴承/逐工况） |

check 摘要（两 run 均全 true）：
- 发动机：12 事件权威版本记录、T3 8 事件关系说明、windowing 与模块一致、因果/不跨机/
  短前缀不填、跨批≡完整历史、尾部≤29、状态 hash 确定性、断点恢复一致、重复批拒绝、
  预测封存、残差对齐、RUL 口径（cycles）、排除角色未用、官方 test/RUL 未读、维度登记、
  不训练不晋升。
- 轴承：包核验、目标冻结（34 维/分钟回归）、偏差说明、设备隔离、标签公式、
  3_5 未在公开数据且未读、按整根分组、工况内聚合、支持标记、包络代理标注、
  RUL 口径（非气体三口径）、不训练不晋升。

## 6. 未完成 / 不做（明确声明）

- **不做模型对照**：单周期 vs 30 周期摘要的模型对照属 task-11；本任务只给窗口/趋势事实。
- **不做在线 FIT/REPLAY**：T3 已声明在线闭环未执行；本任务也不执行气体回放
  （§3.3 只是建议，需新预注册后由 T13 运行）。
- **包络未从原始信号计算**：本轮以包内 `spectral_rms`/`band3` 为代理并标注；
  若后续需要真实包络，需另注册并使用原始 CSV（3_5 不读）。
- 不训练、不晋升、不写云端；所有结果 `A_SIMULATED`，不得外推为 `B_OFFICIAL`。
