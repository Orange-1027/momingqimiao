# 轴承第五轮（task-2）：门控证据修复 + 逐设备失败分析 + 阶次/包络/时序特征与 OOD

> **证据类别**：`A_SIMULATED`（官方 A/B 包本地副本上的开发回放），**不是 `B_OFFICIAL`**，不得外推为官方成绩。
> 本文所有数字均来自运行产物（`outputs/experiments/d5r5-bearing/**/result.json` 等），不手填、不估计。
> r3/r4 冻结产物未被改写；`Bearing3_5` 从未读取（打开 0，见各 run 的 `locked_units_never_opened`）。

- 仓库：`D:/zhixun-engine`；数据根 `ZHIXUN_DATA_ROOT`，基线根 `BASELINE_ROOT`（协议 §1 环境变量）。
- 任务板：共享任务 **task-2**（owner: bearing-opt）。
- 预注册：`configs/experiments/bearing_loo_r5.json`、`configs/drift/bearing_stream_r5.json`、`configs/data_splits/bearing_r5.json`（Arm-B 离线臂）。
- 代码：`scripts/run_bearing_round5_loo.py`（替代证据报告）、`run_bearing_round5_failure_analysis.py`（B1）、`run_bearing_round5_features.py`（B2/B3/B4/Arm-B）、`run_bearing_round5_report_assets.py`（图）；`src/zhixun_engine/tasks/bearing/round4.py` **未修改**（候选算法零改动）。
- 测试：`tests/unit/test_bearing_round5.py`（16 项离线单测，全 OK）。

## 0. 结论摘要

| 项 | 结果 | 判定 |
| --- | --- | --- |
| **r5 正式 stream**（run `bearing-stream-r5-fixed-20261112T182330Z`） | E0 五事件均值 **392.131** → E2 **339.232**（按事件等权 mean Δ **−8.19%**；聚合均值 −13.49%）；gate-01 **−18.98%**、gate-02 **−21.98%**；verdict **IMPROVE**，improved 2 / degraded 0；checks **14/14 PASS** | **晋升 1、采纳** |
| 候选 | r4 已注册 preset `affine-scale-calib-v1`（**算法零改动**）：官方 MLP 输出乘标量 `a=0.8182170317598253`（S1 拟合池 775 行：init_fit 1_1/1_2 + 已评分 dev-01 2_1）；官方格式 checkpoint sha `ea3e9928…` | 可晋升 |
| 替代证据（r5 预注册 LOO） | 与 stream 拟合集**同构**的 S1 时点；适用域内 3 折 / 2 工况：mean ΔRMSE **−14.17%**、最差折 **−0.31%**、mean Δ高估 −5.86pp、max ΔP95 −21.00%、方向一致 3/3、`condition_consistent_all=true`；报告 sha `e67d4427…` 与配置登记一致 | **PASS_SUBSTITUTE_LOO** |
| **Harness 调度 bug 修复** | 门控在最后一个 dev 事件 PASS 时晋升无法生效（`_process_gate_events` 未应用 pending effect）；Lead 已最小修复 + 全量回归（r4 三任务 semantic_digest 不变）。**这是实现 bug 修复，不是模型改进**（见 §2） | 单列登记 |
| B1 逐设备/逐阶段失败分析 | E0 误差是**设备级输出尺度偏差**（a_u 0.044…1.358），与设备总寿命强相关；40Hz **不是唯一瓶颈**（2_1 +3.3%、3_4 +2.4% 同样越过 +2%）；r4 门控失败的唯一实质原因是替代证据里 40Hz 两根长轨迹 +61.4%/+50.9% | 诊断完成 |
| B2 阶次/包络特征 | 原始 CSV/转速/**几何参数全部真实可用**（官方 PDF Table 1：LDK UER204）；34 维重建等价 max\|Δ\|=1.8e-11；阶次/包络特征消融：**全部 FAIL**（最差折 +3.37%…+5.50%），未过冻结证据门槛 | **淘汰**（负结果） |
| B3 OOD | 原始信号转速规则工况判别 **100%**；但 34 维特征空间的标准化距离/马氏/IsolationForest **无法区分工况变化**（40Hz 的 p95 越界率反而更低），OOD 分数主要跟随**健康退化**；受控校正中「物理转速守卫」可过 gate 式门槛但**当前 runtime 拿不到原始特征** | 部分有效、不可上线 |
| B4 时序特征 | 严格因果滚动 5/10/20：短窗灾难（roll5 +76%、roll10 +38%）；最佳组合（order+envelope+roll20）mean −1.10% 但最差 +2.78%>+2% | **淘汰**（负结果） |
| 数据角色扩展 Arm-B（仅离线） | init_fit 扩为 6 根（含 40Hz 3_1/3_2/3_3）→ a=1.012949；gate-01 +1.35%、gate-02 +1.57%，五事件均值 395.902（+0.96%） | **安全但收益归零**；不作在线候选 |
| 适用域限定 | 只声明 35Hz12kN/37.5Hz11kN 内校正不退化；40Hz10kN 越域退化（+61.3%/+50.8%/−15.5%）已全量落盘并明确**不宣称**跨工况泛化 | 边界登记 |

**一句话**：r5 用「与 stream 拟合集同构、按工况覆盖自动定义折集」的预注册 LOO 替代证据，使 r4 的 affine
候选合法通过冻结门控；晋升在修复后的 harness 中于 gate-01 生效，E2 392.131→339.232（−8.19% 按事件等权）。
收益**仅限适用域内**（35/37.5Hz）：40Hz 越域退化无法被 34 维特征上的任何 OOD 守卫可靠拦截，
物理转速守卫虽 100% 可分但当前 runtime 不暴露原始/阶次特征。阶次/包络/时序特征与 Arm-B 角色扩展均为
如实的负结果。

## 1. 预注册与证据身份

| 证据 | sha256 / id |
| --- | --- |
| 替代证据预注册配置 `configs/experiments/bearing_loo_r5.json` | `f58bc19f47757309b858e0725bb2ad3ad5bc0ab69919d31f2a2e155621109972` |
| r5 LOO 报告（canonical run） | `outputs/experiments/d5r5-bearing/loo-r5-20261112T181809Z-9ea80c/result.json`，sha256 `e67d4427d212236f61d42d9bdeb255e5bce824fc0fa508268cd78660d67d5465` |
| 预注册落盘（先于官方 worker 预测） | 运行目录 `pre_registration.json`（config sha、折集规则、适用域、候选、门槛、计划调用）；lOO 脚本 checks 全 true |
| stream 预注册配置 `configs/drift/bearing_stream_r5.json` | `ca432eb3bef7daf0ad092e153ca494ead83fb22092b5c5187e08629749e5abc0`（= 运行 `result.json.config_sha256`） |
| r5 正式 stream run（采纳） | `bearing-stream-r5-fixed-20261112T182330Z`；COMPLETED；checks **14/14 PASS**；semantic digest `b77892ccc60bf7fcdbf38b571d14faddc7dfa995d92c576ef062f4b079a3516e` |
| r5 red-line 独立核验（`scripts/round4_verify.py`） | `outputs/experiments/d5r5-bearing/verify-r5/verify.json`：**PASS**（status_completed / run_checks_all_pass / evidence_class / `Bearing3_5` 打开 0 / seal_before_label / budget / promotion_count / qwen 0 / config_sha256 全部 ok） |
| 首跑 run（暴露 harness 调度缺口，保留） | `bearing-stream-r5-20261112T181825Z`（门控 PASS 但 promotions=0，见 §2） |
| B1 诊断 run | `b1-failure-analysis-20261112T182014Z-3c001f` |
| B2/B3/B4/Arm-B run（最终，修正特征列偏移后） | `b2b3b4-features-20261112T182738Z`（34 维等价复算 max\|Δ\|=1.8e-11） |
| 数据角色扩展预注册 `configs/data_splits/bearing_r5.json` | `preregistered_offline_arm_B_only`（Arm-B 仅离线，Lead 条件 4） |

**r5 相对 r4 的唯一改动 = 替代证据设计**：候选 preset 算法、拟合规则、`budget`、`trigger_rule`、
`monitoring`、`rollback_rule`、`fit_rule`、`source`（数据角色/事件顺序）、`gate_rule` 默认阈值全部与 r4
**逐字相同**（单测 `tests/unit/test_bearing_round5.py::TestR5StreamConfigKeepsFrozenR4Values` 断言；
`tests` 与 `configs` 对比 r4 文件）。

## 2. Harness 调度 bug 修复（单独成节；**不是模型改进**）

**现象**：首跑 `bearing-stream-r5-20261112T181825Z` 中，dev-03 前向门控已返回
`PASS / PASS_SUBSTITUTE_LOO`（前向守卫 ΔRMSE −0.31%、Δ高估 −12.57pp；LOO 证据 10 项全 true），
但 `n_promotions=0`、五事件 E2=E0、verdict MAINTAIN。

**根因**（`src/zhixun_engine/harness/live_runner.py`）：
1. `_run_events()` 先把 3 个 dev 事件全部跑完，再调用 `_process_gate_events()`；
2. `_apply_pending_effects(index, event)` 只在 `_process_dev_event()` 内调用（原文件 :579）；dev-03 是
   最后一个 dev 事件，PASS 后 `pending_effect.effective_from_index=3` 已无后续 dev 事件可应用；
3. `_process_gate_events()`（原文件 :664）不调用 `_apply_pending_effects` → gate 块事件的 E2 臂仍是官方
   checkpoint；且 PASS 后 `pending_candidate` 被清空，gate 块连 candidate shadow 都不再封存。
4. r4 未暴露该缺口：r4 在 dev-03 是 DEFER（候选一直 pending 到 gate 块），该路径从未被“PASS 落在最后
   dev 事件”覆盖。

**修复**（Lead 所有文件，Lead 实施）：① `_process_gate_events` 每个门控块事件前调用
`self._apply_pending_effects(len(self._events) + gate_index, event)`；② `_gate_candidate` 的
`effective_from_event_id` 增加 fallback（PASS 在最后一个 dev 事件时记为门控块首事件），保证 receipt/ledger
与 EFFECT 记录一致。语义仍是预注册的“晋升自下一事件生效”（此处下一事件 = gate 块首事件），
**不改阈值/预算/数据角色**。

**回归证据（Lead 运行，本文引用）**：全量单测 `Ran 474 tests, OK (skipped=6)`；r4 三任务在修复后重跑的
`semantic_digest` 与 r4 完全一致（gas `8f72bbc9…`、bearing `fe312b1e…`、engine `a5911c6c…`），均 14/14 PASS
（`outputs/experiments/d5r5-lead/r4-{gas,bearing,engine}-postfix`）。→ 修复只改变此前未覆盖的调度路径。

**修复后 r5 run 的生效核验**：gate-01/gate-02 的 E2 臂 `model_sha256=ea3e9928…` = 晋升候选 checkpoint sha
（E0 臂仍 `c7d819fc…`）；promotion 记录 `candidate=cand-B-1-1, decided=bearing-dev-03,
effective_event_id=bearing-gate-01, from c7d819fc… → to ea3e9928…`；checks
`promotion_effective_from_next_event`/`budget_within_limits`/`locked_units_never_opened` 均 PASS。

## 3. 主结果：r5 正式 stream（rule）

run `outputs/experiments/d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z`：COMPLETED，14/14 PASS，
verdict **IMPROVE**（E0 均值 392.1313、E2 均值 339.2318、mean Δ −8.19%、max 单事件 Δ 0、mean Δ高估 −0.83pp、
improved 2 / degraded 0）。

| 事件 | 设备 | 工况 | n | E0 RMSE | **E2 RMSE** | E2−E0 | E2 臂 sha | 决策/门控 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| bearing-dev-01 | Bearing2_1 | 37.5Hz11kN | 491 | 171.8147 | 171.8147 | 0 | c7d819fc…(E0) | TRAIN（探索预算，训练 affine 候选） |
| bearing-dev-02 | Bearing2_2 | 37.5Hz11kN | 161 | 404.1284 | 404.1284 | 0 | c7d819fc… | KEEP（无漂移触发）；候选 shadow DEFER（161<200 支持不足） |
| bearing-dev-03 | Bearing2_3 | 37.5Hz11kN | 533 | 127.8270 | 127.8270 | 0 | c7d819fc… | KEEP；**门控 PASS_SUBSTITUTE_LOO**（ΔRMSE −0.31%、Δ高估 −12.57pp） |
| bearing-gate-01 | Bearing2_4 | 37.5Hz11kN | 42 | 390.8150 | **316.6537** | **−18.98%** | **ea3e9928…** | 晋升自 gate-01 生效（monitor DEFER：42<200 支持不足，非告警） |
| bearing-gate-02 | Bearing2_5 | 37.5Hz11kN | 339 | 866.0716 | **675.7353** | **−21.98%** | **ea3e9928…** | monitor OK（E2 675.7 vs static 866.1；无 ALERT） |

- 晋升 1/1（budget 1）、候选 1/2、回滚 0；`monitoring.records` 2 条、`alerts=[]`、`consecutive_alerts=0`。
- 反事实核对：B1 诊断独立算出「若 dev-03 晋升则五事件均值 339.232（−13.49%）」与实际 run 完全一致
  （`outputs/experiments/d5r5-bearing/b1-failure-analysis-20261112T182014Z-3c001f`）。
- 图：`fig5_stream_e0_vs_e2.png`（见 §11 产物索引）。

## 4. 替代证据设计（r5 LOO 双报告）

**为什么需要新报告**：r4 的 LOO 报告是「8 根拟合 → a≈1.01」的**异构成分**，而 stream 候选是「775 行拟合
→ a=0.818」。r4 §7 条件 3 已指出替代证据必须与 stream 拟合集**同构**；r4b 用 S1/S2/S3 多时点证明了
「拟合池未覆盖 40Hz 时任何校正都会在 40Hz 灾难性退化」。r5 依 r4 §13.3 建议②（“限定同条件范围、
不明确承诺跨条件收益”）重做。

**预注册规则**（`bearing_loo_r5.json`，先于任何结果定义、写为集合函数）：
1. 主时点 **S1** = stream 中**真实存在**的候选拟合构成（init_fit(1_1,1_2) + 已评分 dev-01(2_1) = 775 行）；
   trigger `explore_first_event` + budget 使本轮候选只可能在 S1 实例化（S0/S2/S3 仅作诊断）。
2. 折集 = public/train 中**整根**轴承，满足「该轴承任一行不在拟合池」且「工况 ∈ 拟合池工况集」且
   「非门控 2_4/2_5、非锁定 3_5」。S1 拟合池覆盖 {35Hz12kN, 37.5Hz11kN} → 自动得到
   **{Bearing1_3(35Hz), Bearing2_2(37.5Hz), Bearing2_3(37.5Hz)}**；40Hz 三根（3_1/3_2/3_3）工况不在
   适用域 → 归入 `out_of_domain_folds`，**不进折集、不参与任何晋升判定，但全量落盘**。
3. 标量 a 只用拟合池拟合；折标签只用于评估；2_4 全部行排除（官方 validation 公开行，保持门控纯净）；
   2_5 原始目录与 3_5 不读取。

**① in-domain 折（用于 substitute evidence）**

| 折 | 设备 | 工况 | n | 控制 RMSE | 候选 RMSE | ΔRMSE | Δ高估 | ΔP95 | 折用 a |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loo-r5-Bearing1_3 | Bearing1_3 | 35Hz12kN | 158 | 482.53 | 380.47 | **−21.15%** | −1.90pp | −21.00% | 0.818217 |
| loo-r5-Bearing2_2 | Bearing2_2 | 37.5Hz11kN | 161 | 404.13 | 319.07 | **−21.05%** | −3.11pp | −21.07% | 0.818217 |
| loo-r5-Bearing2_3 | Bearing2_3 | 37.5Hz11kN | 533 | 127.83 | 127.43 | **−0.31%** | −12.57pp | −35.11% | 0.818217 |

折均 ΔRMSE −14.17%；最差折 −0.31%（≤+2% ✓）；折均 Δ高估 −5.86pp（≤+2pp ✓）；max ΔP95 −21.00%（≤+5% ✓）；
方向一致 3/3；每工况改善折数（35Hz 1/1、37.5Hz 2/2）→ `condition_consistent_all=true`。
门控 10 项检查全 true（报告 sha 与配置登记一致）。

**② 全整根表（含越域失败；“不宣称跨工况”的证据）**

| 设备 | 工况 | 角色 | n | 控制 RMSE | 候选 RMSE | ΔRMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Bearing1_1 | 35Hz12kN | 拟合池（in-sample，非证据） | 123 | 119.22 | 93.85 | −21.28% |
| Bearing1_2 | 35Hz12kN | 拟合池（in-sample） | 161 | 152.84 | 121.03 | −20.81% |
| Bearing2_1 | 37.5Hz11kN | 拟合池（in-sample；候选恰在此设备 +3.26%） | 491 | 171.81 | 177.42 | +3.26% |
| Bearing1_3 | 35Hz12kN | in-domain 折 | 158 | 482.53 | 380.47 | −21.15% |
| Bearing2_2 | 37.5Hz11kN | in-domain 折 | 161 | 404.13 | 319.07 | −21.05% |
| Bearing2_3 | 37.5Hz11kN | in-domain 折 | 533 | 127.83 | 127.43 | −0.31% |
| **Bearing3_1** | **40Hz10kN** | **out-of-domain 折（越域）** | 2538 | 253.16 | 408.34 | **+61.30%** |
| **Bearing3_2** | **40Hz10kN** | **out-of-domain 折（越域）** | 2496 | 210.07 | 316.68 | **+50.75%** |
| Bearing3_3 | 40Hz10kN | out-of-domain 折 | 371 | 222.26 | 187.81 | −15.50% |
| Bearing1_4 | 35Hz12kN | init_valid 独立确认（不计门槛） | 122 | 241.98 | 191.31 | −20.94% |
| Bearing3_4 | 40Hz10kN | init_valid 独立确认（域外，不计门槛） | 1515 | 710.81 | 727.95 | +2.41% |

→ **不宣称跨工况泛化**：40Hz 两根长轨迹 +61.3%/+50.8% 的退化就是“越域失败”的直接证据；
该结论与 r4b（+69.7%…+125.1%）方向一致。

**③ 诊断时点（不进门槛）**：S0（284 行，a=0.316768，in-domain 折 {1_3}）；S2（936 行，a=0.474206，
折 {1_3, 2_3}）；S3（1469 行，a=0.657313，折 {1_3}）。S2/S3 的 a 更小，对 2_3 会明显恶化（超出 +2%），
这也是为什么证据必须绑定在「stream 真实实例化的 S1 构成」上；本轮 stream 只实例化 S1（budget 1）。

## 5. B1 逐设备 / 逐阶段失败分析（诊断）

**逐设备表**（E0 官方 checkpoint；候选 = `a=0.8182 × E0`；2_4 为官方 validation 公开行，2_5 为 r4 门控已评分产物）：

| 设备 | 工况 | n | 真值 max | E0 RMSE | E0 mean_err | E0 高估率 | 候选 ΔRMSE | a_u(=Σpy/Σp²) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bearing1_1 | 35Hz12kN | 123 | 122 | 119.22 | +50.50 | 0.593 | −21.28% | 0.3158 |
| Bearing1_2 | 35Hz12kN | 161 | 160 | 152.84 | +41.28 | 0.429 | −20.81% | 0.3172 |
| Bearing1_3 | 35Hz12kN | 158 | 157 | 482.53 | +337.00 | 0.829 | −21.15% | 0.1465 |
| Bearing1_4 | 35Hz12kN | 122 | 121 | 241.98 | +166.54 | 0.861 | −20.94% | 0.1730 |
| Bearing2_1 | 37.5Hz11kN | 491 | 490 | 171.81 | −47.97 | 0.375 | **+3.26%** | 1.0196 |
| Bearing2_2 | 37.5Hz11kN | 161 | 160 | 404.13 | +199.17 | 0.590 | −21.05% | 0.1552 |
| Bearing2_3 | 37.5Hz11kN | 533 | 532 | 127.83 | −4.64 | 0.445 | −0.31% | 0.9062 |
| Bearing2_4（gate） | 37.5Hz11kN | 42 | 41 | 390.82 | +326.27 | 0.952 | **−18.98%** | 0.0438 |
| Bearing2_5（gate） | 37.5Hz11kN | 339 | 338 | 866.07 | +635.50 | 0.808 | **−21.98%** | 0.1772 |
| Bearing3_1 | 40Hz10kN | 2538 | 2537 | 253.16 | −67.91 | 0.395 | **+61.30%** | 1.0614 |
| Bearing3_2 | 40Hz10kN | 2496 | 2495 | 210.07 | +17.14 | 0.488 | **+50.75%** | 0.9825 |
| Bearing3_3 | 40Hz10kN | 371 | 370 | 222.26 | +19.82 | 0.461 | −15.50% | 0.4795 |
| Bearing3_4 | 40Hz10kN | 1515 | 1514 | 710.81 | −427.39 | 0.263 | +2.41% | 1.3584 |

**逐退化阶段**（5 个 stream 事件，阶段按真实 RUL 分数 early>2/3 / mid / late<1/3；完整表见
`b1_failure_analysis.json.stage_table`）：gate-01/02 在早/中/晚三期全部改善（−18.5%～−22.3%）；
dev-01/03 的早期阶段反而变差（2_1 early +14.2%、2_3 early +27.9%），说明全局收缩对“健康期”设备有害，
收益集中在退化后期与短寿命设备。

**机制（假设检验：40Hz 是不是唯一瓶颈）**
1. E0 的误差是**设备级输出尺度偏差**：逐设备 a_u 从 0.044（2_4）到 1.358（3_4），同一工况内差一个数量级
   （37.5Hz：2_4 0.044 / 2_2 0.155 / 2_3 0.906 / 2_1 1.020）→ 任何单一标量校正只能是折中。
2. a_u 与**设备总寿命**强相关：短寿命设备（≤371min）被系统性高估，长寿命设备（≥490min）接近无偏；
   而单快照特征无法观测“总寿命”（TASK.md 明令禁止 id/快照序号/总快照数作为输入）→ 该偏差在 per-row
   口径下不可由合法数据学习。
3. **40Hz 不是唯一瓶颈**：即使没有 40Hz，2_1（+3.26%）与 3_4（+2.41%）也已越过 +2% 门限；40Hz 只是把
   全局收缩的跨工况代价暴露得最剧烈（+61%/+51%）。
4. gate 设备 2_4/2_5 恰好落在“短寿命被高估”簇（a_u=0.044/0.177），与 35Hz 拟合池 a_u≈0.32 同向，
   所以 0.818 的收缩在它们身上有效；这是**跨工况迁移的运气**，不可由同构/同条件证据声称。

**pooled vs 按设备等权**：stream 主口径 = 5 事件（每事件一台设备）RMSE 均值 = **392.131**；
若把全部样本合并（pooled，被 2_5 339 行、2_3 533 行主导）= **445.060**。反事实（晋升后）：
按设备等权 392.131→339.232（**−13.49%**），pooled 445.060→364.889（**−18.01%**）。
两口径方向一致、幅度不同：**pooled 对 2_5 的改善更敏感**，不能与设备等权混报。

**r4 门控失败原因逐条对账**（B1 run `gate_failure`）：
- `GATE_SUPPORT_INSUFFICIENT`（gate-01/2_4）：42<200 支持不足；2_4 是官方 validation 公开行（42 行），
  结构上不可能满足 200，且 `min_independent_units=2` 在流内不可达。
- `GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET`（dev-03 前向影子 + gate-02/2_5）：r4 替代证据为**异构成分**
  （8 根拟合，a≈1.01）：方向一致 1/9、最差留出设备 +7.82%>+2%、最大 ΔP95 +17.56%>+5%。
- 前向守卫**不是** blocker：候选在 dev-03 ΔRMSE −0.31%、Δ高估 −12.57pp，已通过。

## 6. B2 物理特征可行性 + 阶次/包络特征

**可用性核对（不编造，全部有官方本地来源）**
- 原始振动 CSV：15 台 × 32768 点 × 2 通道、`25600 Hz`、每文件 1.28 s、周期 1 min（官方 PDF §2.4 + 文件实测）。
- 转速：官方 PDF §2.3 明确 2100 rpm(35Hz,12kN) / 2250 rpm(37.5Hz,11kN) / 2400 rpm(40Hz,10kN)。
- 轴承几何：官方 PDF §2.2 **Table 1**（LDK UER204）——外圈 39.80 mm、内圈 29.30 mm、平均直径 34.55 mm、
  球径 7.92 mm、8 球、接触角 0°（**通过 pdftoppm 渲染页面人工读取，页面 PNG 与 PDF sha 已作为证据落盘**：
  `b2b3b4-features-*/evidence/dataset_intro_page1_table1.{png,json}`）。
- 推导故障阶次（order=f/f_rot，按标准滚动轴承运动学，登记为推导量）：**BPFO 3.0831、BPFI 4.9169、
  BSF 2.0666、FTF 0.3854**。
- **34 维等价性校验**：对全部 7032 行重建官方 34 维，`max|Δ| = 1.8e-11`（浮点级，容差 1e-6）→ 可替换/扩展。

**特征定义**（每通道，双通道共 68 维新增）：阶次谱 7 个阶次带能量 + 8 个故障阶次（BPFO/BPFI/BSF/FTF ×
1/2 阶）峰值信噪比 + 阶次谱熵 + 阶次质心；包络谱（2–6 kHz 带通 + Hilbert 包络）6 个阶次带能量 + 8 个
故障阶次峰值信噪比 + 包络峭度 + 包络谱熵；另存 2 个 f_rot 估计（仅用于 B3 速度规则）。

**特征消融**（S1=775 行拟合；留出整根 1_3/2_2/2_3/3_1/3_2/3_3；残差 Ridge，alpha 由**拟合池内部**
整根留一 CV 选；不碰门控设备）：

| 特征集 | 维数 | alpha | 折均 ΔRMSE | 最差折 ΔRMSE | 折均 Δ高估 | 最大 ΔP95 | 冻结门槛式判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F34 | 34 | 1000 | −0.70% | +5.50% | +2.90pp | +12.38% | FAIL |
| F34+阶次 | 68 | 10000 | −0.52% | +3.55% | +1.02pp | +9.94% | FAIL |
| F34+包络 | 66 | 10000 | −0.48% | +3.37% | +1.74pp | +6.59% | FAIL |
| F34+阶次+包络 | 100 | 10000 | −0.33% | +3.87% | +0.66pp | +9.57% | FAIL |

→ **阶次/包络特征不能解决跨设备泛化**（最差设备仍 +3.4%…+5.5%）；包络特征把最差设备从 +5.50% 降到
+3.37%、Δ高估从 +2.90pp 降到 +1.74pp，方向有微弱帮助但不足以过门槛。**淘汰**（负结果，如实保留）。
参照上界（**offline oracle 诊断，非在线成绩**）：逐设备 oracle 尺度 a_u 可把 1_3/2_2 改善 −92%/−86%，
说明瓶颈是“设备尺度不可观测”，不是特征表达不足。

## 7. B3 OOD 检测 + 受控残差校正

**方法**：阈值只用拟合池（S1，775 行）预校准（p95/p99）；四种检测器：标准化欧氏距离、对角马氏距离、
全协方差马氏距离（收缩 0.1）、IsolationForest(200 树, seed 42)；另有**物理转速规则**（原始信号 10–60 Hz
峰值 → 最近工况）。

| 检测器 | 能否区分工况变化（40Hz vs 域内） | 是否被健康退化主导 |
| --- | --- | --- |
| 34 维标准化欧氏距离 | **否**（域内 p95 越界率 0.057/0.056/0.178 vs 40Hz 0.007/0.095/0.092，40Hz 反而更低） | 是（部分设备与真实 RUL 强相关：2_2 ρ=−0.78、2_3 ρ=−0.70、3_1 ρ=−0.61；3_2 反号 +0.68） |
| 34 维对角马氏 | 否（与欧氏几乎同值） | 是 |
| 34 维全协方差马氏 | 否（域内 0.22/0.48/0.41 vs 40Hz 0.51/0.64/0.09） | 是 |
| 34 维 IsolationForest | 否（域内 0.063/0.267/0.180 vs 40Hz 0.007/0.111/0.081） | 是 |
| **原始信号转速规则** | **是：工况判别准确率 100.00%**（7032 快照，按最近 35/37.5/40 Hz） | 否（与健康无关） |

**受控校正（a=0.818 仅在 OOD 判定为“域内”时应用，否则回退官方输出）** 共 13 个变体，全表见
`result.json.b3_controlled_correction`。要点：
- 34 维距离/IsolationForest 变体：折均 +3.2%～+10.0%，**最差折 +53%～+61%**（无法拦住 40Hz）→ 不可用；
- **物理转速规则变体**：折均 **−7.08%**、最差折 **0.00%**、域内折均 −14.17% → 形式上满足冻结门槛；
- 单位级全协方差马氏（`mahalanobis_full_p95_fallback_unit`）：折均 −6.11%、最差 0.00%，但它是
  **13 个变体里事后挑出来的**（多重比较），且未拦住 3_3（只拦住 3_1/3_2），**不构成证据**；
- 结论：**34 维特征空间没有可靠的工况 OOD 守卫**；物理转速规则 100% 可分，但**当前 stream runtime 的
  predict hook 只接收 34 维官方特征**，拿不到原始信号/阶次特征 → 本轮无法把物理守卫做成在线候选。
  下一轮前置条件：把 raw/order 特征暴露给推理侧（共享 driver/source 改动，需 Lead 批准）。
- 图：`fig8_ood_scores.png`。

## 8. B4 退化时间序列特征（严格因果）

窗口只使用行 t 及之前（t−k+1..t，含当前行，不含未来）；对 3 个信号（官方预测、horizon RMS、峭度）
在 5/10/20 窗口上计算滚动均值/标准差/斜率/局部变化率/趋势 R²（共 45 维）。

| 特征集 | alpha | 折均 ΔRMSE | 最差折 ΔRMSE | 折均 Δ高估 | 最大 ΔP95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| F34（单时刻基线） | 1000 | −0.70% | +5.50% | +2.90pp | +12.38% |
| F34+roll5 | 100 | **+76.32%** | **+326.65%** | −11.80pp | −34.04% |
| F34+roll10 | 100 | **+37.71%** | **+166.61%** | −11.82pp | −27.09% |
| F34+roll20 | 1000 | −0.52% | +19.51% | −3.60pp | +2.81% |
| F34+阶次+包络+roll5 | 1000 | +17.16% | +88.88% | −5.26pp | −6.97% |
| F34+阶次+包络+roll10 | 1000 | +8.35% | +41.03% | −0.60pp | +2.89% |
| F34+阶次+包络+roll20 | 10000 | **−1.10%** | **+2.78%** | +0.29pp | +5.57% |
| F34+阶次+包络+roll_all | 10000 | **−2.69%** | **+10.80%** | −2.07pp | +1.42% |

→ 短窗（5/10）时序特征在 775 行预算下严重过拟合（预测滚动对长轨迹设备尤其有害）；20 窗组合可获得
折均 −1.1%～−2.7% 的收益，但**最差设备 +2.78%/+10.80% 越过 +2% 门槛** → **淘汰**。
（限制：官方隐藏评分为逐行独立，滚动特征依赖同一事件内快照到达顺序，属 A_SIMULATED 在线假设，
不得直接外推到 `B_OFFICIAL`。）

## 9. 数据角色扩展 Arm-B（仅离线对照；Lead 条件 4）

预注册 `configs/data_splits/bearing_r5.json`（`status=preregistered_offline_arm_B_only`）：init_fit 由
{1_1,1_2} 扩为 **{1_1,1_2,1_3,3_1,3_2,3_3}**（5847 行，覆盖 35Hz+40Hz）；init_valid 改为 3_4；
dev/gate/audit/locked 角色**逐字不变**（`tests/unit/test_bearing_round5.py::TestR5SplitPreRegistration`
断言角色不相交、dev 事件与到达顺序不变）。**合法性**：3_1/3_2/3_3/1_3 都是官方 `public/train.jsonl`
公开行（训练集 7032 行 = 9 根，可核验），未被任何受限角色占用；3_5 仍锁定不读。

**对 stream 指标的影响**（反事实，同一已封存官方预测）：

| 事件 | 设备 | 控制 RMSE | Arm-A（r5 采纳） | Arm-B | Arm-A Δ | Arm-B Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bearing-gate-01 | Bearing2_4 | 390.82 | 316.65 | 396.10 | −18.98% | **+1.35%** |
| bearing-gate-02 | Bearing2_5 | 866.07 | 675.74 | 879.64 | −21.98% | **+1.57%** |

五事件均值反事实：E0 392.131 → Arm-A **339.232（−13.49%）** → Arm-B **395.902（+0.96%）**。

**对 substitute-LOO 证据的影响**：Arm-B 拟合池覆盖三工况 → 40Hz 不再有留出折（安全），
in-domain 折只剩 {2_2, 2_3}（37.5Hz，**仅 1 个工况**，不满足 `min_conditions=2`，需借 validation 3_4 兜底）；
且 a_B=1.012949≈identity → 37.5Hz 折 ΔRMSE≈0。**结论：Arm-B 是安全修复、不是收益来源**（扩角色解决
“40Hz 越域退化”，但把 37.5Hz 的校正收益抹平）；按 Lead 条件 4 只作离线对照，**不用其模型做在线候选**。
图：`fig9_arm_b_counterfactual.png`。

## 10. 公平性说明（Lead 条件 3）

1. **E0 不对称**：官方 checkpoint 训练集 = `public/train` 全部 7032 行/9 根，**包含 dev 流使用的
   2_1/2_2/2_3**（`baseline/cpu-b-rul-20261110-v1/training.json`: train_rows=7032、final_steps=825
   =15×ceil(7032/128)）。因此 E0 在 dev 单元上是“已见设备”，而候选只拟合合法池（775 行）→ 对候选**结构性
   不利**。本报告的 LOO 折 2_2/2_3 同属该污染集，故 2_2/2_3 的对照对候选保守；gate 设备 2_4（validation）
   与 2_5（不在包内）对 E0 是**未见过**设备。
2. **2_4 是官方公开验证行**：`public/validation.jsonl` = 1_4/2_4/3_4；2_4 仅 42 行，**不是隐藏证据**，
   其 42<200 支持不足是 r4/r5 gate-01 DEFER 的原因；r5 LOO 报告**排除 2_4 全部行**，不做任何拟合/评估。
3. **dev 单元双角色 + 时点审计**：2_2/2_3 既是 LOO 折单元又是 stream dev 事件。LOO 报告在 stream **运行前**
   离线生成（preset 级证据，与 r4 同类）；stream 运行时仍严格“先封存预测后释放标签”（
   checks `seal_before_feedback` PASS，`n_events=5`），dev 单元只有在事件评分后才能合法进入后续候选拟合
   （`work/released/` 记录 released 时点；fit_event_ids 只含 init_fit + bearing-dev-01）。
4. **2_5 raw 与 3_5**：2_5 原始目录在 LOO/B2 阶段不读；3_5 全流程打开 0。

## 11. 成本

| 项 | 值 |
| --- | --- |
| r5 LOO 报告（替代证据） | wall **2.3 s**；官方 worker 预测 1 次（8711→8670 行，去 2_4 42 行）；无训练；主环境 numpy 2.1.3 |
| r5 正式 stream（采纳 run） | wall **21.852 s**、cpu 16.969 s、峰值 RSS **54.16 MiB**、训练 0.662 s、推理 5.951 s、825 步、data_source_opens 13、candidates 1 / promotions 1 / rollbacks 0、qwen 0 / cloud 0 / gpu 0 |
| 首跑 run（harness 缺口） | wall 20.699 s、cpu 16.688 s、峰值 RSS 55.914 MiB、推理 5.492 s、promotions 0 |
| B1 诊断 | wall ≈ 3 s（纯 numpy，读既有产物，无 worker 调用） |
| B2/B3/B4/Arm-B 离线 | 特征提取 **96.3 s / 7032 文件 / 4 workers（≈18.9 ms/文件）**；全流程 wall 105.3 s；Ridge/OOD 主环境秒级；无官方 worker 训练 |
| 单测 | `tests/unit/test_bearing_round5.py` 16 项，0.13 s，全 OK |

## 12. 复现命令

```powershell
# 0) 环境（协议 §1）
$q1=[char]0x201C; $q2=[char]0x201D
$root='D:\Users\1713810750\北京市'+$q1+'人工智能+'+$q2+'创新赛'
$env:ZHIXUN_DATA_ROOT=Join-Path $root '数据集'
$env:BASELINE_ROOT=Join-Path $root 'baseline'
cd D:/zhixun-engine

# 1) 替代证据 LOO 报告（先落预注册，再预测；输出 result.json 的 sha 供 stream 配置登记）
.\.venv\Scripts\python.exe -X utf8 scripts\run_bearing_round5_loo.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

# 2) 正式 stream（r5 预注册配置；rule）
.\.venv\Scripts\python.exe -X utf8 scripts\run_unified_harness.py stream --task B `
  --config configs\drift\bearing_stream_r5.json --decision-policy rule `
  --out-root outputs\experiments\d5r5-bearing --experiment-id bearing-stream-r5-fixed-<UTC>

# 3) B1 逐设备/逐阶段失败分析 + 图
.\.venv\Scripts\python.exe -X utf8 scripts\run_bearing_round5_failure_analysis.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

# 4) B2/B3/B4 + Arm-B（原始 CSV 特征提取 + 消融 + OOD + 时序）
.\.venv\Scripts\python.exe -X utf8 scripts\run_bearing_round5_features.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT" --workers 4

# 5) 报告图（主结果/双报告/消融/OOD/Arm-B）
.\.venv\Scripts\python.exe -X utf8 scripts\run_bearing_round5_report_assets.py

# 6) 单测
.\.venv\Scripts\python.exe -X utf8 -m unittest tests.unit.test_bearing_round5 -v
```

## 13. 产物索引

| 路径 | 内容 |
| --- | --- |
| `configs/experiments/bearing_loo_r5.json` | r5 替代证据预注册（S1 构成、折集规则、适用域、门槛、成本预算） |
| `configs/drift/bearing_stream_r5.json` | r5 stream 预注册（冻结阈值逐字沿用 r4；证据指针 + 适用域声明） |
| `configs/data_splits/bearing_r5.json` | Arm-B 数据角色扩展预注册（仅离线；合法性论证） |
| `outputs/experiments/d5r5-bearing/loo-r5-20261112T181809Z-9ea80c/` | LOO 报告：`pre_registration.json`、`result.json`、`decision.json`、`checks.json`、`tables/report.md`、`work/predict-control/` |
| `outputs/experiments/d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z/` | **采纳的正式 stream run**（result/checks/per_event/gates/state/audit） |
| `outputs/experiments/d5r5-bearing/bearing-stream-r5-20261112T181825Z/` | 首跑 run（harness 调度缺口证据，保留） |
| `outputs/experiments/d5r5-bearing/b1-failure-analysis-20261112T182014Z-3c001f/` | B1 逐设备/阶段/门控失败/机制 + `figures/fig1-4` |
| `outputs/experiments/d5r5-bearing/b2b3b4-features-20261112T182738Z/` | B2/B3/B4/Arm-B：`result.json`、`report.md`、`features/`、`evidence/`（PDF 几何表页面 + sha） |
| `outputs/experiments/d5r5-bearing/b2b3b4-features-20261112T182429Z/` | 开发期被作废的 run（特征列偏移 bug：扩展特征从 base34 之后开始，首版按 0 偏移索引 → 阶次/包络/OOD 结果无效）；**仅保留追溯，不作为证据**。正式结果见上面 `…182738Z`（34 维等价复算 max\|Δ\|=1.8e-11）。 |
| `outputs/experiments/d5r5-bearing/r5-report-assets-20261112T182939Z/figures/` | 报告图：`fig1`逐设备 RMSE、`fig2` RUL 轨迹、`fig3` 不同工况、`fig4` 逐阶段、`fig5` stream E0/E2、`fig6` LOO 双报告、`fig7` 特征消融、`fig8` OOD、`fig9` Arm-B |
| `scripts/run_bearing_round5_loo.py` | 替代证据报告入口（预注册→预测→判定） |
| `scripts/run_bearing_round5_failure_analysis.py` | B1 诊断入口 |
| `scripts/run_bearing_round5_features.py` | B2/B3/B4/Arm-B 入口 |
| `scripts/run_bearing_round5_report_assets.py` | 报告图入口 |
| `tests/unit/test_bearing_round5.py` | 16 项离线单测（配置冻结/适用域规则/报告门控/Arm-B 角色） |

## 14. 未完成 / 限制（必须如实登记）

1. **适用域限定**：本轮晋升的收益**只**在 35Hz12kN / 37.5Hz11kN（拟合池已覆盖工况）成立；40Hz10kN 越域
   退化 +61.3%/+50.8% 已在 §4 全量落盘，**不构成跨工况泛化突破**，也不得如此表述。
2. **替代证据设计是“同构成分 + 工况覆盖”的预注册**：S1 是 stream 唯一真实实例化的构成（budget 1）；S2/S3
   诊断显示更小 a 会伤 2_3，因此证据绑定 S1 有机制依据。若下一轮 trigger 改变导致候选在 S2/S3 实例化，
   必须重新预注册对应构成的证据。
3. **gate 设备结构薄弱**：2_4 仅 42 行（官方 validation）、2_5 单台 339 行；gate-01 的有效样本支持不足
   使 monitor DEFER（非告警）。门控统计稳定性受限，已在 r4 文档登记。
4. **B2/B3/B4 全部是负结果**：阶次/包络/时序特征在 775 行拟合预算下无法通过冻结的“最差设备 ≤+2%”门槛；
   OOD 在 34 维特征上无法区分工况变化。物理转速规则 100% 可分，但 runtime 只暴露 34 维特征 → 下一轮需
   Lead 批准把 raw/order 特征暴露给推理侧（共享 `regression_stream_source/driver`）。
5. **oracle 上界只作诊断**：逐设备 a_u（表 §5）与 oracle 尺度（表 §6 参照）显著标注 `DIAGNOSTIC_UPPER_BOUND`，
   不是在线成绩，也未用于任何策略选择。
6. **标签来源**仍登记 `label_provenance=draft`；官方评分脚本/SDK 契约/隐藏测试集不在本地，本文数字不得
   外推 `B_OFFICIAL`。
7. **未做**：Qwen 真实证据路径（授权缺口，r4 已登记）；Linux/镜像验证；逐行独立评分的时序特征外推验证。
