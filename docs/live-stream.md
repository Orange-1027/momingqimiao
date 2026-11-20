# 统一 live drift-stream（真实数据两阶段读取 + E0/E2 双臂闭环）

> 证据类别：`A_SIMULATED`（A 包本地模拟；气体为 `DEV_REPLAY_OBSERVED_BATCHES`）。
> 不是正式平台成绩，不冒充官方评分；Linux/镜像/正式 SDK 留作后续。

## 0. 本轮修复的真实入口问题

统一入口 `harness/unified.py` 的真实数据模式此前调用 `load_adapted_stream()`，会一次性把
**全部事件的特征与标签**装载进内存（`gas_dataset.load_gas_split`、bearing/engine 适配流同理），
违反「每次只给预测侧当前事件特征、封存后才开放反馈」的要求。

本轮修复：

1. 统一入口真实数据模式（`source=adapted`）**显式关闭**并返回 `LIVE_SOURCE_REQUIRED`，
   保留旧入口只复现已验收的合成运行；
2. 新增 `harness/live_stream.py`（契约）+ `harness/live_runner.py`（可恢复执行器）+
   `harness/live_stages.py`（阶段实现）+ `harness/synthetic_live.py`（合成故障夹具），
   真实数据流改走两阶段数据源：
   - `list_events()`：启动只读事件清单，**startup 数据文件打开 0 次**；
   - `begin_event()`：只返回当前事件特征（`phase=features_only`，`parsed_label=False`）；
   - `read_feedback()`：先做封存核验（事件/样本集合/特征哈希/模型摘要/文件 SHA），
     通过后才解析标签（`parsed_label=True`）；
   - `enter_recovery()`：`--resume` 后所有重读记 `recovery` 阶段；
   - 三阶段文件访问审计写入 `audit/file_access_audit.json`。
3. 轴承/发动机新增两阶段源（`tasks/regression_stream_source.py`），气体复用已验收的
   T7 两阶段源（`harness/data_source.py`）。
4. 训练/门控/未来批次隔离：候选只用 `init_fit + 已评分事件` 样本训练；门控在下一到达事件
   做前向影子；独立门控块（到达后）不参与拟合；晋升只从下一事件生效；锁定数据（batch9/10、
   bearing 3_5、engine test/RUL）从不打开。

## 1. 统一入口命令

```powershell
cd D:/zhixun-engine
$env:PYTHONUTF8='1'
# 三任务各一条命令：同一启动内自动跑 E0 静态 + E2 自适应
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --out-root outputs/experiments/d4-stream --experiment-id gas-stream-r1-20261112T143000Z
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task B --out-root outputs/experiments/d4-stream --experiment-id bearing-stream-r1-20261112T143000Z
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task C --out-root outputs/experiments/d4-stream --experiment-id engine-stream-r1-20261112T143000Z
# 恢复同一运行（读持久状态；不重复推进游标/训练/扣预算）
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --experiment-id gas-stream-r1-20261112T143000Z --resume
# 合成故障验证套件（硬杀恢复/延迟缺失/重复回执/候选失败/回滚）
./.venv/Scripts/python.exe -X utf8 scripts/run_stream_fault_suite.py suite
# Mock 决策链（零网络）：合法提案→训练许可→候选门控；非法动作规则回退
./.venv/Scripts/python.exe -X utf8 scripts/validate_qwen_native.py mock-chain
```

每任务预注册配置：`configs/drift/{gas,bearing,engine}_stream_r1.json`
（事件序、E0/E2 口径、触发/门控/监测/回滚阈值、训练预设、预算，运行前冻结、运行期间不变）。

## 2. 账本与恢复

同一 SQLite 账本（`ledgers/ledger.sqlite` + `ledgers/events.jsonl`）绑定：

| 事实 | 表/阶段 | 说明 |
|---|---|---|
| 事件与样本集合 | `events` / `seals` | `sample_set_hash`、`feature_hash`、`n_samples` |
| 模型摘要 | `artifacts` / `seals` | 初始 E0/E2 同日同起点；候选 sha256；晋升/回滚前后 sha |
| 反馈 | `feedback` / `FEEDBACK` 阶段 | 封存核验后释放；延迟事件后续补评分（`LATE_OK`） |
| 提案 | `proposals` / `DECIDE` | 来源、诊断 sha、五级校验、reason_code |
| 训练许可 | `training_permits` / `PERMIT` | 拟合事件清单、样本数、预设、预算快照 |
| 门控 | `gates` / `GATE`、`GATE_BLOCK` | 前向影子/独立门控块、候选 vs 现役 vs 静态、支持数 |
| 发布回执 | `releases` / `PUBLISH`+`RECEIPT` | `LOCAL_LOOPBACK` 回执与候选 sha 绑定、重复回执幂等 |
| 实际生效批次 | `effects` / `EFFECT`、`ROLLBACK` | 晋升只从下一事件生效；回滚恢复上一稳定版本 |
| 预算 | `budget_events` / 状态 `budget` | 候选/晋升/回滚硬上限，重复提交不重复扣 |
| 监测 | `monitoring` / `MONITOR` | 与门控分离；缺标签 `UNJUDGEABLE`，支持不足 `DEFER` |

状态：`state/state.json`（原子替换）+ `state/journal.jsonl`（哈希链）；
恢复时校验 journal/游标历史、比对 config/流指纹、`source.enter_recovery()`，
已完成阶段跳过；合成故障套件验证 6 个硬杀点（SEAL/TRAIN/GATE/EFFECT/MONITOR/ROLLBACK）
子进程 exit 70 → `--resume` 后语义摘要、预算、游标与基线一致。

## 3. 三任务最终验收运行（同一启动，E0 静态 + E2 自适应）

| 任务 | run-id | 事件 | 结果 | 晋升/回滚 | 检查 |
|---|---|---|---:|---|---|
| A 气体 | `gas-stream-r1-20261112T143000Z` | batch3–8 共 6 事件（DEV_REPLAY） | **IMPROVE** | 晋升 1（dev-02 门控 PASS → dev-03 生效），回滚 0（dev-04 告警但条件不满足） | 12/12 PASS |
| B 轴承 | `bearing-stream-r1-20261112T143000Z` | dev 3 设备 + 门控 2 设备 | **MAINTAIN** | 无晋升（候选 2 次前向门控/独立门控均 **DEFER：单设备支持不足**） | 12/12 PASS |
| C 发动机 | `engine-stream-r1-20261112T143000Z` | FD002/FD004 12 事件 + FD003 门控块 | **MAINTAIN** | 无晋升（前向门控 REJECT：+0.98% 未达改善门槛；独立门控 REJECT：+5.73% 回归） | 12/12 PASS |

### 3.1 气体逐事件对照（固定六类 Macro-F1，E0=静态官方 MLP，E2=触发式全层续训冠军）

| 事件 | batch | n | E0 | E2 | E2−E0 | 决策 | 监测 |
|---|---|---:|---:|---:|---:|---|---|
| gas-mlp-dev-01 | batch3 | 1586 | 0.593897 | 0.593897 | +0.000000 | TRAIN（触发） | — |
| gas-mlp-dev-02 | batch4 | 161 | 0.489335 | 0.489335 | +0.000000 | TRAIN（触发） | — |
| gas-mlp-dev-03 | batch5 | 197 | 0.522500 | **0.819867** | **+0.297367** | KEEP | OK |
| gas-mlp-dev-04 | batch6 | 2300 | 0.322759 | **0.602683** | **+0.279924** | TRAIN | **ALERT**（回滚条件不满足：macro_f1 > 参照−0.02 且仅 1 次告警） |
| gas-mlp-dev-05 | batch7 | 3613 | 0.326685 | **0.576012** | **+0.249327** | TRAIN | OK |
| gas-mlp-dev-06 | batch8 | 294 | 0.266411 | **0.331008** | **+0.064597** | TRAIN | OK |

聚合：E0 均值 0.420265 → E2 均值 0.568800（**Δ=+0.148536**），4 个事件改善 ≥0.02、0 个退化，
最差批 Δ=+0.064597 → 达到预注册「提升」标准。
晋升：`cand-A-1-1`（门控事件 dev-02，PASS）自 **dev-03** 生效；其余 2 个候选门控 REJECT。
监测：dev-04 precision_c4=0.0476（<0.25）且 FAR=0.1761（>0.10）双告警；macro_f1 相对 E0
+0.2799、相对晋升前现役（dev-02 0.489335）−0.02 阈值 0.4693 未跌破；单次告警不满足连续 2 次
→ `ROLLBACK_CONDITIONS_NOT_MET`，记录并继续（与 r2 预期一致：无回滚）。
说明：本运行是新 run-id 的 DEV_REPLAY，E2 数值与 r2 封存不是逐位一致（拟合池/训练配比按本
轮预注册配置重新登记），不与 r2 混表。

### 3.2 轴承逐事件对照（分钟级 RMSE；E0/E2 同起点）

| 事件 | 设备 | n | E0 RMSE | E2 RMSE | 高估率 | 决策/门控 |
|---|---|---:|---:|---:|---:|---|
| bearing-dev-01 | Bearing2_1 | 491 | 171.815 | 171.815 | 0.375 | TRAIN（探索预算） |
| bearing-dev-02 | Bearing2_2 | 161 | 404.128 | 404.128 | 0.590 | KEEP |
| bearing-dev-03 | Bearing2_3 | 533 | 127.827 | 127.827 | 0.445 | KEEP；候选前向门控 **DEFER**（1 台设备，支持不足；候选相对 −4.40% 也未采纳） |
| bearing-gate-01 | Bearing2_4 | 42 | 390.815 | 390.815 | 0.952 | 独立门控 **DEFER**（42<200 样本） |
| bearing-gate-02 | Bearing2_5 | 339 | 866.072 | 866.072 | 0.808 | 独立门控 **DEFER**（1 台设备 <2） |

结论：MAINTAIN（E2 全程保持静态基线，未发生退化）；候选 `cand-B-1-1`（832 步）**证据不足**，
按预注册规则不晋升——单个门控设备/薄设备不足以支持在线更新，符合 D0-3「支持不足判 DEFER」。

### 3.3 发动机逐事件对照（循环 RMSE；E0/E2 同起点）

| 事件 | n | E0 RMSE | E2 RMSE | 高估率 |
|---|---:|---:|---:|---:|
| rul-dev-01 (FD002 1–43) | 8684 | 44.775 | 44.775 | 0.610 |
| rul-dev-02 | 8555 | 46.577 | 46.577 | 0.564 |
| rul-dev-03 | 9437 | 50.424 | 50.424 | 0.513 |
| rul-dev-04 | 9386 | 44.088 | 44.088 | 0.496 |
| rul-dev-05 | 8357 | 41.227 | 41.227 | 0.579 |
| rul-dev-06 | 9340 | 46.555 | 46.555 | 0.504 |
| rul-dev-07 (FD004) | 10418 | 53.594 | 53.594 | 0.499 |
| rul-dev-08 | 10179 | 62.404 | 62.404 | 0.581 |
| rul-dev-09 | 10296 | 63.617 | 63.617 | 0.523 |
| rul-dev-10 | 10420 | 61.894 | 61.894 | 0.564 |
| rul-dev-11 | 10312 | 69.023 | 69.023 | 0.472 |
| rul-dev-12 | 9624 | 53.974 | 53.974 | 0.579 |
| rul-gate-01 (FD003 86–100) | 3636 | 73.581 | 73.581 | 0.559 |

聚合：E2 = E0（MAINTAIN）；E0 均值 RMSE 54.66 循环。
候选 `cand-C-1-1`（6711 步）：rul-dev-02 前向门控 **REJECT**（相对 +0.98%，未达 −1% 改善门槛，
高估率改善 −4.68pp 但 RMSE 未改善）→ 不晋升；FD003 86–100 独立门控 **REJECT**（相对 +5.73%），
与 D2 训练对照「接续收益未迁移到未参与拟合整机」的结论一致。

## 4. 资源与成本（Windows 本机，CPU，无 GPU/云）

| 任务 | 墙钟 | CPU | 峰值 RSS | 训练秒 | 推理秒 | 候选数 | 训练步数 | Qwen/云端 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A 气体 | 25.219 s | 9.062 s | 191.13 MB | 1.740 | 15.533 | 3 | 815 | 0 / 0 |
| B 轴承 | 25.839 s | 20.547 s | 53.75 MB | 0.807 | 7.347 | 1 | 832 | 0 / 0 |
| C 发动机 | 95.097 s | 69.188 s | 281.17 MB | 4.957 | 52.906 | 1 | 6,711 | 0 / 0 |
| 合成故障套件 | 约 2 分钟 | — | — | — | — | — | — | 0 / 0 |
| Mock 决策链（2 个 run） | 约 50 s | — | — | — | — | 6 | — | 0 / 0 |

绝对数字只作量级参考（同机并发、未绑核）；逐事件耗时见各 run 的 `result.json`。

## 5. 证据路径

```
outputs/experiments/d4-stream/
  gas-stream-r1-20261112T143000Z/{result.json,checks.json,per_event.json,per_event_table.md,
      state/,seals/,arms/,candidates/,gates/,diagnosis/,decisions/,monitoring/,
      ledgers/{ledger.sqlite,events.jsonl,ledger-export/},audit/file_access_audit.json}
  bearing-stream-r1-20261112T143000Z/…
  engine-stream-r1-20261112T143000Z/…
  synthetic-fault-20261112T123926Z/{suite.json,baseline/,points/,scenarios/}
outputs/experiments/d4-qwen/
  qwen-models-20261112T1335Z/models.json
  qwen-probe-20261112T1345Z/{probe.json,usage.jsonl,native_provider_audit.jsonl}
  qwen-diagnosis-20261112T1350Z/{diagnosis_decision.json,usage.jsonl}
  mock-chain-20261112T143000Z/mock-chain.json
```

## 6. 结论（对应最终三问）

1. **能否无人值守跑完？** 能。三任务各一条命令一次启动完成 6/5/13 个事件的
   预测→封存→反馈→评分→诊断→决策→训练许可→候选训练→前向门控→晋升/回滚→监测→报告；
   12/12 checks 全 PASS；合成故障套件 14/14 PASS（6 个硬杀点恢复语义/预算/游标一致、
   重复回执幂等、延迟反馈补评分、缺失反馈不伪造、候选失败继续、回滚下一事件生效）。
2. **漂移后能否守住静态基线？** 能。B/C 未被门控批准更新的情况下 E2 全程等于 E0（MAINTAIN），
   没有出现"更新反而更差"的实际生效；气体 E2 在晋升后 4 个事件均高于 E0（最差批仍 +0.065）。
3. **收益是否在晋升后的批次实际出现、成本多少？** 气体收益出现在晋升后的 dev-03/04/05/06
   （Δ=+0.297/+0.280/+0.249/+0.065），训练成本 3 个候选 815 步、1.74 s、推理 15.5 s、墙钟 25.2 s；
   B/C 的候选没有通过门控（DEFER/REJECT），因此没有"晋升后实际收益"——如实记为证据不足/维持。

## 7. 未完成 / 限制

1. 气体 batch3–8 已被开发过程观察：本运行是 DEV_REPLAY，不是独立证据，也不构成正式晋升依据；
2. 轴承 dev 流只有 3 台设备、门控 2 台薄设备：在线更新的支持数不足，无法证明收益；
3. 发动机门控块 FD003 86–100 在 dev 流之后到达，无法产生"下一事件生效"，只作独立门控证据；
4. 真实 Qwen 决策未接入真实数据流（按授权只做纯合成证据联调）；真实平台 SDK/评分/凭据/
   额度缺失，`PLATFORM` 证据未产生；
5. Linux/镜像/4 核 8 GB 资源限额未实测（本轮 Windows 完成）；正式提交按授权另行执行。

## 8. 气体 batch6 甲苯→乙醛专项（配套实验）

`scripts/run_gas_batch6_acetald.py`（预注册 `configs/data_splits/gas_batch6_acetald_r1.json`）：
同起点（r2 冠军候选1）、同拟合范围（init_fit+batch3–5，3293 行）、同步数（290 步），
比较普通全层续训与针对甲苯→乙醛错分的定向重采样候选；batch6 先封存 E0/冠军/两候选预测
再读标签。结果 **REJECT**：定向候选乙醛召回 0.8621→0.9310 提高，但甲苯→乙醛错分率
0.8844→0.8929 反而略升、Macro-F1 −0.0254、乙醇召回 −1.56pp，不满足预注册门槛。
证据：`outputs/experiments/d4-gas-batch6/gas-batch6-acetald-20261112T205000Z/`；
详见 `docs/delivery-index.md` §11.5。

## 9. 第四轮（2026-11-12 晚）：Qwen 决策入口与三任务 r4 优化

### 9.1 Qwen 决策入口

- `stream --decision-policy qwen`：真实 PyTRiO 提案接入实际决策点；证据包含逐类错分/
  输入漂移/候选历史/剩余预算；异常/超时/非法 JSON/证据越界/预算耗尽→规则回退。
- 授权守卫：真实证据默认零网络 fail-closed（`EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`）；
  真实 Qwen 只允许合成证据（本轮 2 调用/3135 tokens，预算 4000）。
- 真实 Qwen 合成运行 `outputs/experiments/d5-qwen/syn-qwen-real-r1/`（20/20 checks）：
  `TRAIN` 提案→PERMIT→候选→GATE PASS→晋升；同配置 rule 对照 `syn-rule-control-r1`
  semantic_digest 相同。说明：`docs/qwen-decision-stream.md`。

### 9.2 三任务 r4 正式运行（同一启动，E0 静态 + E2 自适应）

| 任务 | run | 结果 | 结论 |
|---|---|---|---|
| A 气体 | `outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z`（batch3–8，rule） | E2 均值 **0.688993**（r1 0.568800，+0.120193），2 晋升/3 候选/0 回滚，14/14 checks | IMPROVE；目标 0.70 差 0.011007 |
| B 轴承 | `outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z`（3 dev + 2 门控，rule） | E2=E0（均值 RMSE 392.131），候选 affine DEFER，14/14 checks | MAINTAIN（不晋升） |
| C 发动机 | `outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z`（12 dev + FD003 门控，rule） | dev pooled 54.449→54.333（−0.21%），残差 clip5 晋升，14/14 checks | MAINTAIN（FD003 +1.24% 方向不一致） |

### 9.3 规则/Mock/Qwen 同配置矩阵

`outputs/experiments/d5-final/`：每任务 rule / mock（零网络替身）/ qwen（真实策略，
授权前 fail-closed）三跑，同数据流+候选菜单+预算；逐事件决策差异与指标变化见
`matrix-*.json`、`compare-*/comparison.{json,md}`，汇总见 `docs/round4-report.md` §6。
真实证据 qwen 与 rule 决策/指标完全一致（零网络）；Mock 替身在气体上提前训练第 3 候选
导致 batch8 失去晋升（E2 均值 −0.0653），说明决策纪律对指标有实际影响。

### 9.4 红线与限制

- `scripts/round4_verify.py`：14 个交付 run 全 PASS（锁定数据 0 打开、先封存后开标签、
  预算不超限、真实证据 qwen 零调用、配置 sha 一致）。
- 全量单测 474 项 OK（5 skip）；既有 d0–d4 运行只读未改写；四任务 d5 运行零云端/GPU。
- 限制：真实 Qwen 在真实 dev replay 上的决策质量待外发授权；气体 batch3/4 结构上等于
  E0；轴承缺少未见工况覆盖；发动机只训练一次未逐事件重训。详见 `docs/round4-report.md` §8。
