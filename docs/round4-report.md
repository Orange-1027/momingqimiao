# 第四轮交付报告（2026-11-12 晚，Windows 本地）

> 状态：**本地开发完成版**。本轮不涉及 Linux/镜像、云端同步或正式提交。
> 证据类别：气体/轴承/发动机真实事件均为 `A_SIMULATED`（本地 A 包模拟，开发回放）；
> 合成夹具/合成证据为 `SYNTHETIC_ONLY`；真实 Qwen 采样路由为 `PLATFORM_LLM`。
> 本报告数字全部来自 `outputs/experiments/d5-*/**/result.json` 等 run 产物。
>
> 相关文档：`docs/gas-round4.md`、`docs/bearing-round4.md`、`docs/engine-round4.md`、
> `docs/qwen-decision-stream.md`、`docs/live-stream.md`（第四轮节）、`docs/delivery-index.md`。

## 0. 本轮范围、目标与授权边界

### 0.1 目标与结果总览

| 编号 | 目标 | 结果 |
|---|---|---|
| R4-1 | 真实 Qwen 接入统一 `stream` 决策入口（逐类错分/输入漂移/历史候选/剩余预算→KEEP/TRAIN+预设；Harness 执行训练许可/候选评估/晋升；异常回落规则） | **已完成**：真实 Qwen 合成证据运行 20/20 checks，提案 `TRAIN`→PERMIT→候选→GATE PASS→晋升；真实证据默认 fail-closed（零网络全规则回退）。真实证据对照待外发授权 |
| R4-2 | 气体 batch3–8 固定六类等权 Macro-F1 0.5688 → 0.70（冲刺 0.80） | **0.688993**（+0.120193）；目标差 **0.011007**；最差批 0.3310→0.4893；batch6 甲苯→乙醛率 0.844→0.0021 |
| R4-3a | 轴承整根留出筛选候选 + 跨设备/跨工况 RMSE + RUL 高估率 | **MAINTAIN**（不晋升）；8 个 LOO 候选均未过预注册门槛；条件感知第二周期证伪；门控设备候选 −19%/−22% 但不可晋升。剩余瓶颈=未见工况覆盖 |
| R4-3b | 发动机同整机切分 MLP vs 残差 vs 轻量时序，独立工况仍有收益者优先 | **MAINTAIN**：整机相对特征残差 clip5 晋升，dev pooled 54.449→54.333（−0.21%），FD002 −1.03%，FD004 +0.19%，FD003 门控 +1.24%；离线最佳 clip10 −1.78% 但门控超守卫 |
| R4-4 | 同数据流/候选菜单/预算对照规则与 Qwen，交付基线/最佳结果/逐批变化/成本/复现命令 | **已完成本地部分**：rule/mock/qwen 同配置矩阵 9 跑全 PASS；真实 Qwen 合成证据 vs 规则语义摘要相同；真实证据 Qwen fail-closed；Mock 替身改变气体训练时点导致 −0.0653 |

### 0.2 授权与数据边界（红线）

- **真实项目诊断摘要外发未授权**：真实 Qwen 只允许 `SYNTHETIC_ONLY` 证据；真实
  `A_SIMULATED` 数据流下 `--decision-policy qwen` 默认 fail-closed（零网络、全规则回退，
  `reason_code=EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`）。显式开关
  `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1` 仅在明确授权后由人设置（已单测覆盖放行路径）。
- **真实 Qwen 调用预算**：本轮共 2 次逻辑请求 / 3135 tokens（1408+124、1484+119，
  预算 4000 tokens，`finish_reason=stop`），此后未再发起任何真实调用。
- 锁定数据未读：气体 `batch9/10`、轴承 `Bearing3_5`、发动机官方 `test_FD00x`/`RUL_FD00x`
  全部 0 次打开（14 个交付 run 由 `scripts/round4_verify.py` 核验，见 §7.1）。
- 先封存后开反馈：startup 打开 0 次、标签只在封存核验后解析（`seal_before_label` PASS）。
- 本轮四任务所有 d5 运行 `cloud_writes=0`、`gpu_seconds=0`；未提交 git、未做正式提交。

## 1. Qwen 决策接入统一 Harness（R4-1）

### 1.1 实现

| 文件 | 作用 |
|---|---|
| `src/zhixun_engine/adapters/llm/live_decision.py` | `LiveQwenDecisionEngine`：授权守卫（基于**运行时事件源身份**，非仅配置声称）→ LIVE/Provider 就绪 → 调用/Token 预算 → 构造 ≤900 token 聚合证据包 → `NativePyTrioProvider.propose`；guard 全部零网络，任何异常由执行器回落规则并记录 reason_code |
| 证据包内容 | 逐类错分（confusion_matrix/per_class/misclassification）、输入漂移（status/top_features/aggregate）、事件历史、候选历史（preset/门控/晋升/生效/指标变化）、剩余预算（候选/晋升/回滚/Qwen 调用/Token）、菜单（preset_id + 本 run 配置的 description）；evidence_ids 严格取诊断白名单子集；不含逐样本数据 |
| `src/zhixun_engine/harness/live_runner.py` | `policy=qwen` 构造真实 Provider；修复既有 bug：`source.kind=synthetic_fixture` 此前误接真实 gas 驱动（会把真实数据标成 SYNTHETIC_ONLY），现注入合成 driver/source；`result.resources.qwen_calls/qwen_tokens` 记录真实用量；`result.llm` 授权/调用/预算/守卫节 |
| `src/zhixun_engine/harness/live_stages.py` | `_decide` 记录真实 proposal/usage/guard；新增分类逐类错分/混淆矩阵进出诊断（回归任务降级为 RMSE/高估摘要）；preset 双层 fail-closed（`_validate_proposal` 与 `_maybe_train`，未登记 preset 拒绝训练并留痕） |
| `scripts/run_unified_harness.py` | `stream --decision-policy qwen`、`--llm-config`；合成夹具接线 |
| `configs/drift/synthetic_qwen_r1.json` | 真实 Qwen 合成联调预注册配置（`max_qwen_calls=2`、`max_qwen_tokens=4000`） |

### 1.2 真实 Qwen 合成联调（`PLATFORM_LLM`，合成证据）

run：`outputs/experiments/d5-qwen/syn-qwen-real-r1/`（COMPLETED，20/20 checks PASS，
source=`synthetic_live_source`，evidence_class=`SYNTHETIC_ONLY` 且与源身份一致，
`semantic_digest=6945dd34…cfa3`）。

| 事件 | Qwen 真实提案 | 五级校验 | Harness 执行 |
|---|---|---|---|
| syn-dev-01 | `TRAIN`（PYTRIO，preset=`synthetic-preset`，2 条白名单证据） | 通过 | PERMIT `permit-cand-A-1-1`（init_fit+syn-dev-01，360 样本）→ TRAIN 候选 `cand-A-1-1`（sha `db05466a…`） |
| syn-dev-02 | `KEEP`（PYTRIO，理由：性能无改善且候选 PROMOTION_PENDING） | 通过 | 同事件前向 GATE `PASS`（候选 macro-F1 0.8366 vs 现役 0.5049，Δ+0.3317）→ 晋升 decided=dev-02、effective=dev-03 |
| syn-dev-03..05 | 预算耗尽 | `BUDGET_EXHAUSTED` | 规则回退，零网络 |

调用登记：`decisions/qwen_calls.jsonl`（call1 1408+124、call2 1484+119 tokens，均
`finish_reason=stop`，prompt_sha 逐条记录）、`audit/native_provider_audit.jsonl`
（脱敏，`credentials_logged=false`）、`decisions/qwen_usage.json`；证据链：
`ledgers/ledger-export/training_permits.json`、`gates/cand-A-1-1.json`、
`candidates/cand-A-1-1/artifact.json`、`ledgers/ledger-export/effects.json`、`result.json.llm`。

**结论：真实 Qwen 提案可真实触发训练许可→候选训练→门控→晋升，不是仅结构校验。**

### 1.3 真实证据 fail-closed 与零网络 Mock 对照

| run | 配置/数据 | 结果 |
|---|---|---|
| `outputs/experiments/d5-qwen/gas-qwen-failclosed-r1/` | gas batch3–8（`A_SIMULATED`） | COMPLETED 20/20；`qwen_calls=0`；6/6 事件 `RULE_FALLBACK / EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`；`semantic_digest` 与已验收 rule 基线完全相同（`a42abf50…`） |
| `outputs/experiments/d5-qwen/gas-mock-compare-r1/` | 同上，`mock` 零网络 | COMPLETED 14/14；提案→PERMIT→候选→GATE 全链路；相对 rule 唯一训练差异：第 3 个候选训练时点 dev-03 vs dev-04（325 vs 415 steps），晋升/逐事件指标一致，训练步数 −90 |
| `outputs/experiments/d5-qwen/bearing-mock-compare-r1/` | 轴承 r1 流，`mock` | COMPLETED 14/14；3/3 `MOCK_PROVIDER` TRAIN；候选 `cand-B-1-1` 832 steps，门控 DEFER（支持不足） |
| `outputs/experiments/d5-qwen/engine-qwen-failclosed-r1/` | 发动机 r1 流，`qwen` | COMPLETED 20/20；12/12 `RULE_FALLBACK / EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`，`qwen_calls=0` |

### 1.4 授权缺口（必须如实报告）

真实 dev replay 上**没有**发送真实项目诊断摘要，因此“真实 Qwen 在真实气体/轴承/发动机
数据流上的决策差异与指标影响”尚未产生；真实证据路径由规则/Mock 替身覆盖。授权后补跑只需：

```powershell
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
$env:ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED = '1'
$env:ZHIXUN_PYTRIO_PYTHON = '<已登录 pytrio 的解释器>'
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --config configs/drift/gas_stream_r4.json --decision-policy qwen `
  --out-root outputs/experiments/d5-final --experiment-id gas-qwen-authorized
```

## 2. 三任务基线（本轮优化对照的起点）

基线均为已验收 `d4-stream` 运行（`A_SIMULATED` / DEV_REPLAY；本轮只读、未重跑）。

### 2.1 气体（统一 stream r1，rule）

run `outputs/experiments/d4-stream/gas-stream-r1-20261112T143000Z`；E2 均值 **0.5688**，
E0 0.4203，Δ+0.1485；晋升 1 次（cand-A-1-1 自 dev-03 生效），回滚 0。

| 事件 | 批 | n | E0 | E2 | 乙醛 prec/rec | 甲苯→乙醛 | 乙醇 recall |
|---|---|---|---:|---:|---:|---:|---:|
| gas-mlp-dev-01 | batch3 | 1586 | 0.5939 | 0.5939 | 0 / 0 | — | 0.986 |
| gas-mlp-dev-02 | batch4 | 161 | 0.4893 | 0.4893 | 0 / 0 | — | 0.516 |
| gas-mlp-dev-03 | batch5 | 197 | 0.5225 | 0.8199 | 0.978 / 0.978 | — | 1.000 |
| gas-mlp-dev-04 | batch6 | 2300 | 0.3228 | 0.6027 | 0.048 / 0.690 | 0.8437 | 0.944 |
| gas-mlp-dev-05 | batch7 | 3613 | 0.3267 | 0.5760 | 0.921 / 0.172 | 0.0194 | 0.978 |
| gas-mlp-dev-06 | batch8 | 294 | 0.2664 | 0.3310 | 0.500 / 0.061 | 0.0000 | 1.000 |

### 2.2 轴承（统一 stream r1，rule）

run `outputs/experiments/d4-stream/bearing-stream-r1-20261112T143000Z`；E2=E0（MAINTAIN），
5 事件均值 RMSE 392.13；官方包原样评估（init_valid 1_4/2_4/3_4）RMSE 681.16。

| 事件 | 设备 | n | E0=E2 RMSE（分钟） | MAE | 高估率 | 高估 P95 |
|---|---|---|---:|---:|---:|---:|
| bearing-dev-01 | Bearing2_1 | 491 | 171.815 | 137.89 | 0.375 | 182.96 |
| bearing-dev-02 | Bearing2_2 | 161 | 404.128 | 233.51 | 0.590 | 1006.10 |
| bearing-dev-03 | Bearing2_3 | 533 | 127.827 | 97.62 | 0.445 | 211.08 |
| bearing-gate-01 | Bearing2_4（门控） | 42 | 390.815 | 328.15 | 0.952 | 706.21 |
| bearing-gate-02 | Bearing2_5（门控） | 339 | 866.072 | 669.07 | 0.808 | 1538.45 |

### 2.3 发动机（统一 stream r1，rule）

run `outputs/experiments/d4-stream/engine-stream-r1-20261112T143000Z`；12 dev 事件均值
RMSE **54.75 cycles**；独立门控 FD003 86–100 = 73.58。

| 事件 | 整机区间 | n | E0=E2 RMSE | 高估率 |
|---|---|---:|---:|---:|
| rul-dev-01 | FD002 1–43 | 8684 | 44.775 | 0.610 |
| rul-dev-02 | FD002 44–86 | 8555 | 46.577 | 0.564 |
| rul-dev-03 | FD002 87–129 | 9437 | 50.424 | 0.513 |
| rul-dev-04 | FD002 130–172 | 9386 | 44.088 | 0.496 |
| rul-dev-05 | FD002 173–215 | 8357 | 41.227 | 0.579 |
| rul-dev-06 | FD002 216–260 | 9340 | 46.555 | 0.504 |
| rul-dev-07 | FD004 1–42 | 10418 | 53.594 | 0.499 |
| rul-dev-08 | FD004 43–84 | 10179 | 62.404 | 0.581 |
| rul-dev-09 | FD004 85–126 | 10296 | 63.617 | 0.523 |
| rul-dev-10 | FD004 127–167 | 10420 | 61.894 | 0.564 |
| rul-dev-11 | FD004 168–208 | 10312 | 69.023 | 0.472 |
| rul-dev-12 | FD004 209–249 | 9624 | 53.974 | 0.579 |
| rul-gate-01 | FD003 86–100（门控） | 3636 | 73.581 | 0.559 |

## 3. 气体优化（R4-2）

### 3.1 方法与预注册

- 预注册配置：`configs/drift/gas_stream_r4.json`，sha256 `49dd66e7…9acbc`（=运行
  `config_sha256`，运行前后未变）。**只改 `fit_rule.presets` + description/menu**；
  `trigger_rule / gate_rule / monitoring / rollback_rule / budget / baseline_claim / source`
  与 r1 逐字相同（单测断言）。
- 三个真正不同的可执行 preset（rule 默认第 1 个，均含推理侧逐类先验校准）：
  1. `ls-invsqrt-calibrated`：label smoothing(0.05) + 逆 sqrt 类权重 + 逐类先验校准
     （甲苯额外增益、乙醛温和提升）——同时压制甲苯→乙醛误报与乙醛漏报；
  2. `wce-invsqrt-calibrated`：逆 sqrt 类权重加权 CE + 先验校准（无平滑，加权损失对照）；
  3. `full-layer-calibrated`：r2 全层续训 + 同一套先验校准（校准增益对照）。
- 归因（因果，只读既有封存预测+诊断）：batch3–5 无甲苯，r1 冠军只见过 batch3 标签，
  batch6 首次出现 467 条甲苯→394 条判成乙醛；batch7/8 反向漏报乙醛。方案空间对照：
  特征侧逐批标准化 **REJECT**（破坏类间判别，首个候选门控失败）；分类损失（类权重/平滑/
  focal）**有效**；历史回放/重采样有用但不充分；推理校准是最大单一杠杆；增加 epoch 无增益。

### 3.2 最终 stream 结果（rule，`outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z`）

COMPLETED，14/14 checks PASS，verdict **IMPROVE**（`mean_delta=+0.268729`、
`worst_batch_delta=+0.222924`、4 改进/0 退化），2 晋升/3 候选/0 回滚，batch9/10 打开 0。

| 事件 | 批 | n | E0 | **E2** | r1 E2 | E2−r1 | 乙醛 prec/rec | 甲苯→乙醛 | 乙醇 recall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| gas-mlp-dev-01 | batch3 | 1586 | 0.5939 | 0.5939 | 0.5939 | 0 | 0 / 0 | — | 0.986 |
| gas-mlp-dev-02 | batch4 | 161 | 0.4893 | 0.4893 | 0.4893 | 0 | 0 / 0 | — | 0.516 |
| gas-mlp-dev-03 | batch5 | 197 | 0.5225 | **0.8105** | 0.8199 | −0.0094 | 0.977 / 0.935 | — | 1.000 |
| gas-mlp-dev-04 | batch6 | 2300 | 0.3228 | **0.8491** | 0.6027 | **+0.2464** | 0.909 / 0.345 | **0.0021** | 0.944 |
| gas-mlp-dev-05 | batch7 | 3613 | 0.3267 | **0.6674** | 0.5760 | **+0.0914** | 1.000 / 0.0013 | 0.0000 | 0.995 |
| gas-mlp-dev-06 | batch8 | 294 | 0.2664 | **0.7236** | 0.3310 | **+0.3926** | 0.500 / 0.061 | 0.0000 | 1.000 |
| **均值** | | | **0.420265** | **0.688993** | 0.568800 | **+0.120193** | | | |

- 晋升：`cand-A-1-1` dev-02 GATE PASS（Δmacro +0.137、Δrecall_c4 +0.633）→ dev-03 生效；
  `cand-A-4-3` dev-05 GATE PASS（Δmacro +0.132、Δrecall_c4 +0.192）→ dev-06 生效；
  `cand-A-2-2` dev-03 REJECT（Δmacro +0.0141 < 0.02）。
- 结构性问题修复：batch6 甲苯→乙醛率 **0.8437→0.0021**、乙醛精确率 **0.048→0.909**、
  batch8 macro-F1 **0.3310→0.7236**。
- 成本：wall 27.53 s、训练 1.82 s、推理 15.24 s、815 训练步、峰值 RSS 193.09 MiB、
  Qwen/云/GPU 0。
- 离线因果轨迹与真实 stream 逐批差异 ≤1e-6（`docs/gas-round4.md` §6），说明
  worker 侧加权/平滑训练与离线同语义。

### 3.3 目标达成与剩余瓶颈

- **目标 0.70：未达成，差 0.011007**；冲刺 0.80 未达成。当前 0.688993 为本轮最佳可复现结果。
- 瓶颈（按影响排序）：① **batch3/4 的 E2 在结构上等于 E0**（合计 1.083232，占目标
  25.8%）：首候选最早 dev-03 生效，dev-01/02 只能封存 E0 预测；② **batch7 乙醛**
  （0.6674，真值 744 条但召回 0.0013）：batch7 使用的仍是只见过 batch3 标签的冠军；
  ③ batch5 0.8105 已接近该批上限（五类有支持，满值 5/6≈0.833）；④ 触发规则耦合：
  dev-03（batch5）E2 已好不触发训练，batch7 用不到 batch5 标签；只放宽 batch6 门控
  不够，必须同时改触发时点（下一预注册周期建议）。
- 下一周期建议（已在 docs 记录）：预注册“按支持度/漂移诊断触发的固定训练时点”、
  batch3/4 的 E2 预适配初始化（仅 init_fit，需明确归因）或允许 Qwen 在诊断支持下
  指定训练时点与 preset。

## 4. 轴承优化（R4-3a）

### 4.1 协议（两周期，均先预注册后运行）

- 第一周期：整根留出（LEAVE-ONE-BEARING-OUT，9 折，train=其余 8 根，eval=留出 1 根；
  覆盖 35Hz12kN / 37.5Hz11kN / 40Hz10kN 三工况）；门槛=折均 ΔRMSE ≤−1%、最差整根
  ≤+2%、Δ高估率 ≤+2pp、最大 ΔP95 ≤5%、≥5/9 且每工况≥2/3 方向一致。
- 第二周期（stream-composition）：按 stream 实际时点构造 S1/S2/S3 拟合池
  （775/936/1469 行），评估=该时点未参与拟合整根 + validation，修正 control 偏差；
  1_5 仅审计、2_5 保持门控纯净不读、3_5 锁定。
- 预注册：`configs/experiments/bearing_loo_r4.json` sha `0b5510e2…`，
  `configs/experiments/bearing_loo_r4b.json` sha `ced7de9b…`；
  stream 配置 `configs/drift/bearing_stream_r4.json` sha `d7790216…`。

### 4.2 筛选结果

第一周期 8 个候选（control、续训 lr/epoch 网格、条件平衡、head-only、affine/ridge 残差）
**全部不达预注册门槛**：折均 ΔRMSE +2.05%（cap400 最优）～+11.90%，最差整根
+7.82%（residual-affine 最稳）～+65.98%；residual-affine 0/9 折改善。control 复现 T3：
681.1598 / 651.6267 / 664.6490（validation）。

第二周期 3 个条件化候选（global-affine / condition-aware-affine / segmented-affine）
**再次全部不达**：24 条评估聚合折均 ΔRMSE +21.15% / +47.86% / +28.45%，最差未拟合整根
+264.81% / +360.26% / +302.83%。逐工况揭示瓶颈：**35Hz12kN −40.2%、37.5Hz11kN −14.7%
（已见工况大幅改善），但 40Hz10kN（stream 拟合池从未出现）+69.7%/+125.1%/+86.4%**。
condition-aware 的逐样本 OOD 回退未能识别未见工况（40Hz 被判入 37.5Hz 类且在质心距离
包络内）→ 问题是**条件覆盖缺失**，不是校正公式。

### 4.3 stream 结果（rule，`outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z`）

COMPLETED，14/14 checks PASS，verdict **MAINTAIN**（E2=E0，5 事件均值 RMSE 392.131），
候选 1（`affine-scale-calib-v1`，775 行，a=0.8182，官方格式 checkpoint sha `ea3e9928…`），
晋升 0/回滚 0，Bearing3_5 打开 0。

| 事件 | 设备 | n | E0=E2 RMSE | 高估率 | 门控证据 |
|---|---|---|---:|---:|---|
| bearing-dev-01 | Bearing2_1 | 491 | 171.815 | 0.375 | TRAIN（探索预算） |
| bearing-dev-02 | Bearing2_2 | 161 | 404.128 | 0.590 | KEEP |
| bearing-dev-03 | Bearing2_3 | 533 | 127.827 | 0.445 | 前向守卫 PASS（−0.31%，高估 −12.57pp），但替代证据不满足 → DEFER `GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET` |
| bearing-gate-01 | Bearing2_4 | 42 | 390.815 | 0.952 | DEFER 支持不足（42<200）；候选实际 −18.98% |
| bearing-gate-02 | Bearing2_5 | 339 | 866.072 | 0.808 | DEFER 替代证据不满足；候选实际 −21.98%、高估 −1.77pp |

### 4.4 判定与剩余瓶颈

- **正式交付：MAINTAIN（不晋升）**，最佳可复现结果=官方 checkpoint 原样（validation
  RMSE 681.16；stream E2=E0 392.131）。按“没达到目标就交付当前最优+瓶颈”处理。
- 瓶颈：① 数据流缺少未见工况（40Hz）的获准样本或可验证的“未见工况不校正”强判别规则
  （逐样本条件分类器已被证伪）；② 门控需 ≥2 台 ≥200 样本独立设备，而 2_4=42、
  2_5 单台，流内结构性不足；③ 统一缩放对 40Hz 长轨迹灾难性退化（+50%~+265%），
  说明“全局幅度校正”不是可跨工况迁移的机制。
- 可追线索：affine 候选在独立门控设备 2_4/2_5 上 RMSE −19%/−22% 且高估下降，但当前
  预注册规则不允许以此晋升；下一周期需“条件覆盖 + 同条件替代证据”新预注册。

## 5. 发动机优化（R4-3b）

### 5.1 方法与数据边界

同一整机切分（`configs/data_splits/rul.json` 12 dev 事件=509 台；init_fit=FD001 1–60
raw；init_valid=FD001 61–80；门控 FD003 86–100；审计 FD001 86–100；官方 test/RUL 永不读）。
ONLINE 因果协议：事件 k 只用 init_fit+已评分 1..k-1。预注册对照
`outputs/experiments/d5-engine/engine-r4-compare-20261112T140207Z-300d53f9`
（17 checks 全 true，pre_registration sha `48073386…`）；stream 配置
`configs/drift/engine_stream_r4.json` sha `ef13a8f2…9e45`。

### 5.2 候选对照（相对 E0，ONLINE 因果；dev pooled RMSE 54.449）

| 方案族 | dev pooled | clean-holdout | FD002 | FD004 | FD003 门控 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 全层续训 control | +0.12% | +0.39% | — | — | +3.68% | 无收益（复现 r1） |
| 残差 Ridge 24 维 | 崩溃（+2e10%） | — | — | — | — | 不可用（跨工况外推爆炸，负结果保留） |
| 残差 HistGB 24 维 | −0.11% | — | +7.96% | — | +2.30% | 关键组超 +2% 拒绝 |
| **整机相对特征残差 clip3** | −0.79% | −1.00% | −1.06% | −0.74% | +0.19% | 方向一致但幅度小 |
| **整机相对特征残差 clip5（晋升）** | **−1.18%** | **−1.54%** | −1.57% | −1.12% | +0.41% | 过门槛、门控可控 |
| 整机相对特征残差 clip10 | −1.78% | −2.51% | −2.28% | −1.77% | +0.94% | 离线最佳，但 FD003 风险更高 |
| 30 周期 Ridge | +10.95% | — | +36% | — | — | 拒绝 |
| 30 周期 HistGB | −2.99% | −7.59% | — | — | −7.85% | 冻结单候选事件级最大恶化 +11.81%，需逐事件重训 |

STATIC 口径（仅 init_fit 拟合）temporal/residual 系列 +25%~+113285%：证明“跨工况不能
重学 RUL，只能对官方输出做有界、工况无关校正”。

### 5.3 stream 结果（rule，`outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z`）

COMPLETED，14/14 checks PASS，verdict **MAINTAIN**。候选
`engine-residual-unitrel-clip5-r4`（fit=init_fit+dev-01 20626 行）经 dev-02 前向门控
**−2.94% PASS**（高估率 −0.49pp）→ dev-03 生效；之后全 KEEP、监测全 OK、0 回滚。

| 事件 | n | E0 RMSE | E2 RMSE | E2−E0 | 高估率 |
|---|---:|---:|---:|---:|---:|
| rul-dev-01 | 8684 | 44.775 | 44.775 | 0 | 0.610 |
| rul-dev-02 | 8555 | 46.577 | 46.577 | 0 | 0.564 |
| rul-dev-03 | 9437 | 50.424 | 50.288 | −0.27% | 0.503 |
| rul-dev-04 | 9386 | 44.088 | 43.300 | −1.79% | 0.486 |
| rul-dev-05 | 8357 | 41.227 | 39.784 | −3.50% | 0.574 |
| rul-dev-06 | 9340 | 46.555 | 45.910 | −1.38% | 0.501 |
| rul-dev-07 | 10418 | 53.594 | 53.526 | −0.13% | 0.498 |
| rul-dev-08 | 10179 | 62.404 | 62.329 | −0.12% | 0.583 |
| rul-dev-09 | 10296 | 63.617 | 64.157 | +0.85% | 0.527 |
| rul-dev-10 | 10420 | 61.894 | 61.881 | −0.02% | 0.563 |
| rul-dev-11 | 10312 | 69.023 | 69.525 | +0.73% | 0.487 |
| rul-dev-12 | 9624 | 53.974 | 53.605 | −0.68% | 0.573 |
| rul-gate-01 | 3636 | 73.581 | 74.493 | +1.24% | 0.555 |

- dev pooled 54.449→54.333（−0.21%）；FD002 −1.03%、FD004 +0.19%、clean-holdout dev
  −0.70%；高估率 dev −0.10pp、门控 −0.36pp；成本 wall 71.3 s、推理 31.7 s、峰值 285 MiB。
- **判定 MAINTAIN**：整体未达 −1% 改善门槛；FD003 独立门控 RMSE +1.24% 方向不一致
  （但 MAE/高估率/P95 改善），不宣称独立工况净收益。
- 剩余瓶颈：① 规则 trigger 只在 dev-01 后训练一次，FD004 阶段仍用只见过 FD001+FD002
  的校正；离线证明“逐事件重训”可让 30 周期 HistGB 到 −2.99%（clean −7.59%），需下一
  预注册周期改 trigger 语义（或由 Qwen 指定事件 TRAIN）；② 24 维残差/30 周期 Ridge
  跨工况外推不可用；③ 本地口径非官方评分，候选制品不是官方 contest.cpu-mlp.v1 格式，
  平台侧需复验/固化。

## 6. 规则 vs Qwen 同数据流对照（R4-4）

### 6.1 对照设计

同一配置、同一候选菜单、同一预算，仅切换 `--decision-policy`：
`outputs/experiments/d5-final/` 下 gas/bearing/engine 各 rule / mock（零网络 Qwen 替身）
/ qwen（真实策略，默认 fail-closed）三次运行；matrix 脚本与逐事件对照文件：
`matrix-{gas,bearing,engine}-r4.json`、`compare-*-vs-{mock,qwen}/comparison.{json,md}`。

### 6.2 真实 Qwen 合成证据 vs 规则（`PLATFORM_LLM`）

- `syn-qwen-real-r1`（真实 Qwen，2 调用/3135 tokens）vs `syn-rule-control-r1`（规则）：
  **semantic_digest 相同**（`6945dd34…cfa3`：候选/门控/晋升/逐事件 E2/预算一致），差异仅在
  事件 1–2 决策来源（PYTRIO vs RULE）与事件 3–5 预算回退。
- 结论：真实 Qwen 在合成证据上做出了与规则一致的训练选择，并真实触发了训练链；
  合成证据不足以评估其“改变训练选择”的收益。

### 6.3 真实证据：Qwen fail-closed 与规则等价

| 任务 | rule 运行 | qwen 运行 | 决策 | 指标 | qwen_calls |
|---|---|---|---|---|---|
| 气体 | `gas-r4-rule-20261112T142942` | `gas-r4-qwen-20261112T142942` | 6/6 `RULE_FALLBACK / EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED` | 完全一致（0.688993） | 0 |
| 轴承 | `bearing-r4-rule-20261112T143131` | `bearing-r4-qwen-20261112T143131` | 5/5 规则回落 | 完全一致（392.131） | 0 |
| 发动机 | `engine-r4-rule-20261112T143344` | `engine-r4-qwen-20261112T143344` | 13/13 规则回落 | 完全一致（54.6269） | 0 |

qwen 运行均 COMPLETED 20/20 checks（较 rule 多 6 项 Qwen 专项 checks：授权守卫、零外发、
预算一致等）。**这是授权缺口的机制性证明，不是 Qwen 决策质量证据。**

### 6.4 Mock（零网络 Qwen 提案替身）改变决策后的实际影响

| 任务 | 决策变化 | 候选/生效变化 | 指标变化 | 成本变化 |
|---|---|---|---:|---|
| 气体 | dev-03：rule KEEP → mock TRAIN（其余为来源/预算回退差异） | mock 把第 3 候选提前到 dev-03（`cand-A-3-3`，325 steps），dev-04 门控 REJECT；dev-04 起预算耗尽无候选；batch8 未能换模型 | E2 均值 **0.688993→0.623673（−0.0653）**；batch8 0.7236→0.3317 | 训练步数 815→725（−90） |
| 轴承 | dev-02/03：rule KEEP → mock TRAIN | 追加候选均 DEFER（单设备支持不足） | 不变（392.131） | 825 steps 不变 |
| 发动机 | dev-02/03：rule KEEP → mock TRAIN；12 事件来源变化 | 追加 2 候选均 REJECT | 不变（54.6269） | 候选 1→3，训练秒 0.49→1.82 |

**关键结论：** 在气体流上，一个“每个可判事件都 TRAIN”的朴素 Qwen 替身会浪费候选预算并
使 batch8 失去晋升机会（−0.0653）；规则触发纪律本身有收益。真实 Qwen 是否能在真实证据上
做出优于规则/朴素 TRAIN 的选择，**需外发授权后**用同配置对照验证。

### 6.5 交付口径

- 本轮可交付的“规则 vs Qwen”证据：① 合成证据上真实 Qwen 决策链（2 调用）与规则等价；
  ② 真实证据上 Qwen fail-closed 等价规则（授权缺口证明）；③ 真实证据上 Mock 替身的
  决策改变→生效时点→指标/成本变化（气体 −0.0653 的负向案例）。
- 不可交付：真实 Qwen 在真实 dev replay 上的决策质量/收益（等待授权）。

## 7. 红线核验与可复现

### 7.1 红线核验（`scripts/round4_verify.py`）

- 14 个交付 run 全部 **PASS**（9 个 d5-final 矩阵 run + syn-qwen-real-r1 +
  syn-rule-control-r1 + 气体/轴承/发动机 r4 正式 run）：
  `outputs/experiments/d5-final/verify/verify.json`。
  检查项：`status_completed`、`run_checks_all_pass`、`evidence_class_matches_source`、
  `locked_units_never_opened`（gas.batch9/10=0、Bearing3_5=0、test/RUL=0）、
  `seal_before_label`、`budget_within_limits`、`promotion_count_matches_budget`、
  `real_evidence_no_qwen_call`、`qwen_calls_within_budget`、`config_sha256_matches`。
- 既有已验收运行未被改写：`outputs/experiments/d0-*/d1-*/d2-*/d3-*/d4-*` 在 21:25
  之后无任何文件修改（d5-* 与本机并行运行的仓库外 SwanLab 汇总脚本目录除外）。
- 同配置独立复跑一致性：三任务正式 run（队友运行）与 Lead 矩阵 rule run 的
  `semantic_digest` 完全相同、`config_sha256` 相同——气体 `8f72bbc9…`、
  轴承 `fe312b1e…`、发动机 `a5911c6c…`，说明同一配置重跑语义可复现。
- 全量单测：`Ran 474 tests, OK (skipped=6)`（101 s；gas/bearing/engine/qwen 全部离线测试）。

> 说明：本机 21:56 起另有一个**仓库外**材料目录脚本
> `配套材料/项目工作资料/SwanLab/backfill_experiment_summaries_20261112.py --publish`
> 并行写入 `outputs/experiments/swanlab-summary-sync/`；该流程不属于本轮四任务产物，
> 四任务所有 d5 运行 `resources.cloud_writes=0`。

### 7.2 复现命令（仓库根，PowerShell）

```powershell
# 0) 环境（PowerShell 若禁止运行 .ps1，可显式设置环境变量）
$q1=[char]0x201C; $q2=[char]0x201D
$root = 'D:\Users\1713810750\北京市' + $q1 + '人工智能+' + $q2 + '创新赛'
$env:ZHIXUN_DATA_ROOT = Join-Path $root '数据集'
$env:BASELINE_ROOT    = Join-Path $root 'baseline'
$env:PYTHONUTF8 = '1'
cd D:\zhixun-engine

# 1) 三任务最终正式运行（rule，单跑；--experiment-id 自定）
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --config configs/drift/gas_stream_r4.json --decision-policy rule `
  --out-root outputs/experiments/d5-final --experiment-id gas-rule-repro
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task B --config configs/drift/bearing_stream_r4.json --decision-policy rule `
  --out-root outputs/experiments/d5-final --experiment-id bearing-rule-repro
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task C --config configs/drift/engine_stream_r4.json --decision-policy rule `
  --out-root outputs/experiments/d5-final --experiment-id engine-rule-repro

# 2) 规则 / Mock / Qwen 同配置矩阵（同一数据流+菜单+预算）
./.venv/Scripts/python.exe -X utf8 scripts/round4_matrix.py --task A `
  --config configs/drift/gas_stream_r4.json --out-root outputs/experiments/d5-final --prefix gas-r4
# 同法 --task B / C（bearing_stream_r4.json / engine_stream_r4.json）

# 3) 红线核验（对任意 run 目录）
./.venv/Scripts/python.exe -X utf8 scripts/round4_verify.py `
  --run outputs/experiments/d5-final/gas-r4-rule-20261112T142942 `
  --out outputs/experiments/d5-final/verify

# 4) 离线复现（气体方案空间 / 轴承 LOO / 发动机候选对照）
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round4_offline.py --tag screen
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round4_trajectory.py --tag traj-full
./.venv/Scripts/python.exe -X utf8 scripts/run_bearing_loo_r4.py --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"
./.venv/Scripts/python.exe -X utf8 scripts/run_bearing_loo_r4b.py --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"
./.venv/Scripts/python.exe -X utf8 scripts/run_engine_round4_comparison.py

# 5) 测试
./.venv/Scripts/python.exe -m unittest discover -s tests/unit -p "test_*.py" -q

# 6) 合成证据真实 Qwen 复现（需授权 + 预算，默认不发网络）
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
$env:ZHIXUN_PYTRIO_PYTHON = '<已登录 pytrio 的解释器>'
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task A `
  --config configs/drift/synthetic_qwen_r1.json --decision-policy qwen `
  --out-root outputs/experiments/d5-qwen --experiment-id syn-qwen-repro
```

## 8. 未达成目标与剩余瓶颈（总表）

| 任务 | 目标 | 本轮结果 | 是否达成 | 剩余瓶颈 / 下一步 |
|---|---|---|---|---|
| 气体 | batch3–8 固定六类 Macro-F1 0.70（冲刺 0.80） | **0.688993**（+0.120193） | 未达（差 0.011007） | batch3/4 结构锁死 E0；batch7 乙醛 recall 0.0013；触发规则耦合（dev-03 不训练）；下周期预注册固定训练时点/预适配或 Qwen 指定时点 |
| 轴承 | 跨设备/跨工况 RMSE 改善 + 高估率 | MAINTAIN（E2=E0 392.131） | 未达收益 | 未见工况（40Hz）覆盖缺失；门控单设备支持不足；全局幅度校正不可跨工况迁移 |
| 发动机 | 同一整机切分下独立工况仍有收益 | MAINTAIN（dev pooled −0.21%，FD002 −1.03%，FD004 +0.19%，FD003 +1.24%） | 部分方向收益但未达整体 −1% | 只训练一次；逐事件重训需改 trigger；残差族跨工况能力有限；平台评分/制品格式待复验 |
| Qwen 决策 | 真实 Qwen 在真实数据流上的规则对照 | 合成证据真实 Qwen 链跑通且与规则等价；真实证据 fail-closed | 部分（授权缺口） | 真实项目诊断摘要外发授权后同配置补跑；预算补充 |

## 9. 证据索引

| 主题 | 证据路径 |
|---|---|
| Qwen 接入实现与单测 | `src/zhixun_engine/adapters/llm/live_decision.py`、`tests/unit/test_qwen_decision_stream.py`（23 项） |
| 真实 Qwen 合成运行 | `outputs/experiments/d5-qwen/syn-qwen-real-r1/`（20/20 checks、2 调用、3135 tokens） |
| 合成 rule 对照 | `outputs/experiments/d5-qwen/syn-rule-control-r1/`、`outputs/experiments/d5-qwen/syn-qwen-vs-rule-comparison.{json,md}` |
| 真实证据 fail-closed | `outputs/experiments/d5-qwen/gas-qwen-failclosed-r1/`、`engine-qwen-failclosed-r1/` |
| 气体正式运行 | `outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z/`；说明 `docs/gas-round4.md`；离线 `d5-gas/gas-r4-offline-*` |
| 轴承 LOO 两周期 | `outputs/experiments/d5-bearing/loo-r4-20261112T2215Z/`、`loo-r4b-20261112T2215Z/`；说明 `docs/bearing-round4.md` |
| 轴承 stream | `outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z/` |
| 发动机候选对照 | `outputs/experiments/d5-engine/engine-r4-compare-20261112T140207Z-300d53f9/`；说明 `docs/engine-round4.md` |
| 发动机 stream | `outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z/` |
| 规则/mock/qwen 矩阵 | `outputs/experiments/d5-final/{gas,bearing,engine}-r4-*/`、`matrix-*.json`、`compare-*/comparison.{json,md}` |
| 红线核验 | `outputs/experiments/d5-final/verify/verify.{json,md}` |
| 对照工具 | `scripts/round4_compare.py`、`scripts/round4_matrix.py`、`scripts/round4_verify.py` |
