# 智训引擎第五轮（r5）性能研究报告

> 日期：2026-11-13（Windows 本地）｜执行：Lead + 4 个任务队友（gas-opt / bearing-opt / engine-opt / qwen-v2）
> 本地路径：`D:\zhixun-engine`｜数据：A_SIMULATED（本地 A 包 DEV_REPLAY）
> 范围：本轮**不做** Docker/Linux/Git 提交/SDK 正式提交/镜像打包；只做算法与 Harness 性能攻关。
> 配套文档：`docs/round5-protocol.md`（协议）、`docs/round5-diagnosis.md`（阶段一诊断）、
> `docs/gas-round5.md`、`docs/bearing-round5.md`、`docs/engine-round5.md`、`docs/qwen-round5.md`、
> `docs/qwen-round5-evidence-v2.md`。

## 0. 结论摘要（先看这张表）| 任务 | r4 冻结基线 | r5 结果 | 变化 | 目标 | 判定 | 证据等级 |
|---|---:|---:|---:|---|---|---|
| 气体 A（六批 E2 Macro-F1 均值） | 0.688993 | **0.754392** | **+0.065399（+9.49%）** | 0.70 | **达标（+0.0544）** | A_SIMULATED / DEV_REPLAY |
| 轴承 B（5 事件 E2 RMSE 均值，分钟） | 392.131 | **339.232** | **−52.90（−13.49%）** | 跨设备/工况改善 + 高估率 | **IMPROVE**（高估 −0.83pp，最差事件 Δ=0） | A_SIMULATED / DEV_REPLAY |
| 发动机 C（12 dev events pooled RMSE / 13 事件均值） | 54.3335 / 54.6269 | 主配置 **50.1235**（−7.945%）/ 50.233；保守 **52.5266**（−3.53%）/ 52.658 | −4.21 / −1.81 pooled points | ≤54.333 pooled、FD003 恶化 ≤+2% | 主配置 **INSUFFICIENT**（仅 dev-07 +3.84% 越最差事件守卫，聚合 mean −8.33%、FD003 −8.17%）；保守 **IMPROVE**（最差事件 0.00%、FD003 0.00%） | A_SIMULATED / DEV_REPLAY |
| Qwen 决策 | 合成证据与规则等价；真实证据 fail-closed | 合成决策时机基准：Qwen 与规则/mock 均未命中期望 KEEP（E2 0.4151=不训练）；证据包 v2 后仍 TRAIN | 决策未改变 | 证明决策增量价值 | **未证明（负结果）**；6 calls/9151 tokens、真实证据零外发 | SYNTHETIC_ONLY（真实证据未授权） |

**一句话结论**：
1. 气体**达到 0.70 目标**（0.7544），靠三件预注册改动：在合法 init_fit 上重训初始模型（G4）、
   机会时点触发（dev-01/dev-04）、class4/6 定向历史回放预设；batch7 乙醛仍是冻结门控下的结构性缺口。
2. 轴承从“MAINTAIN”变为 **IMPROVE −13.5%**：预注册的 in-domain LOO 替代证据通过了冻结门控，
   同时**修复了一个 Harness 调度 bug**（晋升在门控块不生效）——这是本轮唯一"机制性"收益来源。
3. 发动机：`30 周期 HistGB` 离线收益的根因是“在线只训练一次 + 无 HistGB preset + 触发语义”；
   把**工况感知**的 30 周期 HistGB（只用推理时可得 settings 做工况识别/归一化，191 维因果摘要）排为
   `presets[0]` 后，**主配置** dev pooled 54.4495→**50.1235（−7.945%）**、FD002 −7.88%/FD004 −7.98%/
   FD003 门控 −8.17%，但 dev-07 单事件 +3.84% 触发冻结最差事件守卫 → harness verdict **INSUFFICIENT**
   （不宣称 IMPROVE）；**保守配置**（工况感知有界残差校正）dev pooled −3.53%、最差事件 0.00%、
   verdict **IMPROVE**。对照：plain HistGB（无工况感知）是 **+6.24%（负结果）**；13 次重训 oracle 上界
   −10.20% 仅诊断，主策略 2 次训练捕获约 78%。
4. Qwen：真实 Qwen 本机可用，本轮在合成证据上完成 6 次真实调用/9151 tokens（两个证据包版本各 3 次）；
   **未能证明决策增量价值**（见 §6，宁可如实报告负结果，也不把合成结果冒充真实收益）。

**报告结构（与任务书 A–E 对应）**

| 任务书要求 | 本报告位置 |
|---|---|
| A. 瓶颈诊断 | §2（阶段一，含已验证/待检验区分） |
| B. 模型实验结果（候选对照/绝对指标/相对改善/成本/门控） | §3（气体）、§4（轴承）、§5（发动机）、§7（统一对照） |
| C. 可视化分析 | §12（图表索引与图像）+ 各任务 `docs/*-round5.md` 图注 |
| D. Harness 改进建议（四类分层） | §8（已实现有效 / 已验证无效 / 需改 Harness / 需数据授权） |
| E. 下一步研究建议（三个方向） | §9 |

## 1. 执行边界、红线与可复现（全部核验）

| 项 | 结果 |
|---|---|
| 锁定数据 | 气体 batch9/10 打开 **0**；轴承 Bearing3_5 打开 **0**；发动机官方 test/RUL 打开 **0**（各 run `checks`/audit 落证） |
| 先封存后评分 | 所有交付 run `seal_before_feedback` PASS；标签只在封存后释放 |
| 预算 | 三任务候选/晋升/回滚全部在 r4 冻结上限内（气体 3/2/1、轴承 2/1/1、发动机 3/2/1） |
| 评分口径 | 三任务指标与聚合口径与 r4 完全一致（气体固定六类等权 Macro-F1；轴承/发动机 RMSE 分钟/cycles）；未放宽任何门控阈值 |
| 预注册 | 气体 config sha `257ad62c…`、轴承 config sha `ca432eb3…`、发动机主配置 `70fc667e…`/保守 `5b91d3c6…`；run 记录 `config_sha256` 与磁盘文件一致 |
| 独立复跑 | Lead 独立复跑：气体 r5 `semantic_digest=22b03410…`、轴承 r5 `b77892cc…` 与队友 run **逐字节一致**；r4 三任务基线在 Harness 三处修复后重跑 digest 仍为 `8f72bbc9…/fe312b1e…/a5911c6c…`；verifier 独立复跑发动机主/保守：**指标与决策逐位一致**（pooled 差 ≤1e-9），但 `semantic_digest` 不同（主 `aa37b96e…` vs `99294a73…`）——根因是候选 npz 只有 KMeans `cond_centroids` 1.4e-14 浮点抖动 → 制品 sha 变；属“指标可复现、制品字节非严格确定”，已写入 `docs/round5-verification.md` |
| 红线核验 | `scripts/round4_verify.py` 对气体/轴承/发动机主+保守/Qwen 全部交付 run **PASS**（`outputs/experiments/d5r5-lead/verify*/verify.json`） |
| 单测 | Harness 三处修复后全量单测：**Ran 500 tests, OK (skipped=6)**（含队友新增 26 项；delivery-evidence 测试在清理失败 run 残留后恢复 PASS） |
| 成本 | 气体 wall 31.65 s / 训练 2.24 s / 推理 19.69 s / 峰值 201.7 MiB；轴承 21.85 s / 0.66 s / 5.95 s / 54.2 MiB；发动机主 82.13 s / 17.32 s / 32.81 s / 348.4 MiB、保守 79.66 s / 19.84 s / 30.50 s / 397.5 MiB；Qwen 真实调用 6 次/9151 tokens（§6） |
| 未做 | 未写云端、未用 GPU、未 git commit、未做镜像/交付链路；真实 dev 诊断摘要**零外发** |

## 2. 阶段一：审查与瓶颈诊断（详见 `docs/round5-diagnosis.md`）

### 2.1 三任务现状（特征/模型/训练/在线路径）

| 维度 | 气体 | 轴承 | 发动机 |
|---|---|---|---|
| 特征 | 128 维原始传感器阵列 | 官方 34 维（双通道×17 时/频特征，25.6 kHz、32768 点/快照） | 官方 24 维（3 工况 settings + 21 sensors）；在线因果窗口 30 cycle |
| 初始模型 | 官方 CPU-MLP 128→32→6（4326 参数） | 官方 CPU-MLP 34→24→1（865 参数） | 官方 CPU-MLP 24→32→1（833 参数） |
| 初始训练数据（官方包） | **仅 batch1 445 行**（batch2 1244 行在 public/validation） | public/train 7032 行/9 根（含 dev 2_1/2_2/2_3、40Hz 3_*） | public/train 113089 行（含 FD002 1–182、FD004 1–174） |
| 自适应 | 全层续训 + 类权重/平滑 + 先验校准 | 官方输出全局 affine 校正（吸收进 target scale） | 官方输出上的有界残差 Ridge（clip 3/5/10） |
| 多模型融合 | 不支持（本轮验证并淘汰双模型融合，§3.4） | 不支持 | 不支持 |
| 动态特征 | 不支持（逐批 z-score 已在 r4 证伪） | 本轮研究阶次/包络/时序特征（§4） | 本轮研究工况感知/窗口特征（§5） |

### 2.2 误差集中与归因（已验证结论）

- **气体**：batch3/4 的 E2 在 r4 结构上等于 E0（首候选最早 dev-03 生效）；batch7 乙醛 recall≈0；
  batch8 受拟合池只到 batch6 限制。r4 的 0.688993 部分依赖“坏初始模型触发重训”的耦合——
  本轮把初始模型修好后，**r4 冻结触发在 dev-01..04 全部不触发**（§3.3），这是被 r4 掩盖的 Harness 耦合。
- **轴承**：r4 候选在 gate 设备上实际 −19%/−22%，但 substitute LOO 因 40Hz 两根长轨迹灾难退化被拒；
  2_4 支持 42<200 结构性不足。官方 checkpoint 训练集包含 dev 单元（2_1/2_2/2_3），E0 不是干净未见基线。
- **发动机**：r4 trigger 只在 dev-01 后训练一次；30 周期 HistGB 从未注册为在线 preset；
  E0（官方 checkpoint）seen/unseen 差异很小（55.11 vs 55.18），clean-init 从零重学 RMSE 140.85（+158.7%）
  → 官方 checkpoint 的跨工况预训练是真泛化，候选只能做“官方输出上的有界校正/累积数据重训”，不能从零重学。
- **Qwen**：r4 已证真实证据 fail-closed；mock 反例（每事件都训练）使气体 E2 −0.0653。
  本轮核验真实 Qwen/PyTRiO 可用，但**真实 dev 诊断摘要外发仍未授权**。

### 2.3 本轮审查新增的关键发现（影响路线选择）

1. 官方初始 checkpoint 的预训练数据 ≠ 本地初始拟合角色：气体 E0 干净（只 batch1），
   轴承/发动机 E0 在部分 dev 单元上“见过训练标签”。因此本轮把 E0 与 r4 基线分开表述，
   发动机另做 clean-init 对照（结论：不是 E0 记忆，而是官方跨工况预训练真泛化）。
2. 气体初始模型可**合法**重训：init_fit 1349 行全部部署前获准；官方模型只见过 445 行且 class4 预测恒 0。
3. 轴承门控失败原因不是“模型没改善”，而是“证据结构不满足”；且 Harness 存在晋升调度缺口。
4. 发动机 HistGB 的离线收益来自 13 次逐事件重训，而 r4 在线只训练一次；共享 driver 的
   `trigger` 固定取 `presets[0]`，即使加入 HistGB 菜单也不会被规则训练——这是实现层根因。
5. Qwen 决策价值无法在合成夹具中证明“训练时点价值”：合成夹具的候选质量与训练时点无关。
   → 本轮把“决策时机的真实价值”用**规则策略因果回放**（真实 dev 流、合法标签）量化，
   把 Qwen 的合成实验定位为“机制/失败模式”证据（§7）。

## 3. 气体任务：0.688993 → **0.754392（目标 0.70 达成）**

### 3.1 预注册与唯一验收运行

- 预注册：`configs/drift/gas_stream_r5.json`（sha `257ad62c…`）、
  `configs/data_splits/gas_e0e2_mlp_full_r5.json`；清单
  `outputs/experiments/d5r5-gas/preregistration/`。相对 r4 只改三处（预注册、机器核对冻结字段）：
  ① 初始制品换为新 M0（G4）；② `trigger_rule` 增机会时点 `train_on_scored_events=[1,4]`；
  ③ `fit_rule.presets` 新增并置顶 `c46-heavy-replay-calibrated`。
  `gate_rule / monitoring / rollback_rule / budget / baseline_claim / metric_policy` 与 r4 **逐字相同**。
- 正式 run：`outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/`
  （COMPLETED，14/14 checks PASS，verdict IMPROVE，2 晋升/3 候选/0 回滚，batch9/10 打开 0）。
- 对照臂：r4 官方配置同流复跑 `gas-r4-control-20261112T181742Z` = **0.688993**（digest 与 r4 完全相同）。

### 3.2 逐批结果（固定六类等权 Macro-F1，E0/E2 均为同批封存预测）

| 事件 | 批 | n | E0（新 M0） | **E2** | r4 E0 | r4 E2 | Δ vs r4 |
|---|---|---:|---:|---:|---:|---:|---:|
| dev-01 | batch3 | 1586 | 0.690022 | **0.690022** | 0.593897 | 0.593897 | +0.096125 |
| dev-02 | batch4 | 161 | 0.660147 | **0.660147** | 0.489335 | 0.489335 | +0.170813 |
| dev-03 | batch5 | 197 | 0.651294 | **0.800625** | 0.522500 | 0.810532 | −0.009907 |
| dev-04 | batch6 | 2300 | 0.650493 | **0.892822** | 0.322759 | 0.849130 | +0.043692 |
| dev-05 | batch7 | 3613 | 0.482678 | **0.642785** | 0.326685 | 0.667436 | −0.024651 |
| dev-06 | batch8 | 294 | 0.366700 | **0.839953** | 0.266411 | 0.723630 | +0.116323 |
| **均值** | | 8151 | **0.583556** | **0.754392** | 0.420265 | 0.688993 | **+0.065399** |

关键类指标：batch6 乙醛 recall 0.345→（r5 0.724 于 E0；E2 见 docs §7）、batch6 甲苯→乙醛率 ~0；
batch7 乙醛 recall 仍 **0**（冻结门控下的结构性缺口，见 §3.3）；batch8 乙醛 recall **0.4545**（E2，独立核验值）。

### 3.3 G1/G3/G4 结论（详见 `docs/gas-round5.md`）

**G4 初始模型重训（最大静态收益）**：官方 A 包 checkpoint 只见过 batch1 445 行（class4 仅 30 条），
在 batch3–8 上 class4 预测数恒 0；在 init_fit（batch1+2 去 20% 旧域 holdout = 1349 行，部署前获准数据）
上按官方模型语义重训，超参**只用 init_fit 内部 5 折分层 CV ×3 seeds** 选择（选中 official-ce-ep30，
CV macro 0.9760），新 M0 sha `69dbc4ba…`（官方 Model.load 与 .venv-d01 worker 均通过）。
E0 六批均值 0.420265→0.583556；batch3/4 的 E2 起点因此被结构性抬高（+0.096/+0.171）。

**G1 batch7 乙醛崩溃（主因=训练时点/回放不足，不是不可约特征漂移）**：
r4 E2 batch7 中 744 条乙醛 → 丙酮 36.6% / 甲苯 31.3% / 乙醇 20.2% / 乙烯 4.6% / 氨 7.3% / 乙醛 0.13%；
决策边界 margin 均值 −1.515（batch3 为 +3.38）；乙醛↔甲苯类间可分性塌缩到 init_fit 的 0.29 倍。
同一因果合法候选（fit 到 batch6 + c46 回放）在 batch7 门控批上 macro 0.8507、乙醛 recall 0.335
（r4 同位置 0.7995/0.1935）；说明“让模型在合法时点见过近批乙醛标签”就能大幅修复。
**冻结门控下 batch7 仍不可修**：唯一路径 dev-03 强制训练→dev-04 门控→dev-05 生效，但 dev-03 候选在
batch6 门控被冻结阈值 REJECT；已作为下一周期预注册建议（门控证据语义调整/同条件替代证据）。

**G3 回放 vs 近期 vs 均衡**（P4 时点固定）：
c4/6 定向重回放 **0.7637**（最优）；仅近期 0.7569（batch7 最高 0.7422，但 b6/b8 略降）；
均衡回放 0.7222；class6 重回放 0.7294；无回放 0.7354。→ 回放强度要按“新类/关键类”定向，
“旧域锚定”对 b8 有正向作用；未观察到灾难性遗忘。

**决策时点（规则策略因果回放，非 Qwen）**：同一新 M0、同一 c46 预设、同一冻结门控/预算下：

| 策略 | 均值 | 候选 | 晋升 | 步数 | 说明 |
|---|---:|---:|---:|---:|---|
| P0 r4 冻结触发 | 0.5836 | 1 | 0 | 690 | 新 M0 使 r4 触发关闭（关键耦合） |
| P1 每事件都训（朴素） | 0.6988 | 3 | 1 | 1475 | 预算被低价值候选耗尽，b8 0.4952 |
| P2 延迟/证据门控 | 0.6301 | 2 | 1 | 1240 | 错过 dev-01 窗口 |
| **P4 机会时点 [1,4]** | **0.7637** | 2 | 2 | 1110 | dev-04 补训把 b8 0.4952→0.8844 |
| P5=在线 r5 语义 | 0.7637 | 3 | 2 | 1915 | 在线实测 0.7544（见 §3.2） |

**G2 双模型融合（Model A 历史稳定 + Model B 近期自适应）——如实淘汰**：
b7/b8 上 A/B 错误 φ=0.737/0.847，A 几乎只贡献错误（only_a_wrong 远多于 only_b_wrong）；
α∈{0.25,0.5,0.75} 的因果轨迹均劣于无融合（0.5836–0.6429 vs 0.7637），且推理 2×、制品/封存语义复杂。
保留负结果，下一周期可试“仅 class4/5/6 概率门控条件化融合”，本轮不进在线配置。

### 3.4 成本与复现

wall 31.65 s / 训练 2.24 s / 推理 19.69 s / 峰值 RSS 201.7 MiB / 1835 训练步；Qwen/云/GPU=0。
复现：`./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task A --config configs/drift/gas_stream_r5.json --decision-policy rule`。
Lead 独立复跑 digest `22b03410…` 与队友 run 完全一致。

## 4. 轴承任务：392.131 → **339.232（−13.49%），MAINTAIN → IMPROVE**

### 4.1 预注册与证据设计（B1 的结论）

- 诊断（B1）：r4 候选在门控设备 2_4/2_5 上实际 −18.98%/−21.98%，门控失败的唯一实质原因是
  替代 LOO 证据里 40Hz 两根长轨迹的灾难退化（3_1 +61.3%、3_2 +50.7%）；不是支持数问题
  （2_5 339≥200 也因同一原因 DEFER），也不是校正公式问题。34 维特征上“工况”不可分
  （留一设备条件质心距离显示 1_4(35Hz) 最近 40Hz、2_1(37.5Hz) 最近 40Hz），无法用特征做可靠工况守卫。
- r5 证据设计：候选沿用 r4 已注册 preset `affine-scale-calib-v1`（算法零改动），唯一改动=**重新预注册 r5
  LOO 报告**，适用域规则写成通用函数：折集 = 拟合池未包含且工况属于拟合池已覆盖工况集的整根轴承；
  40Hz 3 根作为 out_of_domain 诊断单独落盘（不宣称、不隐藏）。门控阈值/budget/监测逐字沿用 r4。
  报告 sha `e67d4427…`，10/10 证据检查 true。

### 4.2 Harness 调度 bug 修复（本轮唯一机制性收益来源）

- 现象：dev-03 门控 `PASS_SUBSTITUTE_LOO`，但晋升未生效（`n_promotions=0`，五事件 E2=E0，verdict MAINTAIN）。
- 根因（`live_runner._process_gate_events`）：晋升 pending effect 只在 `_process_dev_event` 入口应用；
  dev-03 是最后一个 dev 事件，`effective_from_index=3` 已无 dev 事件可应用，门控块事件继续用旧冠军。
- 修复（Lead 实现，最小改动+回归）：
  ① `_process_gate_events` 在门控块事件进入前调用 `self._apply_pending_effects(len(self._events)+gate_index, event)`；
  ② `_gate_candidate` 的 `effective_from_event_id` 在 PASS 落在最后 dev 事件时回退为门控块首事件（此前记 None）。
- 回归证明：全量单测 **Ran 500 tests, OK (skipped=6)**（修复当时为 474 项，随后队友新增 26 项）；r4 三任务基线重跑 semantic_digest 与 r4 完全一致
  （`8f72bbc9…` / `fe312b1e…` / `a5911c6c…`），证明该修复只影响“PASS 落在最后 dev 事件”这一此前从未覆盖的路径。

### 4.3 正式运行与逐设备结果

- run：`outputs/experiments/d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z/`
  （COMPLETED，14/14 checks PASS，config sha `ca432eb3…`，semantic_digest `b77892cc…`）。
- 晋升：`cand-B-1-1`，decided `bearing-dev-03` → **effective `bearing-gate-01`**（from 官方 sha → to 候选 sha）。

| 事件 | 设备 | n | E0 RMSE | **E2 RMSE** | Δ | E2 臂 sha |
|---|---|---:|---:|---:|---:|---|
| dev-01 | Bearing2_1 | 491 | 171.815 | 171.815 | 0 | 官方 c7d819fc… |
| dev-02 | Bearing2_2 | 161 | 404.128 | 404.128 | 0 | 官方（候选 shadow DEFER：161<200） |
| dev-03 | Bearing2_3 | 533 | 127.827 | 127.827 | 0 | 官方（门控 **PASS_SUBSTITUTE_LOO**） |
| gate-01 | Bearing2_4 | 42 | 390.815 | **316.654** | **−18.98%** | 候选 ea3e9928… |
| gate-02 | Bearing2_5 | 339 | 866.072 | **675.735** | **−21.98%** | 候选 ea3e9928… |
| **均值（设备等权）** | | | **392.131** | **339.232** | **mean Δ −8.19%；聚合均值 −13.49%** | |

- 晋升 1/1、候选 1/2、回滚 0；`monitoring.records` 2 条、`alerts=[]`；gate-01 DEFER（42<200 支持不足，
  非告警）、gate-02 OK；Bearing3_5 打开 0。
- 替代证据（r5 预注册 LOO，报告 sha `e67d4427…`）：与 stream 拟合集同构的 S1 时点；适用域内 3 折/2 工况
  mean ΔRMSE −14.17%、最差折 −0.31%、mean Δ高估 −5.86pp、max ΔP95 −21.00%、方向一致 3/3、
  `condition_consistent_all=true`。
- 成本：wall 21.85 s / 训练 0.66 s / 推理 5.95 s / 峰值 RSS 54.2 MiB / 825 步。
- **诚实边界**：①这是“适用域内（35/37.5Hz）证据晋升”，**不构成跨工况泛化突破**——40Hz 越域仍退化
  （3_1 +61.3%、3_2 +50.8%，作为 out_of_domain 诊断保留），且 34 维特征无可靠 OOD 守卫；
  ②E0 训练集包含 dev 2_1/2_2/2_3（官方 checkpoint 预训练数据），候选训练池只含 1_1/1_2，
  报告单列 clean-init 对照；③2_4 是官方 validation 公开行（42<200），不是隐藏证据。

### 4.4 B2/B3/B4 研究结论（物理特征 / OOD / 时序）——全部如实淘汰，保留负结果

- **B2 物理特征可行性**：原始 CSV（32768 点×2 通道、fs=25.6 kHz）、工况转速（35/37.5/40Hz）、
  轴承几何（官方 PDF Table 1 LDK UER204：外圈 39.80、内圈 29.30、平均直径 34.55、球径 7.92 mm、8 球、
  接触角 0°）全部真实可用；推导故障阶次 BPFO=3.0831/BPFI=4.9169/BSF=2.0666/FTF=0.3854；
  34 维重建与官方特征等价（max\|Δ\|=1.8e-11）。阶次/包络特征消融（S1 拟合、留出整根）：
  F34_order 折均 +0.02%/最差 +6.53%；F34_envelope −0.50%/+3.65%；F34_order_envelope −0.20%/+4.58%；
  **全部 FAIL 冻结证据门槛**（最差折 +3.4%~+5.5%）。
- **B3 OOD**：原始信号转速规则工况判别 100% 可分，但**当前 runtime 只暴露 34 维官方特征**；
  34 维空间的欧氏/马氏/IsolationForest 无法区分“工况变化”与“健康退化”（40Hz 的 p95 越界率反而更低，
  OOD 分数主要跟随健康退化）。受控校正的 OOD-回退变体只有
  `mahalanobis_full_p95_fallback_unit` 达到 gate 式门槛（最差折 0.00%），但它依赖 40Hz 样本暴露且
  属诊断口径，**不作为在线候选**。
- **B4 退化时序特征**：严格因果滚动 5/10/20 中，短窗灾难（roll5 +76.3%、roll10 +37.7% 最差折 +326%/+166%）；
  最佳组合 F34_order_envelope_roll20 mean −1.10%，但最差折 +2.78% > +2% 门槛 → FAIL。
- **Arm-B（init_fit 扩到 6 根含 40Hz，仅离线对照，未作在线候选）**：a→1.012949，40Hz 越域退化消失
  （安全），但 gate-01/02 收益归零（+1.35%/+1.57%）、五事件均值 395.902（+0.96%）：
  **扩角色解决“安全”，不解决“收益”**。

## 5. 发动机任务：HistGB 30 周期在线化 + 工况感知，两个预注册 run 的诚实结论

### 5.1 根因定位（E2 问题：为什么离线 −2.99% 进不了在线）

- 离线 `ONLINE −2.99%` 的 30 周期 HistGB 是 **13 次逐事件重训**（12 dev + 1 gate）构造的；r4 规则 trigger
  只在 dev-01 后训练一次（budget 3 但无再触发）。用“dev-01 后冻结单候选、不再重训”复现规则流实际可达形态：
  dev-02 −8.0%，但 dev-07 **+8.8%**、dev-11 **+11.8%**（触发监测/回滚），不能长期持有。
- r4 `fit_rule.presets` 无 HistGB 在线 preset；且共享 driver 的 rule trigger 固定取 `presets[0]`——
  即使把 HistGB 加进菜单也不会被规则训练。r5 用 config-only 修复：把新 preset 排到 `presets[0]`。
- seen/unseen 分解：ONLINE 相对改善 official_seen −0.95% vs clean_holdout −7.59%；但 E0 自身在 seen
  RMSE 55.11 vs unseen 55.18（几乎无差异）→ 改善集中在 unseen 不能只归因“E0 记忆”。
  clean-init E0'（仅 FD001 1–60 重训官方 MLP）dev pooled **140.85（+158.7%）**、FD003 79.06：
  **官方 checkpoint 的跨工况预训练是真泛化，候选只能做“官方输出上的有界校正/累积数据重训”，不能从零重学。**
- 共享 Harness 又暴露一个**回滚路径 bug**（本轮修复，详见 §5.4）：回滚恢复记录丢失 meta（steps/epochs），
  导致回滚后第一个事件的官方 worker 预测因 `checkpoint steps mismatch: actual=6630 expected=0` 崩溃。
  r1/r4 恰好 0 回滚，从未覆盖该路径；本轮 S2 是首个触发 engine 回滚的 run。

### 5.2 预注册与两个正式 run（同数据角色/同冻结语义，均先预注册后运行）

预注册 `outputs/experiments/d5r5-engine/engine-r5-prereg-20261112T182747Z/preregistration.json`
（02:27:47 落盘，早于所有正式 run）：主配置 `engine_stream_r5.json`（sha `70fc667e…`，presets[0]=
`engine-temporal-histgb-cond-r5`，工况感知 30 周期 HistGB）与保守配置 `engine_stream_r5_conservative.json`
（sha `5b91d3c6…`，presets[0]=`engine-temporal-histgb-cond-residual-r5`，官方 MLP 输出 + 工况感知
HistGB 残差，单样本校正上限 ±25 cycles）。二者 `source/baseline_claim/budget/trigger_rule/gate_rule/
monitoring/rollback_rule` 与 r4 **逐字段相同**（脚本断言 `frozen_fields_identical=true`）。

| run | 配置 | dev pooled（任务口径，与 r4 报告对齐） | 13 事件逐事件均值（对照脚本口径） | FD002 | FD004 | FD003 门控 | 最差事件 | 候选/晋升/回滚 | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **主配置 S2**（工况感知 HistGB） | `engine_stream_r5.json` | **50.1235（54.4495→，−7.945%）** | 50.233（E0 54.749，−8.33%） | −7.88% | −7.98% | **−8.17%** | **+3.84%（dev-07）** | 2/2/1 | **INSUFFICIENT** |
| **保守配置**（工况感知有界残差） | `engine_stream_r5_conservative.json` | **52.5266（−3.53%）** | 52.658（−3.83%） | −7.03% | −1.85% | 0.00% | **0.00%** | 2/1/1 | **IMPROVE** |
| r4 冻结基线（对照） | `engine_stream_r4.json` | 54.3335（54.4495→，−0.21%） | 54.627 | −1.03%* | +0.19%* | +1.24%* | +1.24% | 1/1/0 | MAINTAIN |

> 口径说明：“dev pooled”为任务/预注册口径（与 `docs/engine-round4.md` 的 54.449→54.333 对齐；
> 由 replay 评估的因果窗口池化计算，主 run 与离线因果回放**逐位一致**（差 ≤1e-9，见 engine-opt 结论）；
> “13 事件逐事件均值”= 12 dev + FD003 门控的 RMSE 算术平均，供本报告 §7 跨任务对照统一使用。
> `*` 为 r4 报告值。**没有放宽任何门控/预算/评分口径**：主配置 S2 的 INSUFFICIENT 正是冻结
> “最差事件 ≤+2%”守卫对 dev-07 +3.84% 的拒绝——本轮如实报告，不改守卫。

### 5.3 逐事件（主配置 S2）与结论

| 事件 | E0 | E2 | 相对 | 备注 |
|---|---:|---:|---:|---|
| dev-01 | 44.775 | 44.775 | 0 | TRAIN（探索预算） |
| dev-02 | 46.577 | 46.577 | 0 | KEEP；候选门控 PASS（−17.84%）→ 晋升 dev-03 |
| dev-03 | 50.424 | 48.816 | −3.19% | HistGB 生效 |
| dev-04 | 44.088 | 37.445 | −15.07% | |
| dev-05 | 41.227 | 32.457 | −21.27% | |
| dev-06 | 46.555 | 40.322 | −13.39% | |
| dev-07 | 53.594 | **55.653** | **+3.84%** | 监测 ALERT → 回滚（生效 dev-08） |
| dev-08 | 62.404 | 62.404 | 0 | 回滚恢复官方（**修复后预测成功**） |
| dev-09 | 63.617 | 54.739 | −13.96% | 第二次晋升生效 |
| dev-10 | 61.894 | 54.946 | −11.23% | |
| dev-11 | 69.023 | 61.261 | −11.25% | |
| dev-12 | 53.974 | 46.061 | −14.66% | |
| gate-01（FD003） | 73.581 | **67.572** | **−8.17%** | 独立门控改善 |

判定：**主配置 S2 的聚合收益很大（−8.2% pooled、FD003 −8.17%），但 dev-07 单事件 +3.84% 触发
冻结“最差事件 ≤+2%”守卫，verdict 判 INSUFFICIENT**——不宣称 IMPROVE。收益来源是
“官方 MLP 输出 + 工况感知 30 周期 HistGB 校正”的推理侧校正，其中工况（settings[0..2]）在推理时可用，
未使用 FD002/FD004 标签预训练；监测+回滚机制在 dev-07 正确保护了系统（dev-08 恢复官方预测成功）。

**保守配置（集成候选）**：逐事件最大恶化 0.00%、7 改进/0 退化、verdict **IMPROVE**；
代价是 FD004 仅 −1.91%、FD003 门控 0.00%。若以“必须过冻结 verdict 且稳健”为交付标准，保守配置是
本轮可集成的发动机结果；S2 作为“下一周期需预注册最差事件约束/事件级监控门限”的高收益候选保留。

### 5.4 Harness 回滚恢复 bug（本轮第 3 处共享修复）

- 现象：S2 主配置在 dev-07 触发 ALERT→回滚（`from_sha` 候选 → 恢复官方 checkpoint，effective dev-08），
  dev-08 E2 臂预测崩溃：`checkpoint steps mismatch: actual=6630 expected=0`。
- 根因（`live_stages._monitor_event` 构造 restore_record）：`meta` 被覆盖为 `{"rollback": True}`，丢失
  `steps/epochs` 等身份字段；driver `_official_predict` 用 `meta.steps` 构造官方 worker job → expected 0。
  r1/r4 恰好 0 回滚，从未覆盖该路径。
- 修复（Lead）：`"meta": {**dict(previous.get("meta") or {}), "rollback": True}`，仅保留原臂身份字段 + 回滚标记，
  不改门控/监测/预算/评分语义。
- 回归：r4 engine stream 重跑 `semantic_digest=a5911c6c…` 与 r4 完全一致、14/14 PASS
  （`outputs/experiments/d5r5-lead/r4-engine-rollbackfix`）；全量单测（500 项）见 §1/§11。
  修复后两个 r5 正式 run 的回滚恢复路径均正常（S2 dev-08、保守 dev-12 都恢复官方预测成功）。

### 5.5 成本

S2：wall 82.13 s / 训练 17.32 s / 推理 32.81 s / 峰值 RSS 348.4 MiB / 2 候选 2 晋升 1 回滚；
保守：wall 79.66 s / 训练 19.84 s / 推理 30.50 s / 峰值 RSS 397.5 MiB / 2 候选 1 晋升 1 回滚。
两 run 均 qwen/cloud/gpu=0，官方 test/RUL 打开 0，14/14 checks PASS。
S2 的 seen/unseen 分解：official_seen −5.47% / clean_holdout（unseen）−14.84%（改善集中在 unseen，
但 E0 自身 seen/unseen 仅 55.11/55.18 → 不能把改善只归因于“E0 记忆”，主因是累积数据 + 工况切换后的重训）。

## 6. Qwen / Harness 决策：从“能调用”到“能否改善决策”

> 详细：`docs/qwen-round5.md`（合成决策基准 + 决策时机真实价值 + 授权协议）、
> `docs/qwen-round5-evidence-v2.md`（证据包 v2 与第二次真实 Qwen 重测，qwen-v2 队友）。

### 6.1 本轮已完成的真实 Qwen 证据（SYNTHETIC_ONLY）

1. **可用性核验**：PyTRiO 控制面查询成功，`Qwen/Qwen3.8-27B` 可采样；凭据由 SDK 全局登录加载。
2. **合成决策时机基准**（预注册 `configs/drift/synthetic_qwen_r5_budget.json`，sha `7fb3fe60…`）：
   预算=1 候选的 5 事件合成流，期望动作=dev-01 KEEP（保留预算）、dev-03 TRAIN。
   三臂同配置对照：rule / mock / 真实 Qwen 均在 dev-01 选择 TRAIN，合成 E2 均值均为 0.4151；
   Qwen 3 次真实调用/4459 tokens，理由只引用“macro-F1 低”，未使用证据包中可见的
   `budget_remaining={"candidates_used":0,"candidates_limit":1}` 做机会成本权衡。
   **判定：本轮未能证明 Qwen 决策增量价值**（负结果，如实登记）。
3. **证据包 v2 + 第二次真实 Qwen 重测（qwen-v2）**：在 `live_decision.py` 证据包中 additive 新增
   `opportunity_cost`（schema 2.0）：events_total/scored/remaining、remaining_candidates/promotions、
   train_now 与 wait_one_event 的 gate/effective/future（可被新冠军影响的未来已评分批数）/cand_left；
   只用决策时点已知的协议结构与计数器，不读未来；授权守卫/fail-closed/预算/_fit_pack 未改；
   pack_token_estimate 832/898/888 ≤900；新增 10 项单测全过、既有 qwen/live_stream 测试全过。
   同一预注册配置重测（唯一一次真实调用，3 calls/4692 tokens）：**决策与旧 run 完全相同**
  （e1 仍 TRAIN，理由几乎逐字相同），合成 E2 仍 0.4151 → **证据 v2 未改变决策，不宣称增量**；
   但 e2/e3 理由首次显式引用新字段 `remaining_candidates: 0`（说明字段被读取，只是此时预算已耗尽、动作被锁死）。
   归因边界：本合成场景的“期望 KEEP”依赖决策时点不可知的未来候选质量，且 v2 的结构视野
   （train_now.future=3 > wait.future=2）本身并不支持 KEEP —— 该负结果**不能一般化否定 Qwen 的机会成本推理能力**，
   只说明“在当前合成夹具与证据下，Qwen 没有表现出增量”。全轮真实 Qwen 调用 6 次/9151 tokens ≤ 6/12000，
   全部 SYNTHETIC_ONLY、真实 dev 证据零外发。

### 6.2 决策时机的真实价值（规则策略因果回放，非 Qwen）

气体同一新 M0/同一预设/同一冻结预算下，仅改训练时点：E2 0.5836（r4 触发）→ 0.7637（机会时点 [1,4]，
离线因果回放）；在线 r5 实测 0.7544。r4 mock 反例（每事件都训练）使 batch8 失去晋升、E2 −0.0653。
**结论：训练时机/预算配置本身有 +0.17 量级的真实价值；Qwen 的决策价值实验应针对这一空间设计，
而不是增加调用次数。**

### 6.3 授权缺口（必须如实报告）

真实 dev 诊断摘要外发**仍未授权**：本轮未发送任何真实数据/真实诊断摘要到外部接口，
未设置 `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED`。因此“真实 Qwen 在真实数据流上的决策质量/收益”
仍无证据。授权后可直接执行 `docs/qwen-round5.md §6` 的预注册配对协议（同配置/同预算 rule vs qwen）。

## 7. 统一对照（r5 vs r4 冻结基线）

> 生成器：`scripts/round5_compare.py`；原始产物：`outputs/experiments/d5r5-lead/compare/compare.{json,md}`。

| 任务 | 指标 | r4 E2 | r5 E2 | Δ | 相对 Δ | 门控/晋升 | 判定 |
|---|---|---:|---:|---:|---:|---|---|
| 气体 | 六批 Macro-F1 均值 | 0.688993 | **0.754392** | +0.065399 | +9.49% | 2 晋升/3 候选/0 回滚 | 目标 0.70 达标 |
| 轴承 | 5 事件 RMSE 均值（分钟） | 392.131 | **339.232** | −52.899 | −13.49% | 1 晋升（gate 块生效）/2 候选 | IMPROVE |
| 发动机 | 13 事件 RMSE 均值（compare 口径）/ dev pooled | 54.6269 / 54.3335 | **50.233 / 50.1235**（主配置）；52.658 / 52.5266（保守） | −4.394 / −4.210（主配置）；−1.969 / −1.807（保守） | **−8.04% / −7.95%**（主配置）；−3.61% / −3.53%（保守） | 2 晋升/2 候选/1 回滚（主配置）；FD003 −8.17% | 主配置 INSUFFICIENT（最差事件 +3.84%）；保守 IMPROVE |

复现一致性与红线：见 §1。气体/轴承的 Lead 独立复跑 semantic_digest 与原 run 完全一致。

## 8. Harness 改进建议（按状态分层）

### 8.1 已实现且验证有效

| 改进 | 验证 | 影响 |
|---|---|---|
| 晋升“自下一事件生效”在门控块生效（调度修复） | r4 三任务 digest 不变；全量 500 单测 OK；轴承 E2 392.13→339.23 | 使“PASS 落在最后 dev 事件”的场景不再丢失晋升；轴承 IMPROVE 的直接原因 |
| 机会时点触发（预注册 `train_on_scored_events`） | 气体 r5 E2 0.7544、14/14 checks；P0/P4 配对 +0.18（离线） | 解决“好模型关掉旧触发”的耦合；把有限候选预算放到可影响已评分批的时点 |
| 预注册 in-domain 替代证据（轴承） | 门控 `PASS_SUBSTITUTE_LOO`、10/10 证据检查 | 在不放宽阈值/支持数要求的前提下，让流内单设备证据结构可行 |
| 定向历史回放预设（c46-heavy） | 气体 b8 0.4952→0.8844（同预算/同步数） | 新类/关键类定向回放优于无差别均衡 |
| 初始模型在合法 init_fit 上重训（新 M0 臂） | 气体 E0 0.4203→0.5836；E0/E2 同起点 checks 保持 | 修复“官方初始模型 class4 预测恒 0”的结构性缺陷 |
| 发动机 HistGB 在线 preset（config-only 排 `presets[0]`） | 主配置 dev pooled 54.4495→50.1235（−7.945%）、FD003 −8.17%、14/14 PASS | 让“离线有收益但不在线”的 HistGB 真正进入规则流；与离线回放逐位一致（≤1e-9） |
| 发动机工况感知特征（settings[0..2] 工况识别 + 工况内归一化 + 30 周期因果摘要 191 维） | 同触发下 plain HistGB **+6.24%**（负结果）→ 工况感知后 **−7.95%** | E1 是发动机最大单一杠杆；无标签泄漏（推理时可得） |
| 回滚恢复记录保留 meta（Harness 第 3 处修复） | 修复后两个带回滚 run 的恢复预测均成功；r4 digest 不变 | 修复潜伏 bug：“回滚后第一个事件官方 worker 预测崩溃”（r1/r4 0 回滚从未覆盖） |

### 8.2 已验证无效 / 应淘汰

| 方案 | 结果 |
|---|---|
| 气体双模型固定加权融合 α∈{0.25,0.5,0.75} | A/B 在 b7/b8 错误高度相关（φ=0.74/0.85），融合轨迹 0.58–0.64 < 无融合 0.76；淘汰 |
| 气体“dev-03 强制训练→dev-05 生效”修 batch7 | 候选在 batch6 冻结门控 REJECT；不可行 |
| 气体逐批特征 z-score（r4 已证伪） | 破坏类间判别，首候选门控失败；维持证伪 |
| 轴承全局 affine 跨工况（r4） | 40Hz 长轨迹 +50%~+265%；不跨工况 |
| 发动机从零重学（clean-init E0'） | RMSE 140.85（+158.7%）；官方 checkpoint 的跨工况预训练不可替代 |
| 发动机 plain HistGB（无工况感知） | 同触发语义 dev pooled **+6.24%**；工况感知后才 −7.95% |
| 发动机“固定周期/支持数触发”（离线） | 离线 −5.0% 但 3 次晋升越界，且规则流不可实现（共享 driver 无 trigger 钩子，本轮未改）；列为下一周期钩子 |
| Qwen 在现有证据包下承担“预算机会成本”决策 | 合成场景中与规则/mock 等价，未命中期望动作；需证据包 v2/菜单 v2 |
| Mock/Qwen 朴素“每个可判事件都训练” | 气体 r4 −0.0653；合成流预算耗尽、b8 无法换模型 |

### 8.3 需要改 Harness 才能实现（下一周期候选）

1. **证据包 v2**（本次已由 qwen-v2 实现 additive 版本并重测；后续需在真实证据授权后验证）：
   预算机会成本、决策视野、候选历史收益、支持数 vs 门控对照、动作菜单与预算影响。
2. **菜单 v2**：KEEP / 当前最佳预设 / 近期样本预设 / 历史回放预设 / 其他已验证预设；
   预设必须先由任务预注册配置注册，再由菜单白名单引用（现有 preset_id 机制可承载）。
3. **发动机 trigger 可选钩子（`trigger_rule.custom_trigger_module`，默认行为不变）**：本轮把
   HistGB 排到 `presets[0]` 已实现“规则流训练 HistGB”；但“固定周期/支持数触发”离线 −5.0% 且 3 晋升
   越界，规则流不可实现。下一周期需在**不放宽预算**的前提下提供可选 trigger 钩子，并处理 FD 子任务不一致。**主配置 dev pooled −7.9450%、FD002/FD004 −7.88%/−7.98%、FD003 门控 −8.17%**（verdict INSUFFICIENT 仅因 dev-07 +3.84% 越最差事件守卫）；保守配置 verdict IMPROVE（dev pooled −3.53%，FD003 0.00%）。
4. **轴承工况感知守卫**：34 维官方特征上工况不可分；若平台侧可提供转速/载荷，或允许原始振动特征，
   可做工况内归一化 + OOD 回退（本轮 B2/B3 结论见 §4.4）。
5. **门控证据语义（气体 batch7）**：冻结门控下 batch7 不可修；下一周期需预注册“同条件替代证据/
   绝对 precision 下限降级为监测告警”等证据语义，而不是在本周期偷改。
6. **制品字节级可复现性（发动机）**：独立验证发现发动机候选 npz 的 KMeans `cond_centroids` 有
   1.4e-14 浮点抖动 → 制品 sha / semantic_digest 跨次运行不同（指标与决策逐位一致）。建议对质心做
   定点舍入后再序列化，或把“metric/decision 可复现”与“制品字节可复现”在契约中分开声明。

### 8.4 需要额外数据或授权

- 真实 dev 诊断摘要外发 → 真实 Qwen 决策质量对照（§6.3）。
- 平台评分/制品格式复验（official contest 格式、SDK 映射）：本轮不做。
- 轴承 40Hz 工况守卫需要工况元数据/原始振动特征契约；发动机官方 test/RUL 终测需平台授权后执行。

## 9. 下一步最值得推进的三个方向（按证据强度排序）

1. **把“决策时机/预算配置”做成一等系统能力（最高优先）**：本轮已证明同一模型/同一预设下决策时点可差
   +0.18（气体）；建议把“机会时点调度 + 预算机会成本证据”产品化：由规则保障安全边界，Qwen 在
   预注册菜单内选择时点/预设，用真实证据授权后的配对实验验证增量（§6.3 协议）。
2. **修复 batch7 类“训练时点被冻结门控锁死”的结构性缺口**：预注册“同条件/同支持度替代证据 +
   关键类 precision 下限转为监测告警”的门控证据语义，使“dev-03 训练→dev-04 门控→dev-05 生效”
   合法可达；离线已给出 0.8507/recall 0.335 的因果合法候选证据，预计可把 batch7 从 0.64 抬到 0.8+。
3. **发动机：构建“逐事件受控重训 + 工况感知中控”的在线路径**：主配置已把 dev pooled 从 54.4495 压到
   50.1235（−7.95%）、FD003 −8.17%，但 13 次重训 oracle 上界是 −10.20%（本轮 2 fits 捕获约 78%）；
   下一步需要 Lead 批准的 `trigger_rule.custom_trigger_module` 可选钩子（默认行为不变）以实现固定周期/
   支持数触发（离线 −5.0% 且 3 晋升越界 → 需在预算语义内重定义），并做候选 HistGB 制品平台化与
   官方评分 Q07 复验。

## 10. 局限与未达成

- 三任务主指标均为 **DEV_REPLAY 开发回放**（A_SIMULATED）：batch3–8 / 轴承 2_1–2_5 / 发动机 dev 事件
  在 r1/r2/r4 已被观察，不是独立泛化证据；独立评价只能来自锁定终测或官方 B 流（本轮未打开）。
- 气体 batch7 乙醛 recall 仍 0：冻结门控下不可修，已作为下一周期主攻方向。
- 气体 r5 的增益包含“新 M0 抬高 E0”的成分：与 r4 对比时同时报告 E0 变化与 E2−E0 分解，不把 E0 增益
  冒充为自适应收益（新 M0 使 r4 冻结触发失效，见 §3.3）。
- 轴承收益是“适用域内（35/37.5Hz）证据晋升”，**不构成跨工况泛化突破**；40Hz 越域仍退化。
- 发动机：主配置 dev pooled/FD 分组/FD003 门控三项任务目标均达成（−7.95%/−7.88%/−7.98%/−8.17%），
  但冻结 harness 的 `verdict=INSUFFICIENT`（dev-07 单事件 +3.84% 越最差事件守卫，且该事件已由监测回滚）；
  保守配置 verdict=IMPROVE 但 FD003 收益为 0。**不把“任务目标达成”写成“harness IMPROVE”**。
  另外：官方 checkpoint 的跨工况预训练是真泛化（clean-init E0'=140.85，+158.7%），发动机候选只能走
  官方输出有界校正/累积数据重训；候选 HistGB 制品不是官方 contest.cpu-mlp.v1 格式，平台侧评分待复验。
- Qwen：真实 dev 证据外发未授权，决策增量价值无真实证据；合成实验为负结果（§6）。
- 未做：Docker/Linux/Git/SDK 提交/镜像打包（按任务要求本轮不做）。

## 11. 证据索引（关键路径）

| 主题 | 路径 |
|---|---|
| 本轮协议/诊断 | `docs/round5-protocol.md`、`docs/round5-diagnosis.md` |
| 独立验证报告（verifier） | `docs/round5-verification.md`（总体 PASS；10 个交付 run 红线全 PASS、主指标复算一致、泄漏审计 PASS；唯一实质差异=发动机制品 KMeans 质心浮点抖动导致制品字节/digest 不可复现，指标零差异） |
| 气体 r5 正式 run | `outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/` |
| 气体 r4 同流对照 | `outputs/experiments/d5r5-gas/gas-r4-control-20261112T181742Z/` |
| 气体新 M0 | `outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/`（sha `69dbc4ba…`） |
| 气体 batch7 诊断 | `outputs/experiments/d5r5-gas/gas-r5-g1-diagnosis-20261112T181956Z/` |
| 气体双模型融合（淘汰） | `outputs/experiments/d5r5-gas/gas-r5-fusion-r5m0-20261112T182316Z/` |
| 气体策略回放 P0–P5/G3 | `outputs/experiments/d5r5-gas/gas-r5-policy-table-20261112T182234Z/` |
| 气体预注册 | `outputs/experiments/d5r5-gas/preregistration/`、`configs/drift/gas_stream_r5.json` |
| 轴承 r5 正式 run | `outputs/experiments/d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z/` |
| 轴承 r5 预注册 LOO | `outputs/experiments/d5r5-bearing/`（见 `docs/bearing-round5.md`） |
| 轴承 r4 基线对照 | `outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z/` |
| 发动机主配置 run | `outputs/experiments/d5r5-engine/engine-r5-main-20261113T023345/`（E2 mean 50.233 / dev pooled 50.1235） |
| 发动机保守 run | `outputs/experiments/d5r5-engine/engine-r5-conservative-20261113T023525/`（verdict IMPROVE） |
| 发动机预注册/回放/失败证据 | `outputs/experiments/d5r5-engine/engine-r5-prereg-20261112T182747Z/`、`engine-r5-replay-02/`、`engine-r5-oracle-01/`、`outputs/diagnostics/d5r5-engine-failed-runs/`（两次回滚 meta bug 崩溃 run，保留作证据） |
| 发动机 r4 基线对照 | `outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z/` |
| Qwen 合成决策实验 | `outputs/experiments/d5r5-qwen/syn5-{rule,mock,qwen}-r5/`、`docs/qwen-round5.md` |
| Qwen 证据 v2 | `docs/qwen-round5-evidence-v2.md`、`outputs/experiments/d5r5-qwen/` |
| Lead 独立复跑与核验 | `outputs/experiments/d5r5-lead/`（repro runs、`verify*/`、`compare/`、`figures/`） |
| Harness 修复 | `src/zhixun_engine/harness/live_runner.py`、`live_stages.py`（见 §4.2） |
| 图 | `outputs/experiments/d5r5-gas/figures/`、`outputs/experiments/d5r5-bearing/figures/`、`outputs/experiments/d5r5-engine/figures/`、`outputs/experiments/d5r5-lead/figures/` |

### 复现命令（三任务正式 run，PowerShell 5.1）

```powershell
$env:PYTHONUTF8='1'
$q1=[char]0x201C; $q2=[char]0x201D
$root='D:\Users\1713810750\北京市'+$q1+'人工智能+'+$q2+'创新赛'
$env:ZHIXUN_DATA_ROOT=Join-Path $root '数据集'; $env:BASELINE_ROOT=Join-Path $root 'baseline'
cd D:/zhixun-engine
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task A --config configs/drift/gas_stream_r5.json --decision-policy rule --out-root outputs/experiments/d5r5-repro --experiment-id gas-r5-repro
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task B --config configs/drift/bearing_stream_r5.json --decision-policy rule --out-root outputs/experiments/d5r5-repro --experiment-id bearing-r5-repro
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task C --config configs/drift/engine_stream_r5.json --decision-policy rule --out-root outputs/experiments/d5r5-repro --experiment-id engine-r5-repro
# 红线核验
./.venv/Scripts/python.exe -X utf8 scripts/round4_verify.py --run outputs/experiments/d5r5-repro/gas-r5-repro --out outputs/experiments/d5r5-repro/verify
# 统一对照 + 图
./.venv/Scripts/python.exe -X utf8 scripts/round5_compare.py --task A --r5 outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z --r4 outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z --task B --r5 outputs/experiments/d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z --r4 outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z --task C --r5 <engine-r5> --r4 outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z --out outputs/experiments/d5r5-lead/compare
./.venv/Scripts/python.exe -X utf8 scripts/round5_figures.py --gas-r5 <gas> --gas-r4 <r4-gas> --bearing-r5 <bearing> --bearing-r4 <r4-bearing> --engine-r5 <engine> --engine-r4 <r4-engine> --out outputs/experiments/d5r5-lead/figures
```

## 12. 可视化分析（图表索引）

> 所有图都是脚本从 run 产物重绘（可复现）；图注中的口径与正文一致。图像按“文件路径”索引，
> Markdown 预览支持相对路径时可直接显示（`docs/` 与 `outputs/` 同级）。

### 12.1 气体（A）

| 图 | 路径 | 说明 |
|---|---|---|
| 逐批 E0/E2/r4 | `outputs/experiments/d5r5-gas/figures/main_per_batch_e0_e2_vs_r4.png` | 六批 r5 E0（新 M0）、r5 E2 与 r4 E2 对照；b3/b4 抬升、b6/b8 提升、b7 缺口 |
| 逐批 Δ 与关键类 | `outputs/experiments/d5r5-gas/figures/main_per_batch_delta.png`、`main_acetaldehyde_metrics.png` | Δ vs r4、乙醛 precision/recall 随批变化 |
| batch6/7/8 混淆矩阵 | `outputs/experiments/d5r5-gas/figures/g1_confusion_r4_b6_b7_b8.png` | 乙醛→丙酮/甲苯/乙醇的系统性扩散 |
| batch7 乙醛概率/预测分布 | `g1_batch7_acetaldehyde_probs.png`、`g1_batch7_pred_distribution.png` | 低置信扩散（非自信判错） |
| 逐类 F1 / 特征漂移 | `g1_per_class_f1_by_batch.png`、`g1_feature_drift_heatmap.png` | 类条件分布重叠（乙醛↔甲苯 0.29 倍可分性） |
| 决策策略回放 P0–P5 / G3 | `p0_p5_policy_replay.png`、`g3_replay_ablation.png` | 同一模型/预设下“何时训练”的 0.18 量级差异；回放强度消融 |

### 12.2 轴承（B）

| 图 | 路径（`outputs/experiments/d5r5-bearing/r5-report-assets-20261112T182939Z/figures/`） | 说明 |
|---|---|---|
| 逐设备 RMSE | `fig1_per_device_rmse.png` | E0 vs E2（gate-01/02 −18.98%/−21.98%） |
| RUL 轨迹 | `fig2_rul_trajectories.png` | 真实 vs 预测退化曲线（gate 设备） |
| 不同工况 | `fig3_per_condition.png` | 35/37.5/40Hz 分组（40Hz 不宣称） |
| 逐退化阶段 | `fig4_per_stage.png` | 早/中/晚期误差 |
| stream E0/E2 | `fig5_stream_e0_vs_e2.png` | 五事件 |
| LOO 双报告 | `fig6_loo_dual_report.png` | in-domain（晋升依据） vs 40Hz 越域（诊断） |
| 特征消融 | `fig7_feature_temporal_ablation.png` | 阶次/包络/滚动窗（全部 FAIL） |
| OOD | `fig8_ood_scores.png` | 工况不可分、OOD 分数跟随退化 |
| Arm-B | `fig9_arm_b_counterfactual.png` | 扩 40Hz 角色：安全但收益归零 |

### 12.3 发动机（C）

| 图 | 路径（`outputs/experiments/d5r5-engine/engine-r5-report-20261112T183749Z/figures/`） | 说明 |
|---|---|---|
| 分 FD 指标 | `per_fd_metrics.png` | dev / FD002 / FD004 / FD003 门控：E0 vs 主 E2 vs 保守 E2 |
| 逐事件 RMSE | `per_event_rmse.png` | 13 事件（dev-07 恶化已回滚） |
| 策略对比 | `strategy_comparison.png` | 9 策略同预算对照（S2 主、S7 保守、oracle 仅诊断） |
| RUL 轨迹 | `rul_trajectories.png` | 真实 vs 预测 |

### 12.4 跨任务与 Qwen

| 图/表 | 路径 | 说明 |
|---|---|---|
| 跨任务三面板 | `outputs/experiments/d5r5-lead/figures/fig_cross_task.png` | 三任务逐事件 E0/E2 |
| 气体逐类 F1 / 混淆 | `outputs/experiments/d5r5-lead/figures/fig_gas_class_f1.png`、`fig_gas_confusion.png` | Lead 独立从 run 产物重绘 |
| 轴承逐设备/高估率 | `outputs/experiments/d5r5-lead/figures/fig_bearing_devices.png` | |
| 发动机分 FD | `outputs/experiments/d5r5-lead/figures/fig_engine_fd.png` | |
| 统一对照表 | `outputs/experiments/d5r5-lead/compare/compare.md`（保守）、`compare-s2/compare.md`（主配置） | r5 vs r4 配对表 |
| 规则 vs Qwen 决策 | `outputs/experiments/d5r5-qwen/syn5-{rule,mock,qwen,qwen-ev2}-r5/per_event.json` 与 `docs/qwen-round5.md` §3 表 | 三臂决策序列一致（Qwen 未命中期望 KEEP）；无真实证据对照（授权缺口） |
