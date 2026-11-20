# 智训引擎第五轮（r5）独立验证报告

> 验证时间：2026-11-13 02:38–02:55（Asia/Shanghai）｜验证者：**verifier**（独立于 gas-opt / bearing-opt / engine-opt / qwen-v2 作者）
> 范围：只读核验 + 独立复跑。未修改任何作者 docs / config / src / run 产物；本次新增仅本文件、
> `outputs/experiments/d5r5-verify/`（4 个复跑 run + 2 份 verify）、`outputs/diagnostics/d5r5-verification/verify_metrics.py`。
> 环境：`docs/round5-protocol.md` §1（`.venv` Python 3.11.9 / numpy 2.1.3 / sklearn 1.5.2；`.venv-d01` worker），数据根/基线根由 `ZHIXUN_DATA_ROOT` / `BASELINE_ROOT` 注入。
> 证据等级：三任务与 Qwen 全部为 **A_SIMULATED / DEV_REPLAY**（Qwen 为 SYNTHETIC_ONLY），**不是独立泛化证据**，不得外推 B_OFFICIAL。

## 0. 总判定

| 维度 | 判定 | 一句话 |
|---|---|---|
| 红线（锁定数据/封存顺序/预算/Qwen 外发/配置指纹） | **PASS** | 10 个交付 run 经 `round4_verify.py` 全部 PASS（本报告 §1） |
| 三任务主指标复算 | **PASS** | 与声称值差异 ≤5e-7（气体）/ ≤5e-4（轴承四舍五入）/ 0（发动机逐位）；Qwen 0.4150777537 四臂一致 |
| 独立复跑 semantic_digest | **gas/bearing PASS；engine 有条件 FAIL** | gas `22b03410…`、bearing `b77892cc…` 与作者 run 逐字节一致；engine 复跑指标/决策逐位一致但 digest 不同（根因：候选制品 KMeans 质心浮点抖动，见 §2） |
| 单测 | **PASS** | 按任务原文命令：`Ran 500 tests, OK (skipped=6)`，77.9 s |
| 泄漏/时序审计 | **PASS（附 1 条设计边界）** | 无未来标签入拟合、无门控数据拟合、无锁定数据读取；轴承替代证据含 dev 设备标签（预注册离线证据，见 §5 风险） |
| 报告一致性 | **PASS 但需修 10 处文档数字/口径** | 主结论均与产物一致；§4 列出需作者修正的条目，均不改主结论 |

**总体：核验通过、结论可采信**；唯一实质复现差异是发动机候选制品字节级不可复现（指标零差异），另有 10 处文档数字/口径不一致（文档层）。

## 1. 核验项 PASS/FAIL 表

| # | 核验项 | 判定 | 证据（路径/数字） |
|---|---|---|---|
| 1 | 气体主指标：六批 E2 均值=0.7543923844561128、E0=0.5835558162597932 | PASS | `outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/result.json`；逐批与 `docs/gas-round5.md` §7.1 全对（复算脚本 §2） |
| 2 | 轴承主指标：E0 392.1313431842 → E2 339.2318095745；gate-01 −18.976%、gate-02 −21.977% | PASS | `outputs/experiments/d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z/result.json` |
| 3 | 发动机：主配置 dev pooled 54.449464→50.123452（−7.945004%）；FD002 −7.876%、FD004 −7.979%、FD003 门控 −8.167%；13 事件均值 50.232894/54.748682 | PASS | `outputs/experiments/d5r5-engine/engine-r5-main-20261113T023345/result.json` |
| 4 | 发动机保守：dev pooled 52.526555（−3.5315%）；FD002 −7.034%/FD004 −1.849%/门控 0.00% | PASS | `outputs/experiments/d5r5-engine/engine-r5-conservative-20261113T023525/result.json` |
| 5 | 发动机 verdict 如实：主配置 INSUFFICIENT（max_event +3.8428% > +2%）、保守 IMPROVE；未宣称主配置 IMPROVE | PASS | 同上 result.json `.verdict`；`docs/engine-round5.md` §5.4/§6 |
| 6 | Qwen 合成：四臂 E2 均值均 0.4150777537380935、digest 均 `6aac4a0f…`；qwen 两 run 20/20 checks、rule/mock 14/14 | PASS | `outputs/experiments/d5r5-qwen/syn5-{qwen-r5,qwen-r5-ev2,rule-r5,mock-r5}/result.json` |
| 7 | 红线：气体 batch9/10、轴承 3_5、发动机 test/RUL 打开 0；seal_before_label PASS；预算≤上限；promotion 计数一致；config_sha256=磁盘文件 | PASS | `outputs/experiments/d5r5-verify/verify-real/verify.json`（6 run）、`verify-qwen/verify.json`（4 run）全部 PASS |
| 8 | 预注册时序：四个预注册均在运行前落盘，run sha 与预注册 sha 一致 | PASS | 气体 18:16:48Z < 运行 18:16:53Z；轴承 LOO 预注册 18:18:09Z < 结果 18:18:11Z < stream 18:23:31Z；发动机 18:27:47Z < 18:33:47Z；Qwen 18:20:11Z < 各 arm |
| 9 | r4 既有配置未被修改 | PASS | 磁盘 sha = r4 原 run 记录 config_sha：gas `49dd66e7…`、bearing `d7790216…`、engine `ef13a8f2…` |
| 10 | 三处 Harness 修复 + r4 回归 | PASS | 代码 `live_runner.py:677`（门控块应用 pending effect）、`live_stages.py:1109-1117`（effective_from_event_id fallback）、`live_stages.py:1253-1254`（回滚保留 meta）；r4 postfix digest 仍 `8f72bbc9/fe312b1e/a5911c6c`、14/14 PASS（`outputs/experiments/d5r5-lead/r4-*-postfix`） |
| 11 | 全量单测与 delivery | PASS | `Ran 500 tests, OK (skipped=6)`（无数据根 env；带协议 env 时 skipped=5，Ran 仍 500）；delivery 测试恢复 PASS |
| 12 | 泄漏/时序（详见 §5） | PASS | 候选 fit 池只含 init_fit+已评分事件；事件 k 的 E2 模型均产生于 k 之前；Qwen 证据包只含决策时点已知信息 |
| 13 | 独立复跑 digest：gas/bearing | PASS | 本报告 §2：`22b03410…` / `b77892cc…` 与作者 run 完全一致 |
| 14 | 独立复跑 digest：engine 主/保守 | **FAIL（有解释）** | 指标/决策逐位一致，但 digest `aa37b96e…` vs 作者 `99294a73…`、保守 `6ea42d24…` vs `3986f4e3…`；根因见 §2 |

## 2. 独立复跑（新增产物，未复用作者实验 id）

| 任务 | 复跑路径 | status | semantic_digest（复跑 vs 作者） | 指标对比 |
|---|---|---|---|---|
| 气体 | `outputs/experiments/d5r5-verify/gas-r5-repro-verifier/` | COMPLETED 14/14 | `22b03410de059887…` **= 作者** `22b03410…` | 六批 E0/E2 逐位一致 |
| 轴承 | `outputs/experiments/d5r5-verify/bearing-r5-repro-verifier/` | COMPLETED 14/14 | `b77892ccc60bf7fc…` **= 作者** `b77892cc…` | 五事件 E0/E2 逐位一致 |
| 发动机主 | `outputs/experiments/d5r5-verify/engine-r5-repro-verifier/` | COMPLETED 14/14 | `aa37b96eb0889fa1…` ≠ 作者 `99294a73d00b…` | 13 事件 E0/E2 **逐位一致（0 个浮点差异）**、promotions/rollbacks/verdict 相同 |
| 发动机保守 | `outputs/experiments/d5r5-verify/engine-r5-conservative-repro-verifier/` | COMPLETED 14/14 | `6ea42d24cbe6270c…` ≠ 作者 `3986f4e3…` | 逐位一致，verdict 相同 |

**发动机 digest 差异根因（已定位，非指标/泄漏问题）**：候选进制品只有 `cond_centroids` 数组存在
浮点级差异（KMeans 质心 |Δ|max = 1.4e-14，两个候选分别为 1.42e-14 / 7.11e-15），`model_pickle` 及全部
预测数组逐位相同；制品 sha 因此不同，而 `semantic_digest` 绑定了 arm/晋升的制品 sha（`semantic_payload`
的 `arms`/`promotions` 是唯一差异项）。即：**建议把“metric/decision 可复现”与“制品字节可复现”分开表述**；
若下游用 digest/artifact sha 做跨机身份，需对 KMeans 质心做规范化（如定点舍入）后再序列化。

复跑命令（PowerShell，仓库根，环境同协议 §1）：
`./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task A|B|C --config configs/drift/<task>_stream_r5*.json --decision-policy rule --out-root outputs/experiments/d5r5-verify --experiment-id <name>`

## 3. 单测与代码回归（Ran/OK/FAIL）

- 按任务原文命令（不带额外 env）：`./.venv/Scripts/python.exe -m unittest discover -s tests/unit -p "test_*.py" -q`
  → **Ran 500 tests in 77.907s；OK (skipped=6)**，exit 0。带协议环境变量 `ZHIXUN_DATA_ROOT` 时：**Ran 500、OK (skipped=5)**
  （差异来自 `tests/unit/test_gas_e0.py:109` 的 `skipUnless(ZHIXUN_DATA_ROOT)`；报告引用数字时应注明环境）。
- 未发现 FAIL；`outputs/experiments` 下仍有 2 个 `status=FAILED` 的**非交付族**开发 run：
  `d5r5-engine/engine-r5-replay-devsmoke-01`（离线回放冒烟）、`d5-engine/engine-r4-compare-DEV-…`（r4 既有），
  不影响全量单测与 delivery 证据（500 OK 已含 delivery-evidence 测试）。
- 三处修复回归：r4 三任务 postfix run `semantic_digest` 与 r4 原 run 逐字节一致、14/14 PASS；两处 r5
  回滚恢复（发动机主 dev-08、保守 dev-12）均成功（E2 恢复官方 MLP，dev pooled/verdict 与文档一致）。

## 4. 数字与报告不一致处（需作者修正；均不改主结论）

| # | 文档位置 | 文档声称 | 实际（产物为准） |
|---|---|---|---|
| a | `docs/round5-report.md:180`（§4.2） | 全量单测 “Ran **474** tests, OK (skipped=6)” | 实际 **Ran 500、OK (skipped=6)**；同文 §1:45 已是 500，自相矛盾。`docs/bearing-round5.md:75`、`docs/qwen-round5.md:17/142` 同引 474，均应更新为 500 |
| b | `docs/round5-report.md:115`（§3.2） | batch8 乙醛 recall **0.6364** | 在线 r5 E2 的 batch8（dev-06）乙醛 recall = **0.4545**（`per_event.E2_display.class4_recall`）；0.6364 是离线 P4/P5 回放值，不应写入在线结果 |
| c | `docs/round5-report.md:164`（§4.1） | 40Hz “3_1 **+61.4%**、3_2 **+50.9%**” | r5 LOO 产物：**+61.299% / +50.748%**；同文 §4.4:205 写的 +61.3%/+50.8% 才与产物一致 |
| d | `docs/round5-report.md:271-280`（§5.3） | dev-02 门控 “PASS（**−?**）”；dev-04 −15.06%、dev-05 −21.28%、dev-10 −11.22%、dev-11 −11.24% | 占位符未填（应为 **−17.84%**）；按四舍五入应为 **−15.07% / −21.27% / −11.23% / −11.25%**（dev-06 应为 −13.39%，文档 −13.38%）。`docs/engine-round5.md` §5.1 是正确的 |
| e | `docs/engine-round5.md:306-314`（§6 保守配置表） | 逐事件相对列 −2.63/−5.16/−7.38/−5.11/−2.17/−2.29/−0.34/−1.95/−0.16% | 实际（result.json 复算）**−5.22/−11.70/−17.89/−10.98/−4.05/−3.67/−0.53/−3.14/−0.23%**；绝对 RMSE、pooled −3.53%、verdict IMPROVE 均正确，仅相对列系统性偏小约 2 倍 |
| f | `docs/gas-round5.md:292`（§7.2） | “监测 4 条**全 OK**、0 回滚” | 实际 3 OK + **1 条 ALERT**（dev-05 precision_c4=0 < 0.25，consecutive=1，未触发回滚）；ALERT 记录已落盘，应如实写 |
| g | `docs/gas-round5.md:91`/§6、`docs/round5-report.md:455`（§11） | G3 证据指向 `gas-r5-policy-table-20261112T182234Z` | 该 run 的 G3d（仅近期）= **0.735360**；文档 G3d=0.756902（b7 0.7422）出现在**后一个** run `…182258Z`；P0–P5 两 run 相同，仅 G3 证据路径需改 |
| h | `docs/qwen-round5.md:24`（§2） | “**19 项** checks 全 PASS” | 实际 **20/20**（旧/新 qwen run 均 20）；`docs/qwen-round5-evidence-v2.md` §6 已注明该差异，主文档未改 |
| i | `docs/round5-report.md:44`（§1） | Qwen “全部交付 run PASS（`d5r5-lead/verify*/verify.json`）” | Lead `verify-qwen/verify.json`（02:25）只覆盖 3 个 Qwen run，**不含 ev2**（02:34 生成）；本次 verifier 的 `verify-qwen` 覆盖 4 个（含 ev2）且 PASS，建议更新引用 |
| j | `docs/round5-report.md:256-257`（§5.2） | 主配置 13 事件均值 “50.233（E0 54.749，**−8.33%**）”、保守 “（−3.83%）” | −8.33% 是 verdict 的**逐事件相对均值**（mean_relative_delta），与相邻两数之比 −8.25% 不同；保守按两均值之比为 −3.82%。建议显式标注口径（§7 的 compare 口径为 −8.04%/−3.61%），避免三个“相对值”混用 |
| k | `docs/round5-report.md:403`（§8.3-3） | 句中插入了 “**主配置 dev pooled −7.9450%…**” 整段 | 编辑残留（属下一段结论），建议移出或删除 |

- 全部主结论的**数字本身**已由产物复算确认（§1 表、§2 复跑、§5）；以上均为文档层错误/未更新。
- 报告证据等级标注总体到位：三任务均写 A_SIMULATED / DEV_REPLAY，轴承明确“适用域内、不构成跨工况突破”，
  发动机明确“verdict INSUFFICIENT 不等于 IMPROVE”、oracle 为诊断上界，Qwen 明确 SYNTHETIC_ONLY 与非真实性能证据。
  **未发现把离线回放/合成结果写成在线成绩或 B_OFFICIAL 的夸大表述**。

## 5. 红线与泄漏/时序审计（全部 PASS；附 2 条边界）

**红线（`scripts/round4_verify.py`，本次独立复跑）**：气体 r5、气体 r4 对照、轴承 r5-fixed、轴承首跑、发动机主/保守
共 6 run → `outputs/experiments/d5r5-verify/verify-real/verify.json` **PASS**；Qwen 4 run（含 ev2）→
`verify-qwen/verify.json` **PASS**。逐项：locked 打开 0；`seal_before_label` 违规 0；预算
（gas 3/2/0、bearing 1/1/0、engine 主 2/2/1、保守 2/1/1、Qwen 1/0/0 均 ≤ 上限）；promotion 计数一致；
真实证据 qwen_calls=0；SYNTHETIC_ONLY run 的 qwen 调用 ≤3/≤6000；config sha 与磁盘一致。

**时序/泄漏（独立阅读产物 + 代码）**：
1. **候选拟合池只含 init_fit + 已评分事件**：气体 cand-A-1-1 `[init_fit,dev-01]`、cand-A-4-2 `[…dev-04]`、
   cand-A-5-3 `[…dev-05]`，`produced_after_event` 分别为 dev-01/04/05（`ledgers/ledger-export/candidates.json`）；
   轴承 cand-B-1-1 `[init_fit,dev-01]`；发动机 cand-C-1-1 `[init_fit,dev-01]`、cand-C-7-2 `[…dev-07]`（fit 行数
   20626/76119 与事件 n 之和严格吻合）。
2. **事件 k 的 E2 制品均产生于 k 之前**：逐事件 `E2_model_sha256` 与候选 sha/fit 池映射全部满足
   `produced_after_event < 事件序号`（气体 dev-03 起/轴承 gate-01 起/发动机 dev-03/dev-09 起换冠军），
   E2=初始官方 sha 的事件均早于首次生效点。
3. **触发只读已评分计数**：气体 `r5_schedule` 实现 `stream_driver.py:605-609` 仅统计 `judgeable` 历史条数，
   不读标签值；轨迹 P0–P5 与正式 run 的决策表一致（dev-01/dev-04 `SCHEDULED_TRAINING`）。
4. **先封存后释放标签**：审计 `per_unit.operations` 记录 `open_features_only` → `open_labels_after_seal`；
   封存文件 `sealed_at` 均早于对应标签解析；round4_verify `seal_before_label` PASS（detail 无违规）。
5. **锁定数据**：气体 batch9/10 不在 per_unit；轴承 3_5 打开 0；发动机 test/RUL 8 个文件打开 0。
6. **轴承替代证据**：预注册 `configs/experiments/bearing_loo_r5.json`（sha `f58bc19f…`）+ 运行目录
   `pre_registration.json`（18:18:09Z）先于预测（18:18:11Z）；折集为整根 `{Bearing1_3, Bearing2_2, Bearing2_3}`，
   门控设备 2_4/2_5 与锁定 3_5 被排除，2_4 的 42 行从控制预测中剔除（8711→8670），checks 14/14 true；
   报告 sha `e67d4427…` 与 config 登记、gate 实际校验值三方一致；gate 结论 `PASS_SUBSTITUTE_LOO` 只基于该报告。
7. **发动机工况感知无标签泄漏**：`round5.py` 工况识别只用 `settings[0..2]` 的确定性 KMeans（拟合侧、无 RUL/FD），
   30 周期摘要严格因果窗口；候选 fit_event_ids 不含 FD003 门控（门控事件 rul-gate-01 只用最终冠军评估）。
8. **Qwen 证据包只含决策时点已知信息**：ev2 e1/e2/e3 `evidence_pack` 字段为当前事件封存聚合、截至当前的
   `event_history`、历史候选 `candidate_history`、预算计数器、结构化的 `opportunity_cost`（gate/effective/future
   均由协议结构推导）；**未含未来事件质量/candidate_delta**；`real_evidence_env_set=false`、证据类别
   SYNTHETIC_ONLY、数据源 10 个合成内存事件、无真实数据文件打开。

**边界/风险（不构成红线违反，但需 Lead 知情）**：
- ① 轴承 r5 替代证据的**生成时点早于 stream**，其 in-domain 折包含 dev 设备 2_2/2_3 的标签（这两根在 stream 中
  于 dev-02/dev-03 才释放）。由于它是预注册 preset 级证据、不参与任何事件预测、且门控决策发生在 dev-03 评分后，
  时序上合法；但这是“离线预注册证据设计”而非“决策时点信息”，若下一轮改变 trigger/预算使候选在 S2/S3 实例化，
  必须重新预注册（bearing 文档 §14.2 已登记）。
- ② 发动机候选制品非官方 `contest.cpu-mlp.v1` 格式（自包含 npz + 主环境 custom predict hook），平台侧评分/镜像
  链路需复验（engine 文档 §13.2 已登记）。
- ③ 发动机制品字节级不可复现（§2），若下游以 digest 作为跨机身份需规范化。

## 6. 可直接采信的结论（建议对外表述）

1. 气体在 **A_SIMULATED / DEV_REPLAY** 下六批 E2 Macro-F1 均值 **0.754392 ≥ 0.70 目标**（r4 0.688993），
   逐批可复算、14/14 checks、batch9/10 打开 0；增益含“新 M0 抬高 E0（0.420265→0.583556）”的静态成分，
   不得表述为纯自适应收益。
2. 轴承 r5 在**适用域内（35Hz/37.5Hz）**经预注册 in-domain LOO 替代证据晋升，E2 392.131→339.232（verdict IMPROVE，
   聚合 −13.49%），gate-01/02 各 −18.98%/−21.98%；**不构成跨工况突破**（40Hz 越域仍 +61.30%/+50.75%）。
3. 发动机：主配置 dev pooled **54.4495→50.1235（−7.945%）**、FD002 −7.88%、FD004 −7.98%、FD003 门控 −8.17%，
   但 dev-07 单事件 +3.84% 触发冻结最差事件守卫 → harness **INSUFFICIENT，不宣称 IMPROVE**；保守配置
   dev pooled −3.53%、最差事件 0.00%、FD003 0.00%、verdict **IMPROVE**。上述数字与离线因果回放逐位一致（差 1.1e-13）。
4. Qwen：本轮真实调用仅发生于**合成证据**（共 6 calls/9151 tokens，两 run 各 3/4459 与 3/4692，均 ≤3/6000），
   证据包 v2 未改变决策、未证明决策增量价值（负结果）；真实 dev 证据零外发、授权缺口仍在 → **不得宣称 Qwen 真实收益**。
5. Harness 三处修复（门控块 pending effect、effective_from_event_id fallback、回滚恢复 meta）经 r4 digest 不变 +
   500 项单测 OK + 轴承/发动机回滚路径实测验证，**可作为本轮机制性改进采信**。
6. 本轮全部结论的证据等级为 **A_SIMULATED / DEV_REPLAY（Qwen 为 SYNTHETIC_ONLY）**；独立评价只能来自锁定终测或
   官方 B 流（本轮未打开），**不得外推为 B_OFFICIAL 成绩**。

## 7. 本次验证的未覆盖项

- 未重跑离线回放/轨迹/诊断脚本（仅核对已落盘产物与文档数字）；B2/B3/B4 特征消融、r4 历史产物未重新生成。
- 发动机保守配置仅复跑 1 次；未做跨机（Linux）复现；未验证自定义 HistGB 制品在官方 worker/镜像链路的可加载性。
- 未对 Qwen 真实证据路径做任何外发测试（红线禁止）；未设置 `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED`。
- 报告引用的图（PNG）只做存在性核对，未逐图检查数值一致性。

## 8. 证据索引（本次新增/关键引用）

- 复跑 run：`outputs/experiments/d5r5-verify/{gas-r5-repro-verifier,bearing-r5-repro-verifier,engine-r5-repro-verifier,engine-r5-conservative-repro-verifier}/`
- 红线核验：`outputs/experiments/d5r5-verify/verify-real/verify.json`、`verify-qwen/verify.json`
- 复算脚本与输出：`outputs/diagnostics/d5r5-verification/verify_metrics.py`（本次运行输出日志内联于报告 §1/§2 数字）
- 作者侧被核验产物：`outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/`、`d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z/`、
  `d5r5-engine/engine-r5-main-20261113T023345/`、`d5r5-engine/engine-r5-conservative-20261113T023525/`、`d5r5-qwen/syn5-*/`
- 预注册：`outputs/experiments/d5r5-gas/preregistration/`、`d5r5-bearing/loo-r5-20261112T181809Z-9ea80c/pre_registration.json`、
  `d5r5-engine/engine-r5-prereg-20261112T182747Z/preregistration.json`、`d5r5-qwen/preregistration/syn5-budget/`
