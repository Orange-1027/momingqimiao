# 统一 Harness（T2）：A/B/C 可切换入口、可恢复无人值守与回滚

## 一、统一入口命令

仓库根目录（PowerShell 5.1；先 `. D:\zhixun-engine\logs\set_env.ps1`）：

```powershell
# 1) 最小可验收主线：A任务 × 本地流 × 受控合成短流（4轮：训练→门控PASS→生效→回滚）
.\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py run `
  --config configs\\unified\\short_flow.json --mode local_stream `
  --out-root outputs\\experiments\\d2-unified --experiment-id unified-synth-short-baseline

# 2) 恢复同一运行（读持久状态，不重复推进游标/训练/扣预算）
.\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py run `
  --config configs\\unified\\short_flow.json --mode local_stream `
  --out-root outputs\\experiments\\d2-unified --experiment-id unified-synth-short-baseline --resume

# 3) 中断点“真杀进程→重启”证据集（子进程硬杀，比较语义摘要/预算）
.\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py recovery-suite `
  --config configs\\unified\\short_flow.json --mode local_stream `
  --out-root outputs\\experiments\\d2-unified `
  --baseline-run-id unified-synth-short-baseline --points SEAL,TRAIN,RECEIPT,EFFECT,ROLLBACK,ADVANCE

# 4) 三任务真实只读适配验证（官方包身份+SHA+官方Model.load交叉校验，A_SIMULATED）
.\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py verify-adapters `
  --out-root outputs\\experiments\\d2-unified --experiment-id adapter-verification-20261112

# 5) 其它场景：重复事件 / 标签延迟缺失 / 候选超时 / 10轮 / 末轮 / 模拟平台延迟回执
#    configs/unified/{duplicate_event,label_delay,candidate_timeout,ten_round,last_round}.json
```

测试：`.\.venv\Scripts\python.exe -m unittest tests.unit.test_unified_harness -q`（10 项，合成夹具，无原始数据依赖）。

## 二、配置切换表（配置驱动，不写死任务/模式）

| 维度 | 取值 | 配置 | 说明 |
|---|---|---|---|
| 任务 A | 气体 | `configs/unified/task_A.json` | 官方128维六类；事件单位=batch；指标 gas-fixed6-r2 |
| 任务 B | 轴承 B-RUL | `configs/unified/task_B.json` | 官方34维；单位=分钟；RMSE/MAE/高估率 |
| 任务 C | 发动机 RUL | `configs/unified/task_C.json` | 官方24维（sensors0..20→settings0..2）；单位=循环 |
| 模式 local_stream | 本地流 | `configs/run_modes/local_stream.json` | 回执 LOCAL_LOOPBACK，不接触平台 |
| 模式 mock_platform | 模拟平台 | `configs/run_modes/mock_platform.json` | 回执 MOCK_PLATFORM；延迟1次轮询+重复回执 |
| 模式 formal_adapter | 正式适配层 | `configs/run_modes/formal_adapter.json` | 强制官方包/数据根严格身份校验；本轮 PLATFORM_NOT_CONNECTED |

运行模式 → `mode_name`：LOCAL_STREAM / MOCK_PLATFORM / OFFICIAL_ADAPTER；`--mode` 接受 local_stream/mock_platform/formal_adapter（含别名）。

## 三、可恢复语义与证据（`outputs/experiments/d2-unified/`）

- 持久状态：每环节（INIT/到达/封存/评分/训练/门控/发布/回执/生效/超时/回滚/收尾）先落 `state/state.json`（原子替换）+ `state/journal.jsonl`（哈希链）；重启后已提交阶段跳过，副作用前先落 INTENT，重启时按证据“认领提交或重做”。
- 游标推进前核对已提交阶段哈希与平台回执；重复事件/重复回执幂等（不重复训练/预算/发布）；候选超时（DEADLINE_EXCEEDED / 末轮 NO_FUTURE_EVENT）；标签延迟先 PENDING 后补评分、缺失记 ABSENT 不乐观填补；末轮不产生不可评价晋升；回滚恢复权重/预处理/优化器三组哈希。
- 主线产物：`unified-synth-short-baseline/{result.json,checks.json,state/,events.jsonl,ledger.sqlite,ledger-export/,seals/,arms/,candidates/,recovery/}`；`checks.json` 每 run ≥18 项全部 PASS。
- 恢复证据：`unified-synth-short-baseline/recovery/summary.json`（6 个中断点，子进程 exit 70 被杀 → `--resume` 完成；语义摘要相等、预算不重复扣）。其余场景 run 见 `summary.json`（共 30 个 run，16 项聚合 checks 全 PASS）。
- 适配验证：`adapter-verification-20261112/adapter-verification.json`（A/B/C 全 VERIFIED_A_SIMULATED；官方 `Model.load` 交叉校验误差 0；`n_files_opened=51` 是只读验证打开的文件总数，**不是**锁定终测打开数——锁定项 batch9/10、engine test/RUL_FD、bearing raw 3_5 打开计数均为 0）。

## 四、已覆盖 / 未覆盖（如实标注）

已覆盖（SYNTHETIC_ONLY）：进程重启恢复、重复事件幂等、重复回执幂等、候选超时、标签延迟/缺失、末轮、回滚（三组状态哈希）、10 轮状态机、A/B/C × 三模式切换、决策证据白名单、锁定终测不装载、预算不重复扣。
A_SIMULATED（仅只读）：三任务官方包身份（ZIP/checkpoint/public SHA）、官方制品加载、真实公开样本预测/评分、官方 `Model.load` 交叉校验。
DEFERRED / 未覆盖：
1) 真实平台提交与正式回执：本轮 **DEFERRED**（无正式 SDK 许可，`formal_adapter` 只做严格本地身份校验，平台证据不伪造；回执仍标 LOCAL_LOOPBACK/MOCK_PLATFORM）。
2) 真实数据完整在线闭环/训练：**DEFERRED**（T3 覆盖真实训练；T2 用合成流验证系统语义）。
3) B-RUL 原始 CSV→34 维特征在线转换：**DEFERRED**（真实适配验证用官方公开 JSONL 特征；原始 CSV 不重算特征，避免与官方转换器不一致且 3_5 保持未读取）。
4) 长时压测/多进程并发：**DEFERRED**（本轮单进程 + 子进程硬杀恢复）。

## 五、单位口径（任务契约固定）

A 气体：官方 128 维特征、六类（整数1..6 ↔ Ethanol/Ethylene/Ammonia/Acetaldehyde/Acetone/Toluene）、事件单位=batch；B 轴承 B-RUL：官方 34 维（horizontal/vertical 各17）、目标单位=分钟、末快照=0；C 发动机：官方 24 维顺序=sensors[0..20] 后 settings[0..2]、目标单位=循环（cycles）、训练轨迹末周期=0。三任务制品统一官方 `contest.cpu-mlp.v1` 格式，SHA-256 为唯一身份。

## 六、真实数据模式修复（2026-11-12 晚）

统一入口的真实数据模式（`fixture.source=adapted`）此前会通过 `load_adapted_stream()`
一次性预读**全部事件的特征与标签**，违反「每次只给预测侧当前事件特征、封存核验后才开放
反馈」的要求。本轮修复：

- 该路径在统一入口中显式关闭（返回 `LIVE_SOURCE_REQUIRED`），旧路径只保留给已验收的合成运行复现；
- 真实数据流改走两阶段执行器：`scripts/run_unified_harness.py stream --task A|B|C`
  （实现 `harness/live_stream.py` + `harness/live_runner.py` + `harness/live_stages.py`）；
  启动只 `list_events`（数据文件打开 0 次）→ `begin_event` 只返回当前事件特征 →
  E0/E2/候选影子全部封存并核验 → 才 `read_feedback` 解析标签；
- 文件访问审计三阶段（startup/load/recovery）随运行落盘；`--resume` 后重读记 recovery 阶段。

详见 `docs/live-stream.md`（三任务最终验收运行、逐事件表、账本/恢复/故障验证）。
