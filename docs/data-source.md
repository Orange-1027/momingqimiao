# 统一可替换数据源（T7）：接口、两阶段读取、四类反馈、审计与恢复

## 一、接口契约（`src/zhixun_engine/harness/data_source.py`）

```python
source = build_event_source(kind, plan_or_config, data_root, feedback_policy=None)
source.list_events() -> list[dict]        # 启动只加载事件清单，不打开任何数据文件内容
source.begin_event(event_id) -> dict      # 只返回当批特征：event_id/unit_id/arrival_order/
                                          # sample_ids/features(tuple)/file_sha256/phase="features_only"
source.feedback_availability(event_id, dev_arrivals)
    -> "AVAILABLE" | "DELAYED" | "ABSENT" | "SCORE_ONLY"
source.read_feedback(event_id, seal_record) -> dict
    # 封存核验通过后才解析：{"kind":"LABELS"|"SCORES","labels"|"scores",
    #   "label_sha256","released_after_seal":true,"training_use":...}
source.audit() -> {"startup":[...],"load":[...],"recovery":[...],"per_unit":{...}, ...}
source.close() -> dict                    # 固化审计
```

`kind`：`real`（真实气体 `.dat` 批次，包装 `harness/mlp_e0e2.py` 的 `GasFileEventSource`
两阶段读取语义，不修改该文件）、`mock`（合成长流，默认 2 批起）、`sdk`（正式 SDK 占位，
客户端必须运行时注入，本仓库不联网、不伪造平台数据）。

## 二、两种实现

| 实现 | 数据来源 | 两阶段 | 四类反馈 | 证据类别 |
|---|---|---|---|---|
| `GasFileEventSource` | 数据根 `gas+sensor+array+drift+dataset/Dataset/batch{n}.dat`（计划默认 batch3→8，batch9/10 锁定不打开） | 第一次只解析 `token[1..128]` 特征；封存核验后第二次才解析 `token[0]` 标签，两次文件 SHA 必须一致 | normal（delayed/absent 可按策略配置；score_only 需由调用方注入外部评分） | 真实只读 `A_SIMULATED` |
| `MockGasEventSource` | 合成 128 维/六类长流，确定性 | 特征与标签在内存中分离，`begin_event` 不返回标签 | normal / delayed（`delay_until_arrivals`）/ absent / score_only（分数由特征哈希确定性生成、`training_use=blocked`） | `SYNTHETIC_ONLY` |
| `SdkEventSource` | 运行时注入 client | 委托 | 委托 | 占位：未注入时 `SDK_NOT_CONFIGURED`，无平台证据 |

## 三、封存核验（标签释放闸门）

`read_feedback` 必须拿到封存记录，核验失败即拒绝且**绝不解析标签**：

- 记录缺失/为空 → `NO_PREDICTIONS_SEALED`；
- 封存文件缺失、文件 SHA 与记录不符（篡改）、`event_id`/`feature_hash`/`sample_set_hash`/
  `n_samples`/`model_sha256` 与当前事件不一致 → `SEAL_VERIFICATION_FAILED`；
- 反馈未到 → `FEEDBACK_DELAYED`；反馈缺失 → `FEEDBACK_ABSENT`；
- `score_only` → 返回 `kind=SCORES`、`label_sha256=None`、`training_use=blocked`（不伪造标签）。

## 四、文件访问审计（startup / load / recovery 三阶段）

`FileAccessAudit` 记录每条访问 `{phase, unit_id, operation, opened, parsed_label, file_sha256, path, at}`，
聚合输出 `file_access_audit.json`：

- `startup`：`list_events` 只登记清单，**startup 打开次数必须为 0**（`startup_must_be_zero`）；
- `load`：`begin_event`（特征，`parsed_label=false`）与 `read_feedback`（标签，`parsed_label=true`）；
- `recovery`：`enter_recovery()` 后的重放/补读，`recovery_opens` 单独统计；
- `per_unit`：每个 unit 在各阶段打开次数、标签解析次数、文件 SHA。锁定 unit 访问会以
  `LOCKED_UNIT_FORBIDDEN` 拒绝并留审计记录。

## 五、复现与证据

```powershell
# 验收：合成四类反馈 + 真实只读两批(batch3→4) + 进程硬杀→--resume + 三阶段审计
. D:\zhixun-engine\logs\set_env.ps1
cd D:\zhixun-engine
.\.venv\Scripts\python.exe scripts\run_data_source_acceptance.py all `
  --out-root outputs\experiments\d2-datasource --experiment-id d2-datasource-acceptance-20261112
# 统一入口集成：一条合成流 + 一条真实只读两批流（A_SIMULATED）
.\.venv\Scripts\python.exe scripts\run_unified_harness_ds.py --source mock `
  --out-root outputs\experiments\d2-datasource --experiment-id unified-ds-mock-20261112
.\.venv\Scripts\python.exe scripts\run_unified_harness_ds.py --source real `
  --out-root outputs\experiments\d2-datasource --experiment-id unified-ds-real-20261112
# 恢复/中断（任一条）：追加 --interrupt-at SEAL --interrupt-mode kill 后，再用 --resume 重跑
```

测试：`python -m unittest tests.unit.test_data_source -q`（12 项，合成夹具，无原始数据依赖）。

产物：`outputs/experiments/d2-datasource/<run-id>/` 下 `result.json`、`checks.json`（16 项）、
`file_access_audit.json`、`audit_mock.json`、`audit_real.json`、`seals/`、`recovery/`
（baseline + SEAL/SCORE/TRAIN 三个中断点的硬杀 exit=70 与重启等价证据）。

集成入口（不改 `harness/unified.py` 语义）：新增 `scripts/run_unified_harness_ds.py`，
复用官方 A 包 checkpoint（128 维六类）与 `harness.resumable`，逐批走
`list_events → begin_event → 预测封存 → 封存核验 → read_feedback → 评分 → 预算登记 → 游标推进`。

## 六、已覆盖 / 未覆盖

已覆盖（合成 `SYNTHETIC_ONLY`）：接口契约；启动零打开；两阶段解析；封存前取标签拒绝；
篡改封存拒绝；四类反馈；重复投递幂等；锁定 unit 拒绝；SDK 占位不联网；三阶段审计；
进程硬杀后 `--resume` 按原序恢复（游标/预算不重复）。
真实只读 `A_SIMULATED`：batch3→4 两批（1586+161 样本）两阶段读取、封存/篡改核验、类支持计数；
batch5–8 未打开、batch9/10 从未打开。

DEFERRED / 未覆盖：
1) 正式 SDK 接入（`SdkEventSource` 仅占位，需平台会话运行时注入；本轮无网络、无平台证据）；
2) 真实数据 `delayed/absent/score_only` 生产路径（真实源 normal 已验证；其余模式需平台契约确认后启用）；
3) 真实标签参与的模型训练/评分（T7 只做数据源与只读验证；训练由 T1/T3/T13 负责）；
4) 多进程并发读取同一数据源的锁与配额控制（当前单进程）。

## 七、第三轮扩展（2026-11-12 晚）

轴承/发动机新增两阶段事件源 `src/zhixun_engine/tasks/regression_stream_source.py`，
实现与 T7 相同的 `EventSource` 协议语义：

- `list_events()`：启动只读清单（startup 打开 0 次）；轴承 dev=2_1/2_2/2_3、门控=2_4（官方
  validation 公开行）/2_5（原始重建），init_fit=1_1/1_2，init_valid=1_3，审计=1_5，锁定=3_5；
  发动机 dev=FD002/FD004 各 6 个整机批、门控=FD003 86–100、审计=FD001 86–100、
  init_fit=FD001 1–60、init_valid=FD001 61–80，test/RUL 文件永不打开；
- `begin_event()`：只解析当前事件的特征（一次只保留当前设备/整机批）；发动机按官方
  feature_paths 规范化 24 维顺序（sensors[0..20]+settings[0..2]），逐周期因果；
- `read_feedback()`：`data_source._verify_seal` 核验通过后才派生/解析标签
  （轴承 RUL 分钟、发动机 RUL 循环），文件 SHA 不一致时拒绝；
- `enter_recovery()`：恢复后读取记 recovery 阶段；
- 文件访问审计三阶段落盘（各 run `audit/file_access_audit.json`）。

气体继续复用 T7 real 源；统一入口真实数据流见 `docs/live-stream.md`。
