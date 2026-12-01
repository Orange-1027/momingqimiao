# R25–R31 现代运行族提取覆盖报告（契约 v1）

- 生成时间：`2026-11-24T15:23:17+08:00`
- 生成脚本：`extraction/modern/extract_modern.py`（`--family` 分片 + `.state/` 断点续跑 + `--merge` 合并 + `--selfcheck` 自检）
- 数据源（只读）：`D:\zhixun-engine\outputs\experiments` 下 r25/r26/r27/r28/r29/r30/r31-* 共 40 个族根目录；`r31-p*-worktree` 仅引用未重复计数。
- 记录契约：`r32-p0/schema/records.md` v1；所有时间为 ISO-8601(+08:00)，未知字段为 null。

## 1. 总量

| 记录类型 | 行数 | 文件 |
| --- | --- | --- |
| run_containers | 329 | `run_containers.jsonl` |
| experiments | 301 | `experiments.jsonl` |
| steps | 6847 | `steps.jsonl` |
| candidates | 2177 | `candidates.jsonl` |
| lineage | 1020 | `lineage.jsonl` |
| missing_assets | 5 | `missing_assets.jsonl` |

- 真实工业训练判定（同时具备轮次记录 + 工业数据行/散列 + 训练产物或工业验证指标 + 非 mock/smoke/preflight）：**284** 条 experiment。
- 拒绝/失败/停止/保留：{"failed": 0, "rejected": 155, "stopped": 0, "held": 19, "unknown": 35}
- 质量分级（experiment）：{"Q3": 284, "Q1": 8, "Q2": 9}
- experiment_kind：{"industrial_training_run": 128, "candidate_experiment": 11, "mock_run": 3, "sdk_round": 159}

## 2. 分族计数

| family shard | 根目录 | containers | experiments | real_training | steps | candidates | Q3 | Q2 | Q1 | Q0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r25 | r25-runs, r25-final-20261123 | 37 | 35 | 35 | 2275 | 661 | 35 | 0 | 0 | 0 |
| r25-analysis | r25-analysis | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| r25-smoke | r25-smoke | 2 | 1 | 0 | 65 | 20 | 0 | 1 | 0 | 0 |
| r26 | r26-runs, r26-final-20261123 | 25 | 23 | 23 | 1495 | 421 | 23 | 0 | 0 | 0 |
| r27 | r27-runs, r27-final-20261123 | 12 | 10 | 9 | 650 | 192 | 9 | 1 | 0 | 0 |
| r27-bench | r27-family, r27-screening, r27-contract | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| r28 | r28-b, r28-c, r28-final-20261124, r28-repro, r28-preflight | 35 | 30 | 29 | 1950 | 567 | 29 | 1 | 0 | 0 |
| r28-eff | r28-efficiency-20261123, r28-trial-fix-20261123 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| r29 | r29-a-on-demand-20261124, r29-b-on-demand-20261124, r29-c-on-deman | 21 | 17 | 17 | 100 | 83 | 17 | 0 | 0 | 0 |
| r30 | r30-on-demand-20261124 | 7 | 6 | 6 | 60 | 60 | 6 | 0 | 0 | 0 |
| r31-p12 | r31-p12-format-check, r31-p12-matrix, r31-p12-r02-check, r31-p12-s | 21 | 21 | 21 | 21 | 21 | 21 | 0 | 0 | 0 |
| r31-p2 | r31-p2-acceptance, r31-p2-blind-replays, r31-p2-contract, r31-p2-e | 67 | 60 | 57 | 60 | 62 | 60 | 0 | 0 | 0 |
| r31-p3 | r31-p3 | 36 | 35 | 35 | 80 | 34 | 34 | 1 | 0 | 0 |
| r31-p4 | r31-p4 | 56 | 55 | 52 | 91 | 56 | 50 | 5 | 0 | 0 |

## 3. 提取粒度与去重口径

- **R25–R28（arm/chain）**：含 `frozen-config.json`+`rounds.jsonl` 的 arm 目录 = 1 个 `run_container` + 1 条 `experiment`（`industrial_training_run`）；`rounds.jsonl` 的 10 轮 = 10 个 `step`；`host-state/round-NN/<candidate>/training.json` 作为 attempt 级 step 补充；每轮候选 = 1 条 `candidate`。smoke/preflight/test 目录标 `mock_run` 且 `extra.evidence_flags` 含 `not_real_training`。
- **R29/R30（on-demand / fixed chain）**：含 `initial/`+`round-NN/` 的 chain 目录 = 1 条 `experiment`；`round-NN/{round-summary,result}.json` = step；`round-NN/candidate/*` = candidate。R29-c-epoch-paired 的 `anchor-r01`、`rNN-ep2/ep5` 单轮目录 = 独立 experiment（epoch 配对探针），ep2/ep5 之间写 `epoch_paired_control` lineage。
- **R31**：以 `audited-trajectories.json`（r31-p4）驱动的每个单轮 run 目录（`<mode>/<task>/rNN/<arm>`，内含 `case-*/work-*/sdk-*`）= 1 条 `sdk_round` experiment；`chain/<task>/<arm>`（p4）或 `chain/<arm>`（p3）= 1 条 `chain_arm` 聚合 experiment（10 轮 = steps），其成员单轮**不再**重复计为 chain 之外的新实验单位；其余 r31 族（p12/p2）按含 `round-NN.json` 的 run 目录提取。`compat`/`matched-retry`/`opportunity-retry` 为兼容与重试试跑；`projections/` 为数据投影，**不计入实验**。
- **Qwen 调用**：R25–R28 全部 10 轮均为 `LOCAL_HOST_STUB_ACCEPTED`（本地桩回执，非真实网关），`extra.model_receipt_kind=LOCAL_HOST_STUB`、`qwen_involved=false`；R31 真实网关回执路径写入 `extra.raw_call_paths`，call 记录本身由 agent-swan 负责，未导出 `qwen_calls`。
- **去重**：`record_id` 全局唯一（脚本合并时按 id 去重）；R31 的 `matched_initial` 与 `matched` 指向同一批 run 目录（36 个），只计一次；r31-p*-worktree 副本仅作引用。

## 4. 抽样回读核验（每族 ≥3 条）

共回读核验 116 条，失败 0 条。

| family | unit | 记录 | 回读源路径 | 核验点 | 结果 |
| --- | --- | --- | --- | --- | --- |
| r25 | experiment | `exp:modern:c7c82cfb5bdbc56c` | `r25-runs/R25-A1-hist_equal` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r25 | experiment | `exp:modern:99fa7b543984055a` | `r25-runs/R25-C2-ep2` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r25 | experiment | `exp:modern:9164c98aa8742289` | `r25-final-20261123/E2-C` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r25 | step | `step:modern:4f59c35898a1a825` | `r25-runs/R25-A1-hist_equal/rounds.jsonl` | step source exists | PASS |
| r25 | step | `step:modern:a7a4fe3b8a58cb55` | `r25-runs/R25-C2-ep2/host-state/round-07/C-r02` | step source exists | PASS |
| r25 | step | `step:modern:4e8ba937897309e6` | `r25-final-20261123/E2-C/host-state/round-10/C-r10` | step source exists | PASS |
| r25 | candidate | `cand:modern:74ce5793065649a9` | `r25-runs/R25-A1-hist_equal/artifacts/r25-R25-A1-hist_equal-A-candidate-r01/checkpoin` | artifact sha match=True | PASS |
| r25 | candidate | `cand:modern:afc7194cd88242b4` | `r25-runs/R25-B7-matched_r2_guard/work/sdk-B-r1-tl54figq/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r25 | candidate | `cand:modern:b3d48d690f1e94a7` | `r25-final-20261123/E2-C/work/sdk-C-r9-e1skaa2v/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r25 | container | `local_fs:run_container:f77d8a864ee08156` | `r25-runs` | container path exists | PASS |
| r25-analysis | experiment | `exp:modern:8f39368a556cc684` | `r25-analysis/A/ablations.json` | source exists | PASS |
| r25-analysis | experiment | `exp:modern:63991eb4a0d8601e` | `r25-analysis/B/ablations.json` | source exists | PASS |
| r25-analysis | experiment | `exp:modern:ac918b4b3921061a` | `r25-analysis/C/offline_ablation_c.json` | source exists | PASS |
| r25-analysis | container | `local_fs:run_container:71002a0b2e10cd39` | `r25-analysis` | container path exists | PASS |
| r25-smoke | experiment | `exp:modern:6504c71cd6c1e390` | `r25-smoke/E1/A` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r25-smoke | step | `step:modern:41c48d5450376c34` | `r25-smoke/E1/A/rounds.jsonl` | step source exists | PASS |
| r25-smoke | step | `step:modern:9781fe63a6718abf` | `r25-smoke/E1/A/host-state/round-07/A-r02` | step source exists | PASS |
| r25-smoke | step | `step:modern:f8180a25d9176cf4` | `r25-smoke/E1/A/host-state/round-10/A-r10` | step source exists | PASS |
| r25-smoke | candidate | `cand:modern:7f734fed3c8b70d4` | `r25-smoke/E1/A/artifacts/r24-E1-A-candidate-r01/checkpoint.npz` | artifact sha match=True | PASS |
| r25-smoke | candidate | `cand:modern:948027dfa19b57d5` | `r25-smoke/E1/A/work/sdk-A-r1-dv6h3jiy/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r25-smoke | candidate | `cand:modern:cb07b940cc97d722` | `r25-smoke/E1/A/work/sdk-A-r9-8q3g0sfj/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r25-smoke | container | `local_fs:run_container:1d90264e497a9d03` | `r25-smoke` | container path exists | PASS |
| r26 | experiment | `exp:modern:00a5ba173bead3d4` | `r26-runs/R26-A1-hist_share50` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r26 | experiment | `exp:modern:c8b5081a52a6dfb4` | `r26-runs/R26-C1-ep5_overest12` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r26 | experiment | `exp:modern:8e161d0ade34b83e` | `r26-final-20261123/E2-C` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r26 | step | `step:modern:e1e862fcfa097a28` | `r26-runs/R26-A1-hist_share50/rounds.jsonl` | step source exists | PASS |
| r26 | step | `step:modern:0a520bce398870a3` | `r26-runs/R26-C1-ep5_overest12/host-state/round-07/C-r02` | step source exists | PASS |
| r26 | step | `step:modern:c9931a42d3ba6975` | `r26-final-20261123/E2-C/host-state/round-10/C-r10` | step source exists | PASS |
| r26 | candidate | `cand:modern:926babf5fe60ee64` | `r26-runs/R26-A1-hist_share50/artifacts/r25-R26-A1-hist_share50-A-candidate-r01/check` | artifact sha match=True | PASS |
| r26 | candidate | `cand:modern:90d4af93f5aa7a8d` | `r26-runs/R26-B6-long15_noguard_diag/work/sdk-B-r1-amojjzf0/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r26 | candidate | `cand:modern:b709d00f6c9d0208` | `r26-final-20261123/E2-C/work/sdk-C-r9-ampx4dnc/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r26 | container | `local_fs:run_container:5dee7627b3c5707b` | `r26-runs` | container path exists | PASS |
| r27 | experiment | `exp:modern:4b59450a74bda9dd` | `r27-runs/R27-B-test2` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r27 | experiment | `exp:modern:ad05d58d7d7923de` | `r27-final-20261123/E1f-B` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r27 | experiment | `exp:modern:50967c071ee69911` | `r27-final-20261123/E2-C` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r27 | step | `step:modern:c407b1380af652dc` | `r27-runs/R27-B-test2/rounds.jsonl` | step source exists | PASS |
| r27 | step | `step:modern:72a24c3c921b3eaf` | `r27-final-20261123/E1f-B/rounds.jsonl` | step source exists | PASS |
| r27 | step | `step:modern:51f50bfb5296103f` | `r27-final-20261123/E2-C/host-state/round-10/C-r10` | step source exists | PASS |
| r27 | candidate | `cand:modern:11e8887764df7fab` | `r27-runs/R27-B-test2/artifacts/r25-R27-B-test2-B-candidate-r01/checkpoint.npz` | artifact sha match=True | PASS |
| r27 | candidate | `cand:modern:eea51d4479de81c0` | `r27-final-20261123/E1f-A/work/sdk-A-r6-4859dhke/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r27 | candidate | `cand:modern:27dc8e07a686214c` | `r27-final-20261123/E2-C/work/sdk-C-r9-hp2yzwm2/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r27 | container | `local_fs:run_container:b28792b5ac760f51` | `r27-runs` | container path exists | PASS |
| r27-bench | experiment | `exp:modern:7140f75c542ada81` | `r27-family/bench_results.json` | source exists | PASS |
| r27-bench | experiment | `exp:modern:bf7c5ffaac11dc27` | `r27-screening/results.json` | source exists | PASS |
| r27-bench | container | `local_fs:run_container:ddbaec15e3c3835f` | `r27-family` | container path exists | PASS |
| r28 | experiment | `exp:modern:e383fd7e24bad614` | `r28-b/CB1-B` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r28 | experiment | `exp:modern:1c088d35714c957f` | `r28-final-20261124/A` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r28 | experiment | `exp:modern:07b580213b69e5ec` | `r28-preflight/regression/E1h-C` | rounds.jsonl rows=10 vs extra.rounds_present=10 | PASS |
| r28 | step | `step:modern:190445354bcd758c` | `r28-b/CB1-B/rounds.jsonl` | step source exists | PASS |
| r28 | step | `step:modern:7c6d95af2746e930` | `r28-final-20261124/A/rounds.jsonl` | step source exists | PASS |
| r28 | step | `step:modern:7ee37e31ff4be016` | `r28-preflight/regression/E1h-C/host-state/round-10/C-r10` | step source exists | PASS |
| r28 | candidate | `cand:modern:fb390195b828c7e1` | `r28-b/CB1-B/artifacts/r25-CB1-B-candidate-r01/checkpoint.npz` | artifact sha match=True | PASS |
| r28 | candidate | `cand:modern:4bda8378fef8d7bc` | `r28-c/smoke-S1h/work/sdk-C-r6-20xa3xxi/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r28 | candidate | `cand:modern:765d799dbd5269a8` | `r28-preflight/regression/E1h-C/work/sdk-C-r9-oo4907tz/candidate/checkpoint.npz` | artifact sha match=True | PASS |
| r28 | container | `local_fs:run_container:1ca9ecaf503749a5` | `r28-b` | container path exists | PASS |
| r28-eff | container | `local_fs:run_container:1098b997fc9ab18f` | `r28-efficiency-20261123` | container path exists | PASS |
| r29 | experiment | `exp:modern:6a3c8265177dd0d9` | `r29-a-on-demand-20261124/fixed` | round dirs=10 vs extra.rounds_total=10 | PASS |
| r29 | experiment | `exp:modern:ea98465a7aa8e8f7` | `r29-c-epoch-paired-20261124/anchor-r01` | source exists | PASS |
| r29 | experiment | `exp:modern:742cce86e3742143` | `r29-c-epoch-paired-20261124/r10-ep5` | source exists | PASS |
| r29 | step | `step:modern:0838997299f753c6` | `r29-a-on-demand-20261124/fixed/round-01/round-summary.json` | step source exists | PASS |
| r29 | step | `step:modern:3792350417af5b66` | `r29-c-on-demand-20261124/round-07/round-summary.json` | step source exists | PASS |
| r29 | step | `step:modern:ebeccc97ab0e6d7e` | `r29-c-epoch-paired-20261124/r10-ep5/state/C-r10/training.json` | step source exists | PASS |
| r29 | candidate | `cand:modern:887053429df990ab` | `r29-a-on-demand-20261124/fixed/round-01/round-summary.json` | candidate source exists (artifact bytes not declared) | PASS |
| r29 | candidate | `cand:modern:d2e82141ee1779b8` | `r29-b-on-demand-20261124/on-demand-verified/round-08/round-summary.json` | candidate source exists (artifact bytes not declared) | PASS |
| r29 | candidate | `cand:modern:b5357efa5a738b51` | `r29-c-epoch-paired-20261124/r10-ep5/result.json` | candidate source exists (artifact bytes not declared) | PASS |
| r29 | container | `local_fs:run_container:32375c44039cef82` | `r29-a-on-demand-20261124` | container path exists | PASS |
| r30 | experiment | `exp:modern:0b5992188ae9e7a6` | `r30-on-demand-20261124/A-off` | round dirs=10 vs extra.rounds_total=10 | PASS |
| r30 | experiment | `exp:modern:564f66f46a857b62` | `r30-on-demand-20261124/B-on` | round dirs=10 vs extra.rounds_total=10 | PASS |
| r30 | experiment | `exp:modern:7cff91ca1a58d2cf` | `r30-on-demand-20261124/C-on` | round dirs=10 vs extra.rounds_total=10 | PASS |
| r30 | step | `step:modern:915ffedd912cb220` | `r30-on-demand-20261124/A-off/round-01/round-summary.json` | step source exists | PASS |
| r30 | step | `step:modern:f07a21f46d8bdfae` | `r30-on-demand-20261124/B-on/round-01/round-summary.json` | step source exists | PASS |
| r30 | step | `step:modern:25b45ef0b8df6b80` | `r30-on-demand-20261124/C-on/round-10/round-summary.json` | step source exists | PASS |
| r30 | candidate | `cand:modern:4d4deac522909aa0` | `r30-on-demand-20261124/A-off/round-01/round-summary.json` | candidate source exists (artifact bytes not declared) | PASS |
| r30 | candidate | `cand:modern:e193c7510923fe1f` | `r30-on-demand-20261124/B-on/round-01/round-summary.json` | candidate source exists (artifact bytes not declared) | PASS |
| r30 | candidate | `cand:modern:941044f3adae9148` | `r30-on-demand-20261124/C-on/round-10/round-summary.json` | candidate source exists (artifact bytes not declared) | PASS |
| r30 | container | `local_fs:run_container:e4e96882d1279bf1` | `r30-on-demand-20261124` | container path exists | PASS |
| r31-p12 | experiment | `exp:modern:aa7707617bf3b076` | `r31-p12-format-check/round-05-format-check/G2-off-2048-compact` | source exists | PASS |
| r31-p12 | experiment | `exp:modern:63bebbc83e288c57` | `r31-p12-r02-check/round-02-feedback-replay/G2-off-2048-compact` | source exists | PASS |
| r31-p12 | experiment | `exp:modern:ae17ff43c45e12bc` | `r31-p12-states/round-05-paired/G2-off-2048-compact` | source exists | PASS |
| r31-p12 | step | `step:modern:03345d507e80f0c5` | `r31-p12-format-check/round-05-format-check/G2-off-2048-compact/round-05.json` | step source exists | PASS |
| r31-p12 | step | `step:modern:23f5c428352a7377` | `r31-p12-r02-check/round-02-feedback-replay/G2-off-2048-compact/round-02.json` | step source exists | PASS |
| r31-p12 | step | `step:modern:29c3f0988ec16d99` | `r31-p12-states/round-05-paired/G2-off-2048-compact/round-05.json` | step source exists | PASS |
| r31-p12 | candidate | `cand:modern:04cf9a88d2f3c957` | `r31-p12-format-check/round-05-format-check/G2-off-2048-compact/work/sdk-A-r5-x6dfpjy` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p12 | candidate | `cand:modern:508b6097f7503913` | `r31-p12-r02-check/round-02-feedback-replay/G2-off-2048-compact/work/sdk-A-r2-4wdbhqf` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p12 | candidate | `cand:modern:25c772dcd6ec574e` | `r31-p12-states/round-05-paired/G2-off-2048-compact/round-05.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p12 | container | `local_fs:run_container:c7d78e47945c3987` | `r31-p12-format-check/round-05-format-check/G2-off-2048-compact` | container path exists | PASS |
| r31-p2 | experiment | `exp:modern:10d46d807a6ab3fe` | `r31-p2-acceptance/r05/G0` | source exists | PASS |
| r31-p2 | experiment | `exp:modern:4784782de4896ae1` | `r31-p2-final/r05/G1` | source exists | PASS |
| r31-p2 | experiment | `exp:modern:2f715730e501e435` | `r31-p2-trials/r09/r09/G3` | source exists | PASS |
| r31-p2 | step | `step:modern:337cd73503f38854` | `r31-p2-acceptance/r05/G0/round-05.json` | step source exists | PASS |
| r31-p2 | step | `step:modern:9dde9852bcdcb0c5` | `r31-p2-final/r05/G1/round-05.json` | step source exists | PASS |
| r31-p2 | step | `step:modern:940221522a448f9e` | `r31-p2-trials/r09/r09/G3/round-09.json` | step source exists | PASS |
| r31-p2 | candidate | `cand:modern:e9a7aee167133166` | `r31-p2-acceptance/r05/G0/round-05.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p2 | candidate | `cand:modern:a4c3c4b9c1e9cabc` | `r31-p2-final/r05/G0/round-05.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p2 | candidate | `cand:modern:eb0a58f051a07d33` | `r31-p2-trials/r09/r09/G3/round-09.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p2 | container | `local_fs:run_container:0f0b02ef0771cca2` | `r31-p2-acceptance/r05/G0` | container path exists | PASS |
| r31-p3 | experiment | `exp:modern:4974020d77958b3d` | `r31-p3/chain/G0` | source exists | PASS |
| r31-p3 | experiment | `exp:modern:a1d3db4d3ca529c1` | `r31-p3/matched/r05/H1` | source exists | PASS |
| r31-p3 | experiment | `exp:modern:b6124cc7d9f618cc` | `r31-p3/reliability/r06/H3` | source exists | PASS |
| r31-p3 | step | `step:modern:c93812bcb3ca9df4` | `r31-p3/chain/G0/round-01.json` | step source exists | PASS |
| r31-p3 | step | `step:modern:3cc9484d1716ccf1` | `r31-p3/chain/R2rules/round-01.json` | step source exists | PASS |
| r31-p3 | step | `step:modern:71ae9097e65441f1` | `r31-p3/reliability/r06/H3/round-06.json` | step source exists | PASS |
| r31-p3 | candidate | `cand:modern:20eb2fb6f413efea` | `r31-p3/matched/r02/G0/round-02.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p3 | candidate | `cand:modern:aa2339afb229bea7` | `r31-p3/matched/r05/H3-old/case-05/work-1/sdk-A-r5-o2v9lv9j/candidate-1.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p3 | candidate | `cand:modern:199d9ae709374ab2` | `r31-p3/reliability/r06/H3/case-06/work-1/sdk-A-r6-hupfgnm1/candidate-1.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p3 | container | `local_fs:run_container:d42c787145267f82` | `r31-p3/chain/G0` | container path exists | PASS |
| r31-p4 | experiment | `exp:modern:7e1f5be754d97979` | `r31-p4/chain/B/G0` | source exists | PASS |
| r31-p4 | experiment | `exp:modern:dc7100deb66fd54c` | `r31-p4/matched/C/r01/H1-noQwen` | source sha=5721f16b2d7d120a vs extra=5721f16b2d7d120aexperiment|raw promoted | PASS |
| r31-p4 | experiment | `exp:modern:bff60a58c6f38af1` | `r31-p4/compat-verified/C` | source sha=9e66dedcd2238590 vs extra=9e66dedcd2238590experiment|raw promoted | PASS |
| r31-p4 | step | `step:modern:5ed14f282eca224f` | `r31-p4/chain/B/G0/round-01.json` | step source exists | PASS |
| r31-p4 | step | `step:modern:4ee9c79c17356c19` | `r31-p4/matched/B/r01/H1-noQwen/round-01.json` | step source exists | PASS |
| r31-p4 | step | `step:modern:d4cfc16476198c76` | `r31-p4/compat-verified/C/round-01.json` | step source exists | PASS |
| r31-p4 | candidate | `cand:modern:7c2b6ae72eb66621` | `r31-p4/matched/B/r01/G1/case-01/work-1/sdk-B-r1-en8oez_i/candidate-1.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p4 | candidate | `cand:modern:838b11baff4555b9` | `r31-p4/matched/C/r04/H1/case-04/work-1/sdk-C-r4-tpyb06j3/candidate-2.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p4 | candidate | `cand:modern:3e5d65a242dd2b7a` | `r31-p4/compat-verified/C/case-01/work-1/sdk-C-r1-br32usha/candidate-1.json` | candidate source exists (artifact bytes not declared) | PASS |
| r31-p4 | container | `local_fs:run_container:97bceefa25fa7933` | `r31-p4/chain/B/G0` | container path exists | PASS |

## 5. 缺失与不可恢复

`missing_assets.jsonl` 共 5 条。按原因：{"never_saved": 5}

- `r25-analysis/A/_tmp/projections/` — reason=never_saved; impact=declared working directory exists but contains no files (analysis outputs not persisted)
- `r25-analysis/C/proj/round-01/` — reason=never_saved; impact=declared working directory exists but contains no files (analysis outputs not persisted)
- `r25-analysis/lead/` — reason=never_saved; impact=declared working directory exists but contains no files (analysis outputs not persisted)
- `r27-screening/work/` — reason=never_saved; impact=declared working directory exists but contains no files (analysis outputs not persisted)
- `r29-b-on-demand-20261124/on-demand/round-05..round-10` — reason=never_saved; impact=chain ended after 4 rounds; remaining rounds were not produced (a verified re-run exists separately)

## 6. 关系完整性与自检

- 孤儿 step（experiment_uid 无法解析到 experiments.jsonl）：**0** / 6847
- 孤儿 candidate：**0** / 2177
- 孤儿 lineage（两端均无法解析且未标注外部父状态）：**0** / 1026（其中 step 级状态继承 1011 条已按 `steps.jsonl` 的 step_uid 解析）
- experiment_uid 非字符串的 step/candidate：0 / 0
- 重复 record_id：{"containers": 0, "experiments": 0, "steps": 0, "candidates": 0, "lineage": 0, "missing": 0}

### selfcheck.json

```json
{
 "ok": true,
 "issues": [],
 "files": {
  "containers": {
   "rows": 329,
   "dup_record_id": 0,
   "bad_kind": 0,
   "missing_fields": {},
   "empty_source_refs": 0
  },
  "experiments": {
   "rows": 301,
   "dup_record_id": 0,
   "bad_kind": 0,
   "missing_fields": {},
   "empty_source_refs": 0
  },
  "steps": {
   "rows": 6847,
   "dup_record_id": 0,
   "bad_kind": 0,
   "missing_fields": {},
   "empty_source_refs": 0
  },
  "candidates": {
   "rows": 2177,
   "dup_record_id": 0,
   "bad_kind": 0,
   "missing_fields": {},
   "empty_source_refs": 0
  },
  "lineage": {
   "rows": 1026,
   "dup_record_id": 0,
   "bad_kind": 0,
   "missing_fields": {},
   "empty_source_refs": 0
  },
  "missing": {
   "rows": 5,
   "dup_record_id": 0,
   "bad_kind": 0,
   "missing_fields": {},
   "empty_source_refs": 0
  }
 },
 "relationship_integrity": {
  "experiments": 301,
  "steps_total": 6847,
  "candidates_total": 2177,
  "lineage_total": 1026,
  "orphan_steps": 0,
  "orphan_candidates": 0,
  "orphan_lineage": 0,
  "non_string_experiment_uid_steps": 0,
  "non_string_experiment_uid_candidates": 0,
  "non_string_lineage_uid": 0,
  "step_level_lineage_resolved": 1011,
  "orphan_step_examples": [],
  "orphan_candidate_examples": [],
  "ok": true,
  "checked_at": "2026-11-24T15:23:07+08:00"
 },
 "checked_at": "2026-11-24T15:23:07+08:00"
}
```

## 7. 口径与局限

- `scope=A_SIMULATED`（A 包本地模拟），`protocol=R20_high_utilization`（frozen-config `locked_terminal=NEVER_OPEN`，终测从未打开，`terminal_rows_scored=0`）。R19/pre-R20 数据不在本族范围。
- 指标单位：A=分类（macro_f1/accuracy/precision/recall）、B=分钟（RMSE/MAE/severe_overestimate_rate）、C=循环（RMSE/MAE/severe_overestimate_rate，另有 NASA score）。
- R25–R28 的 `rounds.jsonl` 内含 mojibake 中文（GBK 文本被按 latin-1 写入），提取时按 UTF-8 读取并以 `errors=replace` 容忍；hypothesis/reason 文本可能存在替换字符，未做二次编码修复（避免伪造）。
- 部分 R31 族的 run 目录同时存在 `round-NN.json` 与 `case-*/work-*/sdk-*`，本提取把 run 目录作为单轮实验单位、其内 `candidate-*.json` 作为候选；若后续需要 sdk work-dir 级 experiment，可用 `extra.unit` 与 `source_refs` 再聚合，无需重跑原始目录。
- 未读取任何 npz 训练权重内容，仅做 sha256 与路径引用（不打开锁定终测/不动原始产物）。
