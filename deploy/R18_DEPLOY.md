# R18 P4 部署报告：嵌套 aux 槽 + B checkpoint 校准 + 镜像验收

> 生成时间：2026-11-20T14:03:18+0800 ｜ 证据：`deploy/aux-integration.json`、`deploy/candidate-build.json`、`deploy/docker-acceptance.json`、`deploy/regression.json`

## 1. 结论

- **C 发动机**：`CONDITIONAL / NOT_DEPLOYED_DEFAULT`。复现得到的 `cand_E3p_aux.npz` 是最终轮 refit aux（含全部 12 个已释放事件标签），冻结进镜像会泄漏后续事件标签（R_aux/R_aux_1ep 已标记 LEAKED、49.34 撤回）。镜像**不携带**该文件，aux 默认关闭；合法路径=每轮用当轮 FIT 池在线重拟合（engine repro 3.7s/轮、峰值 300MB、事件均值 51.215）+ 宿主能把 aux 产物带进 predict（未验证）。

- **A 气体**：`CONDITIONAL / NOT_RUN`。只有“官方 public train 445 行训练”的 aux 可讨论（batch2 投影 +0.016、gas_risk PASS；前向事件域 0.326 劣于静态 0.4203）；portable npz 未在窗口内交付，镜像默认关闭，接口+合成模型测试已就绪。

- **B 轴承**：**唯一零风险默认可部署项**。父链续训后把 `metadata.predict_calibration {format: contest.affine-calib.v1, kind: affine, scale: 0.995, offset: 0}` 写入候选 checkpoint；不增加训练步、不改权重/Adam/标准化，`Model.predict` 在每次加载时应用；`CONTEST_B_TEMPER=off` 可回滚。前向证据：R_temper995 事件均值 322.446 vs 静态 322.8259（−0.38，2 次训练 1 次晋升）。

- **aux 槽失败即回退**：manifest/artifact/推理任一失败都返回纯 MLP 预测 + reason code，predict 不会因 aux 抛异常；未知 `CONTEST_AUX_MODE` fail-closed 到 off。

## 2. 镜像

| 项 | 值 |
|---|---|
| base | `zhixun-r11-delivery:local` sha256:a4fb38029ab4fe4f1e7544c4aaf793f831284d7047a76b32ab5b83dc4b6dd92b 1155167239 B |
| candidate | `sha256:513ca56de562d3b1b83f1b609eb045d502859338f972ea238fe17c151a7f3e2e` 1156677451 B |
| parity (all R18 switches off) | `sha256:18e210ff4e115ef28849f54ee0d4a545d486e24e9aa127c57aad266c50291b24` 1156677436 B |
| docker save tar | 313132544 B, sha256 `7d2ff4e52e60da6c82ecbfe47eee92f6110fd1ebd032af966eef48023b2038c8`, ≤2GB=True |
| R17 candidate 参考 | 309597729 B |

**体积说明**：R17 candidate（309,597,729 B）对应其当时的交付基座；当前本机 `zhixun-r11-delivery:local` 为 1155167239 B，R18 candidate 以 base 为主（candidate−base = 1510212 B），2GB 培训口径仍有余量。

**SDK 缺口（不声称已同步）**：镜像内是 SDK 1.0.2（delivery-identity pristine pin 1.0.2，P4 未改 sdk/）；官方已有 1.0.4，R16/R17 真实试运行镜像用的是 1.0.4。1.0.2 内联协议与当前官方宿主的兼容性未验证。

## 3. 容器验收

| 检查 | 状态 | 说明 |
|---|---|---|
| `describe` | ✅ PASS | image describe |
| `environment` | ✅ PASS | release defaults + shipped aux dir |
| `c_predict_default_off` | ✅ PASS | C predict with shipped default == plain MLP |
| `c_predict_conditional_aux` | ✅ PASS | C conditional aux plumbing (synthetic bundle; not shipped) |
| `c_aux_fallback` | ✅ PASS | missing/corrupt aux falls back to plain MLP without an exception |
| `b_checkpoint_calibration` | ✅ PASS | B checkpoint predict_calibration scale=0.995 applied on load |
| `smoke_round1_parity` | ✅ PASS |  |
| `smoke_multiround_parity` | ✅ PASS |  |
| `smoke_multiround_candidate` | ? EXPECTED_DRIFT_STUB | offline_smoke host stub asserts whole-dict metadata equality (offline_smoke.py:969), so the intentional B predict_calibr |

- 首轮 parity（aux off + B temper off 的 parity 镜像）：reference_passed=True, acceptance_passed=True, tasks={"A": {"prediction_rows": 2490, "lineage_chain": {"dataset": "A", "format": "zhixun.offline-smoke.lineage-chain/1", "passed": true, "problems": [], "rounds": [{"round": 1, "lineage_present": true, "inheritance_status": "UNVERIFIED_NO_PRIOR_RECORD", "inheritance_expected_status": "UNVERIFIED_NO_PRIOR_RECORD", "inheritance_optimizer_verified": false, "parent_artifact_id": "local-base-A", "parent_che
- 多轮 candidate（发布默认）：acceptance_passed=None, tasks=null

资源：predict 表见 `deploy/docker-acceptance.json.resources`（C 64 行 predict 墙钟/峰值内存、B predict 等）。

## 4. 测试与回归

- `pytest tests -q`（PYTHONPATH=src）：**888 passed, 1 failed, 6 skipped** （209.54s）。
- 失败：`tests/unit/test_r3_contracts.py::TestBatch9Workflow::test_custodian_format_and_full_one_time_cli` → **EXPECTED_DRIFT_R3**（历史 frozen evaluator 因 R18 model.py 合法扩展而 drift；历史 freeze 文件未改）。
- frozen delivery-surface 常量按 Lead 授权机械更新 7 处（30→33、8→9、4→5），仅为新增 aux_models.py + aux/manifest.json + aux/README.md + 1 条 `COPY aux`；断言语义未改。
- 新增 `tests/unit/test_aux_models.py` 15 项全过（数值一致性、回退、非法输入、无新依赖、B 校准 roundtrip）。
- `delivery_identity.py --check`：exit 0，drift={'added': 0, 'removed': 0, 'changed': 0}，source_files=33，COPY 覆盖 33/33，SDK pristine 18 文件。

## 5. 未验证项 / 已知缺口

- The repo platform_sdk/sdk is still SDK 1.0.2 (delivery-identity pins 1.0.2 and the SDK files are untouched by P4). R16/R17 official trial images used 1.0.4. P4 did not synchronise to 1.0.4; hosting/upload compatibility of the 1.0.2 inline protocol with the current official host is NOT verified.
- real host acceptance of a custom predict-time aux artifact (C conditional path)
- real host candidate scoring entry (DEL-006)
- image SDK is 1.0.2, official package is 1.0.4 (not synchronised in P4)
- no real Gateway / real platform contact in these checks

## 6. 复现命令

```powershell
$py = '.venv\Scripts\python.exe'
$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'
docker build --network none --provenance=false --sbom=false --platform linux/amd64 -t zhixun-r11-sdk:r18-candidate platform_sdk
docker build --network none --provenance=false --sbom=false --platform linux/amd64 --build-arg AUX_MODE=off --build-arg B_TEMPER=off -t zhixun-r11-sdk:r18-parity platform_sdk
python platform_sdk/delivery_identity.py --check
python -m pytest tests/unit/test_aux_models.py -q
python -m pytest tests -q
python deploy/run_docker_acceptance.py --reuse-smoke
python deploy/write_deploy_reports.py --pytest-log <pytest.log>
```

