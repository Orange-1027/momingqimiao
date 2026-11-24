# R28 official-trial delivery manual (image + TAR)

This directory contains the R28 official-platform trial delivery prepared on top
of the accepted R28 system (`git 535f750`, tag `r28-accepted`).  The admission
report is [`docs/r28-trial-admission.md`](../docs/r28-trial-admission.md); the
machine-readable records are `deploy/r28-candidate-build.json` and
`deploy/r28-docker-acceptance.json`.

## What to upload

| field | value |
|---|---|
| file | `outputs/deliveries/r28-trial-20261123/harness-r28-trial-candidate.tar` |
| bytes | **136,129,024** (129.8 MiB) |
| sha256 | **`92eb6c1514bde32df684ca0e2f803196af87e2cefb66eb4253fba1fd35cfc92a`** |
| format | Docker/containerd OCI image archive (`docker save`; `index.json` + `blobs/sha256/...`) |
| image tag / ID | `zhixun-r28-sdk:trial-candidate` / `sha256:9eb3a032fb2eec1b62fa62ec06fa15b04f53e961030c2780787f916484fa6c28` |
| git (algorithm baseline) | `535f750` / tag `r28-accepted` (R28 A_SIMULATED PASS) |
| git (delivery) | 交付提交见标签 **`r28-trial-delivery`**（含 `0be40a3` 交付修复、`e953bf4` 验收记录与文档提交）；工作区预期只剩 `platform_sdk/delivery-identity.json` 未提交（R27 起的自引用清单约定） |
| delivery identity | `--check` OK / drift 0；验收时重渲染清单 sha256 = `8422a7c68cc406c6f0e1e437ff0cb47c1cfaaac79f775803f5ed1adb50b1fd7e`（HEAD=`3c55b94`），该清单被 `.dockerignore` 排除，不影响镜像/TAR 身份 |

This is a Docker image archive, **not** a source archive.  The platform
"Harness image / 镜像" field of the second official trial used exactly this kind
of file (`harness-sdk-1.0.4.tar`, 72,218,112 B, sha256 `ddea6b23...` for the
2026-11-18 trial); the R28 file follows the same convention.

## Local verification (before upload)

```powershell
cd D:\zhixun-engine
docker load -i outputs\deliveries\r28-trial-20261123\harness-r28-trial-candidate.tar
docker image inspect zhixun-r28-sdk:trial-candidate --format "{{.Id}}"
docker run --rm --network none zhixun-r28-sdk:trial-candidate describe
# expected: {"protocol":"contest.harness.workspace.v2","model_access":"host_gateway_rpc","sdk":"contest_harness","sdk_version":"1.0.4","tasks":["classification","regression"]}
python deploy\run_r28_acceptance.py   # PASS + archive/image/evidence aggregation
```

## What the image contains

- Official runtime: `python 3.11.18`, `numpy 1.26.4`, official
  `contest_harness 1.0.4` installed in `/opt/official` (from the official trial2
  image `sha256:2a877a24...`); final image assembled from
  `python:3.11-slim` (`sha256:07d48240...`) so trial2 release env vars are not
  inherited.
- R28 Harness runtime in `/app` (28 files, hash-pinned in the build record):
  `contest_submission.py`, `r27_aux.py`, `aux_family.py`, `numpy_family.py`,
  `r28_bearing_family.py`, `r25_strategy.py`, `r25-risk.json`, `baselines/**`,
  `aux/**`, plus the official SDK `harness.py` entry from 1.0.4.
- scikit-learn runtime stack in the official env: sklearn 1.5.2, scipy 1.17.1,
  joblib 1.6.0, cloudpickle 3.1.2, threadpoolctl 3.8.0 (needed by the C nested
  HGB family; the official env ships NumPy only).
- Delivered defaults (no `CONTEST_R27_*` env): A `off`; B `fixed` +
  `mlp_sqrt_ens3` from round 5 (raw blend); C `fixed` + `hgb` sqrt-target from
  round 1 (sqrt blend).  Production training policy `CONTEST_R25_MODE=fixed`;
  `CONTEST_TRIAL2=1`, `CONTEST_GAS_HISTORY=off`, `CONTEST_AUX_MODE=off`.
- `USER 65534`, entry `python3 /app/harness.py describe|train|predict`, no
  credentials, no host absolute paths, no bytecode caches.

## What the platform run should do

Run the trial as a **Harness/image trial** (`describe` → 10 training rounds per
dataset with platform scoring) — not a formal submission/evaluation.  Do not
submit a source ZIP.  No official attempt is consumed by this repository; the
R28 acceptance (`A_SIMULATED`) remains the local reference result:
A macro-F1 0.963866, B full-length RMSE 615.9101 (−3.25% vs R27), C RMSE
47.1582 (−7.48% vs R27).

## Residual risks

The platform currently documents separate resource limits for full trials and
formal evaluation. Full trials use the 16-core pool first, then the 8-core pool.
Formal evaluation uses 2 CPU cores and 4 GiB of memory. See the [SDK integration
guide](../platform_sdk/README.md) for per-Pod quotas and the
`MODEL_CALL_REQUIRED` failure workflow. Actual allocations, wall-clock limits,
hidden scores and platform-side fields (Q02/Q07/Q08/Q09) are outside local verification.
In the local 2-core / 4 GiB check, measured workload peaks were 493 MiB for C
round-10 continuation, 161 MiB for C HGB training and ≤107 MiB for per-row
prediction. The predict timing in
`deploy/r28-docker-envelope*.json`-style records is a *batch* figure for the
envelope probe; the platform contract is per-row streaming and the independent
audit measured ≈0.87 ms/row (≈25 s for all 28,752 C rows) in the 2C/4GiB
container.  PyTRiO is platform-injected; the preflight used offline stubs only.
Cosmetic: the image carries no OCI provenance LABELs (the trial2 precedent had
optional `org.zhixun.*` labels); this does not affect identity, which is pinned
by the image ID, /app hashes, build record and TAR sha256.
