# Nested auxiliary models (platform_sdk/aux)

Auxiliary model slot for the formal `predict` entry. **Never replaces the main
checkpoint**: every round's main model must be a real continuation of the
platform parent (`baselines.train.train_run(resume=parent)`), and an auxiliary
may only post-process its output.

Policy basis: organiser clarification **ORG-20261120** (recorded in
`repro/engine/C_online_legal.json`).

## Release defaults (R18 P4)

| Switch | Default | Meaning |
|---|---|---|
| `CONTEST_AUX_MODE` | **`off`** | aux slot disabled; `auto` exists only for the conditional online path |
| `CONTEST_AUX_DIR` | `/app/aux` | read-only aux directory inside the image |
| `CONTEST_B_TEMPER` | `0.995` | B checkpoint-native affine calibration; `off`/`0` disables it (adds `metadata.predict_calibration`) |

Every auxiliary failure (missing manifest, SHA mismatch, bad shape/finite value,
unknown mode) returns the plain MLP prediction plus a reason code; `predict`
never raises because of this slot.

## Dataset status after the leakage correction

| Dataset | Status | Notes |
|---|---|---|
| C 发动机 | **CONDITIONAL / NOT_DEPLOYED_DEFAULT** | The repro `cand_E3p_aux.npz` is the **final-round refit** aux (fit on init_fit + all 12 released events). Freezing it into the image would leak later-event labels (Lead marked `R_aux`/`R_aux_1ep` LEAKED; 49.34 retracted). Legal path = per-round online refit on the round's own FIT pool (+3.7 s/round, 300 MB peak) and a verified host channel carrying the aux to predict — both unverified → not shipped. **No C artifact is copied into the image.** |
| A 气体 | **CONDITIONAL / NOT_DEPLOYED_DEFAULT** | Only an aux trained on the official public train 445 rows is discussable (batch2 projection +0.016 / gas_risk PASS; forward event domain 0.326 worse than static 0.4203). No portable npz delivered in the window → interface + synthetic test only. |
| B 轴承 | **checkpoint calibration DEPLOYED_DEFAULT** | `predict_calibration {scale: 0.995, offset: 0.0}` attached to the parent-continued candidate; forward evidence 322.446 vs static 322.8259 (−0.38, 1 promotion). C1 guarded block scale stays default-off/conditional. |

## Interfaces

- C: `manifest.artifacts.C.format = r18.c-aux-histgb-residual/1.0`; 24-dim raw
  (sensors 21 + settings 3) → 27 condition features + `mlp/100` → HistGB
  residual clipped to ±15 cycles; `pred = max(0, mlp + corr)`.
- A: `r18.a-aux-histgb-classifier/1.0`; multiclass tree ensemble, softmax,
  `p_fused = (1-w)·p_mlp + w·p_aux` with `w` from `meta_json.fusion_weight`.

`platform_sdk/aux/` contains only `manifest.json` + this README by default. A
conditional deployment may mount a directory with `manifest.json` and an
enabled artifact at `CONTEST_AUX_DIR`; the loader validates size/SHA-256, tree
array shapes and finite values before use.

## Windows note

`AUX` is a reserved DOS device name; PowerShell may treat
`...\platform_sdk\aux` as a device path. Use a trailing separator or a file path
(`...\platform_sdk\aux\manifest.json`); Python, .NET and `docker build` work.

## Verification

```powershell
python -m pytest tests/unit/test_aux_models.py -q
```
