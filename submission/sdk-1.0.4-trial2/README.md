# 智训引擎第二次官方试运行源码

本目录保存与 `harness-sdk-1.0.4.tar` 一致的 29 个冻结构建文件，及文件校验清单。参赛镜像归档 SHA-256 为 `ddea6b2351d0c461b634414a7511edc9c817011ebadd0ebaea8b53c2362a84ba`，镜像 ID 为 `sha256:2a877a24e11557465d3145e9461510f8ee79a7dd56188fa55b073216aad8d32b`。

- `Dockerfile`、`sdk/`、`runtime/` 是原构建上下文。
- `runtime/harness.py` 是官方 SDK CLI，`runtime/contest_submission.py` 提供训练和预测入口。
- `runtime/baselines/` 提供 A/B/C 的训练、预测及配置。气体回放与风险策略分别由 `runtime/r3_history_guard.py`、`runtime/trial2_policy.py` 和 `runtime/trial2-gas-risk.json` 执行。
- `source-manifest.json` 记录 SDK、基底镜像、依赖和构建文件的 SHA-256。 `verify_sources.py` 校验文件内容与路径集合。

运行 `python verify_sources.py` 核验冻结文件。复现构建需要清单列出的已核验 Python 基底和 CPU 依赖镜像。确认镜像 ID 后在本目录运行 `docker build --network none --build-arg SDK_BASE=<核验后的依赖镜像标签> --build-arg PYTHON_BASE=<核验后的Python基础镜像标签> -t <目标标签> .`。镜像启动入口为 `python3 /app/harness.py describe|train|predict`，工业 checkpoint 和公开数据由平台挂载。SDK 官方包来自赛事平台。此目录仅含镜像构建输入和复现说明。

