# 智训引擎 R11 · SDK 1.0.2 适配版

本源码对应 zhixun-r11-sdk:1.0.2。platform_sdk/ 是比赛宿主协议适配层，r11/ 是基底镜像的冻结构建上下文。实际参赛入口在 platform_sdk/contest_submission.py。

## 复现

已有经过校验的 R11 原镜像归档时，先运行 docker load -i <R11 原镜像.tar>，并确认标签 zhixun-r11-delivery:local。r11/ 保存基底源码。直接复用冻结镜像时无需重新构建基底。比赛数据、模型制品和 R11 固定资源未纳入此 Git 版本。进入 platform_sdk/ 后执行：

```powershell
docker build --network none --provenance=false --sbom=false --platform linux/amd64 -t zhixun-r11-sdk:1.0.2 .
docker run --rm --network none --read-only zhixun-r11-sdk:1.0.2 describe
python offline_smoke.py --baseline '<官方三个基线包的父目录>' --output '<新的本地结果.json>'
docker save --platform linux/amd64 -o harness-sdk-1.0.2.tar zhixun-r11-sdk:1.0.2
```

离线宿主自测使用三份官方公开训练包和本地模型响应替身。正式运行时，平台从 stdin 提供 start/回执，挂载 /data、/previous、/state 和 /model。/workspace 是训练的可写目录。API Key 只在平台提交页面配置。

## 实现范围

对每个数据集，本版按宿主提供的真实父摘要加载 checkpoint.npz，保持其归一化和 Adam 状态，使用官方 baseline 的 CPU 训练代码继续 1 epoch。候选由平台测量，公开验证配对守卫和训练师建议共同决定保留父模型或晋升。模型经宿主 Gateway 调用，结论引用返回的调用号。历史与真实训练报告按轮保存。

SDK 原包为 contest-harness-sdk-1.0.2.tar.gz，SHA-256 c676c8beeef69cece9cbec5a633d05dbb9832eb22b6f761913f2315bd1f85133。platform_sdk/baselines/ 源自官方 cpu-b-rul-20261110-v1 归档中的公共 CPU baseline 实现与三任务配置。原始数据和私有访问凭据不随本源码。

本次适配的本地测试只证明协议与真实 CPU 续训链，正式评分以平台回执为准。
