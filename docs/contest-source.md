# 比赛源码与研发验收

正式 ZIP 取指定 Git commit 的白名单路径，检查常见凭据特征、常规文件权限和 50,000,000 字节上限。保留训练、微调、SDK、漂移、评估代码、固定来源协议和依赖锁。R20 的 TSV 是用于复核释放范围与终测隔离的冻结成员清单。其只含成员、来源分区及释放信息。原始数据、权重、隐藏样本内容、历史派生样本、数据库、运行日志及模型研究镜像通过私有许可渠道独立管理。R32-P0 的归档审计可从历史标签或原工作区获取。

## 证据

- 公开投影使用 A R6、B R8、C R7。固定父模型从 SDK 回执的 `incumbent` 核对，实际在役取 `in_service`。以同状态比较，不能解释为独立泛化。
- 本地研究使用 Python 3.11。已验证 Windows 3.11.9、Linux Docker 3.11.18，并核对过冻结镜像 SDK 1.0.4。仓库内兼容 SDK 源码的声明版本为 1.0.2，交付 Dockerfile 复用冻结 SDK 镜像层。历史工件须从可信许可渠道取得，加载前复核 SHA-256。
- 队友若使用裸 WSL，先运行公开预检；Docker 可使用 [团队镜像配置](../r32-team/Dockerfile)。官方资源约束与无人干预测试入口见 [冻结验收](../deploy/R30_ON_DEMAND_DELIVERY.md)。
- 偏好和反事实在相同父、投影、预算和合法信息下比较；本地 run 与云端记录保留散列和时序。[专家试验记录](https://swanlab.cn/@zhixun-momingqimiao-2026/zhixun-engine/runs/gm9a5uqt/chart) · [团队复现记录](https://swanlab.cn/@zhixun-momingqimiao-2026/zhixun-engine/runs/0n49176s/chart)
