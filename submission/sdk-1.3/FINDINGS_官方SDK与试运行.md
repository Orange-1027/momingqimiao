# 官方 SDK 与第一次试运行：我们真正要改什么

## 1. SDK 协议（已确认）

官方 SDK 1.0.2 / `contest.harness.workspace.v2`：

```text
/app/harness.py describe
/app/harness.py train
/app/harness.py predict
```

- `train(rnd)` 每轮必须 `rnd.model()` 至少一次；
- `finish()` 可保留 parent，也可选本轮候选；
- `predict(sample, model_dir)` 是**逐行样本**，没有 batch、没有逐段标签、没有发动机 id；
- 父模型在 `/previous`，选中产物在 `/model`；
- 镜像必须 ≤2GB，4C8G，无 GPU；
- 上传必须是 `docker save` 的 tar，不是源码 ZIP。

## 2. 同学试运行的关键数据

隐藏测试：

| 任务 | 隐藏指标 | 公开 baseline |
|---|---:|---:|
| A | Accuracy 0.4959 / Macro-F1 0.4068 | Acc 0.8786 / Macro 0.7140 |
| B | MAE 518.72 / RMSE 720.07 | RMSE 681.16 |
| C | MAE 41.29 / RMSE 56.23 | RMSE 52.87 |

- 公开验证上候选略好，但 hidden 明显更差；
- 同学 10 轮全部保留 parent，隐藏成绩就是 baseline；
- 他们的“训练师回复无法解析为允许动作”说明 **Qwen 解析不能作为门控唯一依据**。

## 3. 之前本地系统的致命不兼容

| 模块 | 本地做法 | 官方 SDK 是否可用 |
|---|---|---|
| B 506 | 每根轴承逐段标签校准 | ❌ hidden 没有逐段标签 |
| C 41.56 | 50 周期窗口 + 发动机历史 | ❌ predict 只有单样本 inputs |
| A 0.8123 | class3 输出适配器 | ✅ 逐样本可用 |
| B/C 模型 | 官方 parent 单样本 MLP | ✅ 可用 |

**所以正式 SDK 不能报 B 506 / C 41.56。** 这是 public validation 的研究结果，不是 hidden 成绩。

## 4. 当前正式 SDK 镜像

- 镜像：`zhixun-sdk:1.3`
- 大小：**291MB**
- 协议：`contest.harness.workspace.v2`
- `describe` 已通过；
- A/B/C `predict` 已用真实 checkpoint 逐样本测过；
- `train` 每轮从 parent 训练小候选，public validation 改善才选择：
  - A：2 epoch，0.7997→0.8037
  - B：log-target 12 epoch，681.16→658.54
  - C：1 epoch，52.87→52.31

上传文件：

```text
sdk_system/harness.tar  （68.4MB，docker save）
```

## 5. 为什么不能直接把 B 506 / C 41.56 搬进 SDK

- hidden 与 public 的分布差很大；
- B 506 依赖每根轴承的逐段标签，SDK predict 没有；
- C 41.56 依赖 50 周期窗口和发动机历史，SDK predict 只有单样本；
- 所以 SDK 版 B 是 log-target 单样本模型，C 是单样本 MLP；A 才保留 specialist。
- 10 轮里最怕的是把好的 parent 换成坏候选，所以 public 改善只是候选条件，不是 hidden 保证。

## 6. 下一步

1. 用官方 SDK 真正跑一次试运行，拿 hidden 结果；
2. 如果 A specialist 在 hidden 有增益，保留；
3. 如果 B log-target 在 hidden 变差，下一轮恢复 parent；
4. C 的序列模型要改成**逐样本特征**版本，否则不能进官方 predict；
5. 不要再把 B 506 / C 41.56 当正式 hidden 成绩。
