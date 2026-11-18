# 官方 Harness SDK 镜像说明

版本：`contest_harness` 1.0.2，协议 `contest.harness.workspace.v2`。  
镜像：`zhixun-sdk:1.3`，291MB。

## 1. 构建

```powershell
cd sdk_system
docker build -t zhixun-sdk:1.3 .
docker run --rm zhixun-sdk:1.3 describe
```

`describe` 已验证输出：

```json
{"protocol":"contest.harness.workspace.v2","model_access":"host_gateway_rpc","sdk":"contest_harness","sdk_version":"1.0.2","tasks":["classification","regression"]}
```

## 2. 上传

按官方公告，必须上传 Docker save 归档，不是源码 ZIP：

```powershell
docker save -o harness.tar zhixun-sdk:1.3
```

然后上传 `harness.tar`（约 68MB）。

## 3. 当前策略

### train

每轮从平台 parent 出发，在 `/data/train.jsonl` 上训练一个小候选，`/data/validation.jsonl` 只做门控：

| 任务 | 更新 | 轮次内公开验证 |
|---|---|---:|
| A | parent + 2 epoch 小步；predict 端 class3 specialist | 0.7997→0.8037 |
| B | parent 权重 + `log1p(RUL)` 目标 12 epoch | 681.16→658.54 |
| C | parent + 1 epoch | 52.87→52.31 |

只有公开 validation 改善才 `submit_candidate` 并 `finish(selected_artifact_id=candidate)`，否则保留 parent。  
这样每一轮在**平台公开投影**上至少不倒退；hidden 无法保证。

### predict

- A：加载 selected checkpoint，应用 **class3 specialist**（rank + logistic，C=0.1，阈值 0.85）；
- B：加载 selected checkpoint；若 `target_transform=log1p`，`expm1` 还原 RUL；
- C：加载 selected checkpoint，直接输出循环数。

## 4. 已验证

- `describe`：通过；
- A/B/C predict：真实 checkpoint + 真实样本通过；
- 本地 fake-round train：A/B/C 都生成候选、计算 public 指标、选择候选；
- 镜像大小 **291MB**，≤2GB；
- 不包含 Key，不访问外部网络。

## 5. 风险

- 官方 hidden A 在同学试运行里只有 Macro-F1 0.407；class3 specialist 是逐样本适配，hidden 仍可能掉。
- B/C 的本地 506/41.56 依赖逐段标签/发动机序列，**官方 predict 不可用**；SDK 版 B 是 log-target 单样本，C 是单样本 MLP。
- 10 轮里 public 改善不保证 hidden；如果平台反馈 hidden 变差，应对策略是保留 parent，而不是硬选候选。

## 6. 下一步

1. 先上传 `harness.tar` 跑一次官方试运行；
2. 看 A specialist、B log-target 在 hidden 的真实效果；
3. 如果 B 候选 hidden 变差，下一轮把 B 恢复 parent；
4. C 的序列模型只有改成逐样本特征后才能进官方 predict。

