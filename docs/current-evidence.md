# 当前交付事实与历史结论勘误

本页记录截至 2026-11-20 的可核查口径。运行仍以源码、配置和机器证据为准。

## 父 checkpoint、算法和数据

正式首轮从组委会提供的 baseline checkpoint 启动。后续轮由宿主挂载上一轮已确认的选中 checkpoint，续训须保留可验证的父链。按制品合同恢复权重、优化器状态、步数及预处理语义。训练算法、超参、损失、采样与回放策略可优化。结构变化须证明真实权重继承、制品及预测接口兼容。队内依据 11 月 20 日队长转述的赛事澄清，将赛前工业权重、嵌套辅助模型视作可有条件申报的资产，具体装包和宿主传递仍待确认。采用原结构做本地验收是当前工程选择。

气体、XJTU-SY 轴承和 NASA C-MAPSS 是队长确认的组委会 A 包。本地模拟标为 `A_SIMULATED`。按队内最新确认，正式 FIT 可使用本轮获准的 train 和所有已获准使用的历史数据。公开 validation 在当轮用于评分与选择，后续轮可转入训练。记录样本从评估转为训练的轮次，使用独立样本衡量后续模型的泛化。隐藏评测标签、未释放的未来标签及仅获本地研究资格的数据仍不进入正式拟合、校准或回放。现有 R2B 气体回放实现采用 `public_train_only`，覆盖历轮 train 投影。首次公开 445 行仅是气体第 1 轮口径。R2B 通过本地验证取得持久化实现证据，真实宿主的投影模式、state 上限、跨轮回传仍待核。

[规则核验报告](../outputs/experiments/r18-multimodel-autotrain/reports/04_官方checkpoint与赛前研究资产允许性核验.md) · [澄清后允许性矩阵](../outputs/experiments/r18-multimodel-autotrain/assets/permissibility.json)

## 成绩与证据等级

| 证据 | 气体 Macro-F1 | 轴承 RMSE（分钟） | 发动机 RMSE（循环） |
|---|---:|---:|---:|
| R18 本地生产训练与门控路径上的开发前向 | 0.6090 | 322.4460 | 53.0648 |
| 第二次官方试运行的隐藏评分 | 0.406823 | 720.065935 | 56.225925 |

R18 生产路径成绩来自本地开发前向。第二次官方试运行三任务最终均使用起始模型，26/30 轮出现证据引用校验回退；R18 没有官方回执。

历史气体 0.9720 是 batch9 事后研究留出，0.8437 是独立评价且乙醛召回门控失败。0.754392 是本地 M0 起点、六批等权；0.749755 是官方父起点、8,151 行池化；0.690382 是官方父加 R6 配方、六批开发回放。轴承 295.97 是域内整根等权 WRE，40 Hz 不适用；339.231810 是三次静态与两次冻结尺度组成的五事件混合值。发动机 44.403、49.277、50.396 分别属于回顾性整机外折、存在 FD003 负迁移的 Ridge 路线、依赖时序窗口的锚定路线。

发动机 49.34 使用最终轮 refit 辅助模型预测更早事件，因未来标签泄漏已撤回。单周期 E3p 合法轮内重拟合的 51.215 是本地条件性实验，镜像默认关闭 aux，宿主传递待验。Qwen R18 的真实网关记录为 6 次合法决策，未观察到超越强规则的额外预测收益。

[三任务同口径对照](../outputs/experiments/r18-multimodel-autotrain/reports/09_三任务同口径完整前向性能与资源对照.md) · [发动机报告](../outputs/experiments/r18-multimodel-autotrain/reports/07_发动机HistGB历史最佳与合法在线复现.md) · [Qwen 证据](../outputs/experiments/r18-multimodel-autotrain/qwen/qwen-r18-summary.json) · [第二次官方逐轮故障审计](../outputs/experiments/r16-trial2-root-cause/audit/01_第二次官方试运行逐轮故障审计.md)

## SDK、当前候选及验收入口

现役工程及 R18 本地候选使用 SDK **1.0.2**，本地官方包和第二次送测镜像已有 **1.0.4** 证据。SDK 1.0.2 对当前宿主的兼容性尚待平台复验。R18 candidate ID 前缀为 `513ca56de562`，parity 为 `18e210ff4e11`。候选默认 aux 关闭，B 校准系数 0.995；R11 P0、R16 和 R17 构建保留作历史参照。R18 既有全量回归是 888 通过、1 失败、6 跳过。默认 candidate 的多轮 smoke 未给出 PASS，parity 的通过范围另有记录。

R18 历史生成索引中第 11 项的容器验收、回归和交付身份应通过以下工程根路径查阅。原 manifest 自登记 SHA 与实测不同，原始记录保留。Git 已建立本地基线，交付清单中的 `unversioned_no_commits` 是 R18 制作时来源记录。现役清单覆盖 33 个 runtime 源、18 个原版 SDK 文件。

[候选构建](../deploy/candidate-build.json) · [容器验收](../deploy/docker-acceptance/docker-acceptance.json) · [回归](../deploy/regression.json) · [交付身份](../platform_sdk/delivery-identity.json)
