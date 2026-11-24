# 智训引擎团队研发入门

默认分支 `main` 用于稳定交付，`develop` 用于团队集成。队长、轴承和发动机分别使用 `research/captain`、`research/bearing`、`research/engine`，个人 PR 的目标为 `develop`。方向可重叠，同父配对和交叉复现请先登记目的及条件。

## 领取材料

| 材料 | 用途 |
| --- | --- |
| 私有 GitHub 仓库访问权限 | 克隆源码、同步代码、提交 PR。离线可用 Git bundle。 |
| 文件清单、方法知识库、对应队友提示词 | 核对散列、选择研究方向。 |
| 公开开发投影和基线工件 ZIP | 经队长核对比赛许可后，通过队内授权渠道提供。解压到同一个挂载根。 |
| Python 3.11 研究镜像 TAR | 可选。直接加载可复现 Linux 环境。 |
| Windows 交付示例 ZIP | 可选。用于演练接收、去重和审查。 |

将模型、数据、实验输出和权限凭据保留在 Git 工作树之外。镜像为研究镜像，正式比赛路径继续使用原冻结流程。

## 本地启动

Windows 需跳过历史目录 `platform_sdk/aux/` 的 NTFS 保留名。针对本仓库使用以下步骤。

```powershell
git clone --no-checkout --branch develop <仓库URL或源码bundle> zhixun-engine
cd zhixun-engine
git config core.protectNTFS false
@('/*','!/platform_sdk/aux/') | git sparse-checkout set --no-cone --stdin
git checkout develop
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r r32-team/requirements.lock
python -m pip check
```

Linux 使用普通 clone 和 `python3.11 -m venv .venv`。已实测 Windows 3.11.9 和 Linux Docker 3.11.18。容器可用 `docker load -i R32-team-py311-image.tar` 加载。裸 WSL Python 3.11 尚待复验。

已有克隆先运行 `git fetch origin --prune`。若当前检出的还是旧个人分支且有本地提交，可在该分支运行 `git branch -m research/bearing`，再运行 `git branch --set-upstream-to=origin/research/bearing`；C 和队长分别用 `research/engine` 和 `research/captain`。

## 先跑一组真实配对

启动挂载包含 `history/`、`r30/`、`knowledge.sqlite`。用本机路径替换示例中的占位符。B 的示范状态为 R8，C 为 R7，A 为 R6。

```text
python r32-p3/preflight.py --task B --event 8 --historical <mount>/history --r30 <mount>/r30
python r32-p3/runner.py --author bearing --task B --event 8 --arm rule --design r32-team/design.json --historical <mount>/history --r30 <mount>/r30 --runs <my-runs>
python r32-p3/runner.py --author bearing --task B --event 8 --arm expert --design r32-team/design.json --historical <mount>/history --r30 <mount>/r30 --runs <my-runs>
```

在拟合前把诊断、假设、方案、风险和停止条件提交到个人分支。对照固定 R20 授权 FIT、验证投影、父检查点和预算。保留失败及门控后的实际在役指标。锁定终测保持隔离，使用研究环境。

## 每批交付

```text
python r32-team/batch.py export <batch.zip> <my-runs> --report <summary.md> --swanlab <links.json>
python r32-team/batch.py receive <batch.zip> <team-intake> <mount>/knowledge.sqlite
```

报告和 SwanLab 参数可选。独立的工件交接先核对许可及 SHA-256。代码通过 PR 合入共享分支，实验 ZIP 单独接收。接收端生成 `review-queue/`，由队长复核来源隔离、证据、风险和预算后决定研究用途。详见 [实验记录协议](../r32-p3/README.md)。
