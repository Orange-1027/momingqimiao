# Deployment

R30 按需训练候选以本目录为入口：交付手册见 [R30_ON_DEMAND_DELIVERY.md](R30_ON_DEMAND_DELIVERY.md)，准入报告见 [docs/r30-on-demand-admission.md](../docs/r30-on-demand-admission.md)。构建/验收记录为 `r30-candidate-build.json`、`r30-acceptance.json`；交付物为 Docker 镜像 TAR（不是源码 TAR）。R28 交付手册 [R28_TRIAL_DELIVERY.md](R28_TRIAL_DELIVERY.md) 与其提速版 TAR 保留为回退层级。

R28 官方试运行交付以本目录为入口：交付手册见 [R28_TRIAL_DELIVERY.md](R28_TRIAL_DELIVERY.md)，准入报告见 [docs/r28-trial-admission.md](../docs/r28-trial-admission.md)。构建/验收记录为 `r28-candidate-build.json`、`r28-docker-acceptance.json`；交付物为 Docker 镜像 TAR（不是源码 TAR），上传路径与 SHA-256 见交付手册。

`deploy/delivery/` 保留第十一轮实际 Harness 三任务基座的构建入口。现役 R18 SDK 候选以该基座构建，当前候选和证据指针见[当前交付事实](../docs/current-evidence.md)。

- 构建与验收驱动：`scripts/round11_delivery.py`
- 镜像定义：`deploy/delivery/Dockerfile`
- 证据与资源测量：`outputs/experiments/d5r11/delivery/`

## 设计约束

1. 输入一律通过运行时挂载，不把本机 Windows 路径或数据写进镜像：
   `/baseline`（官方包，只读）、`/data`（原始数据根，只读）、`/out`（可写状态与实验输出）。
2. 镜像内含实际 Harness（`src/zhixun_engine` + `scripts` + `configs`）与官方包运行环境；
   Harness 用 `requirements.lock.txt` 的 main 环境口径（numpy 2.1.3），官方 baselines 用
   自带的 numpy 1.26.4 环境，二者隔离。
3. 运行期无外网（`--network none`），验收脚本在容器内再检查一次网络不可达、cgroup 限额
   （R11 本地验收条件为 4 CPU / 8 GiB）、只读挂载不可写、可写输出目录可用。官方宿主限额按实际轮次合同核验。
4. R11 基座通过构建脚本纳入清单所列的固定启动资源。运行输入、原始数据和宿主父产物按合同挂载。赛前工业权重与嵌套辅助件的条件性申报、宿主传递和实际入包证据见[当前交付事实](../docs/current-evidence.md)。

## 本地复跑

```powershell
cd D:\zhixun-engine
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\scripts\round11_env.ps1
& $PY scripts\round11_delivery.py build
& $PY scripts\round11_delivery.py acceptance --out outputs\experiments\d5r11\delivery\runs\<新时间戳>
```

`acceptance` 会用 `docker run --rm --network none --cpus 4 --memory 8g --memory-swap 8g`
跑三任务正常入口、独立预测、只读/可写边界、受控父制品切换、变更相关恢复、轴承拟交付绑定
夹具与资源测量，然后 `docker save`/`docker load` 回读镜像并写 `result.json`（19 项断言）。

## 跨 OS 制品字节确定性

官方 `Model.save` 的 `zipfile.ZipInfo.create_system` 在 Windows=0、POSIX=3，会让同一制品在
不同宿主上的字节 sha 不同（15 个 zip 中央目录字节），而轴承证据绑定记录的是 Windows 产物
字节 sha。镜像对 `/opt/harness` 与 `/opt/official` 两个解释器注入 `sitecustomize.py`，把
`ZipInfo.create_system` 固定为 0（仅 ZIP 元数据，官方代码与模型内容不变）；
`src/zhixun_engine/core/task_contract.py::OfficialMlpArtifact.save` 亦固定该字段。修复后容器
内重训轴承候选的字节 sha 精确等于注册制品 `ea3e9928…`，绑定夹具 PASS+晋升、错误摘要夹具
DEFER/`SUBSTITUTE_PROOF_MISMATCH`。
