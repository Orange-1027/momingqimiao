# Deployment

`deploy/delivery/` 是第十一轮"实际 Harness 三任务交付候选镜像"的可复现构建入口。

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
   （4 CPU / 8 GiB）、只读挂载不可写、可写输出目录可用。
4. 镜像只承载系统源码与固定资源；模型制品、官方包和原始数据由挂载提供。正式装包许可
   待队长与组委会确认，本入口只做本地候选验收，不宣称官方格式或提交资格。

## 本地复跑

```powershell
cd D:\zhixun-engine
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\scripts\round11_env.ps1
& $PY scripts\round11_delivery.py build
& $PY scripts\round11_delivery.py acceptance --out outputs\experiments\d5r11\delivery\runs\<新时间戳>
```

`acceptance` 会用 `docker run --rm --network none --cpus 4 --memory 8g --memory-swap 8g`
跑三任务正常入口、独立预测、只读/可写边界、受控父制品切换、变更相关恢复与资源测量，
然后 `docker save`/`docker load` 回读镜像并写 `result.json`。
