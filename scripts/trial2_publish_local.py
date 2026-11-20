"""Publish a locally accepted release to the team's delivery directory."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile


CHECKS = [
    "正式交付目录确认", "第一轮材料完整保留", "第二轮镜像构建", "Docker tar成功生成",
    "SHA-256校验", "docker load回验", "4核8GiB无外网测试", "气体SDK入口", "轴承SDK入口",
    "发动机SDK入口", "Qwen解析及安全回退", "Harness离线闭环", "父模型与Adam模拟继承",
    "锁定测试数据排除", "完整交付材料整理",
]


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path, content):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content.rstrip()+"\n")


def saved(path):
    return json.loads(path.read_bytes())


def inventory(path, skip):
    return {f.relative_to(path).as_posix(): {"bytes":f.stat().st_size,"sha256":hash_file(f)}
            for f in sorted(path.rglob("*")) if f.is_file() and not f.is_relative_to(skip)}


def publish(stage, root):
    target = root / "第二次官方试运行"
    assert root.is_dir() and not target.exists()
    before = saved(stage/"first-delivery-before.json")
    assert inventory(root,target)==before, "preexisting delivery content changed before publication"
    image = saved(stage/"image-audit.json")
    acceptance = saved(stage/"offline-final/acceptance.json")
    source = saved(stage/"source-manifest-v2.json")
    assert image["status"]==acceptance["status"]=="PASS"
    assert image["image_id"]==acceptance["image"]["id"]
    assert acceptance["sdk"]["sdk_version"]==source["sdk"]=="1.0.4"
    assert acceptance["real_gateway_calls"]==0 and not acceptance["official_trial"]
    for k,item in acceptance["tasks"].items():
        assert all(item[n] for n in ("train","host_score","keep","promote","rollback","adam_inheritance","budget_wait"))
        assert item["prediction"]["passed"]
    sdk_log=(stage/"sdk.log").read_text(encoding="utf-8-sig")
    sdk_tests=int(re.search(r"Ran (\d+) tests",sdk_log)[1])
    assert sdk_log.rstrip().endswith("OK")
    tar=stage/image["archive"]
    assert hash_file(tar)==image["archive_sha256"] and tar.stat().st_size==image["archive_size_bytes"]
    assert hash_file(stage/"source-manifest-v2.json")==image["source_manifest_sha256"]
    for path,checksum in source["files"].items():
        assert hash_file(stage/"context-v2"/path)==checksum
    target.mkdir()
    evidence=target/"验收证据"
    evidence.mkdir()
    shutil.copyfile(tar,target/tar.name)
    assert hash_file(target/tar.name)==image["archive_sha256"]
    for original,filename in [
        ("image-audit.json","image-audit.json"),("source-manifest-v2.json","source-manifest.json"),
        ("build-v2.log","build.log"),("sdk.log","sdk-1.0.4-tests.log"),("integrated-final.log","integrated.log"),
        ("first-delivery-before.json","first-delivery-before.json"),("offline-final/acceptance.json","acceptance.json")]:
        shutil.copyfile(stage/original,evidence/filename)
    for k in "ABC":
        shutil.copytree(stage/"offline-final"/k,evidence/k)
    with zipfile.ZipFile(evidence/"frozen-build-inputs.zip","x",zipfile.ZIP_DEFLATED) as archive:
        for name in source["files"]:
            archive.write(stage/"context-v2"/name,name)
    local_time=datetime.fromisoformat(image["image_created"].replace("Z","+00:00")).astimezone(
        timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")
    sha=image["archive_sha256"]
    size=f"{image['archive_size_bytes']:,} 字节"
    write(target/"第二次官方试运行交付说明.md",f"""# 第二次官方试运行交付说明

**READY_FOR_OFFICIAL_TRIAL_2**。本地验收通过，队长负责上传并启动平台试运行。

镜像上传栏只使用 **{tar.name}**。完整路径为 `{target/tar.name}`。文件大小 **{size}**，SHA-256 为 `{sha}`。

| 项目 | 内容 |
|---|---|
| 镜像标签 | `{image['tag']}` |
| Image ID | `{image['image_id']}` |
| 构建时间 | {local_time} |
| SDK／平台 | contest_harness 1.0.4，Workspace v2，Linux amd64 |
| 源码身份清单 SHA-256 | `{image['source_manifest_sha256']}` |

上传后等平台显示「镜像可用」，选择该镜像「用于新版本」，确认作品版本与平台白名单模型后再启动试运行。模型由平台 Gateway 绑定，镜像没有调用密钥或固定服务地址。校验清单、说明和验收证据留作队内核对。

气体 A 按公开 train 释放顺序合并并校验合法历史与本轮数据，以既有 SDK 普通 CE 小步续训，每个检查点最多训练一个候选。轴承 B、发动机 C 保留正式起始模型和既有保守评分规则。三任务的初始 checkpoint 由平台在 `/previous` 按清单挂载。Qwen 的 TRAIN／WAIT 与候选动作需过本地解析、履历和分数守卫。

试运行要核实真实 Gateway 输出、`chunked-v1` 宿主握手、真实公开投影、state 读回与实际限额、候选评分、选择 ACK 及下一轮父 SHA／Adam／steps。气体增量训练依赖宿主已完成 history 记录回显可核验承诺。宿主只回 ID 或状态不匹配时安全 WAIT。这些是本次真实试运行应采集的证据。
""")
    table="\n".join(f"| {n} | PASS |" for n in CHECKS)
    tasks="\n".join(f"| {k} | {v['rounds']} | {v['metric_policy']} | `{v['parent_checkpoint_sha256']}` |"
                   for k,v in acceptance["tasks"].items())
    write(target/"最终工程验收报告.md",f"""# 第二次官方试运行最终工程验收报告

**READY_FOR_OFFICIAL_TRIAL_2**。全部通过项是本地构建、回载或离线宿主证据。

| 检查项目 | 结果 |
|---|---|
{table}

| 任务 | 实际模拟轮数 | 主指标 | 经核对的官方起始 checkpoint SHA-256 |
|---|---:|---|---|
{tasks}

在实际 tar 回载的镜像中，三任务均经过含 UTF-8 的 Qwen 替身协议。覆盖无效回复 WAIT／KEEP、有效 TRAIN、真实预测入口对候选打分、合格候选 PROMOTE、下一轮 SHA／Adam／steps 匹配、ROLLBACK 后恢复、短时预算触发 WAIT。通过官方 SDK 1.0.4 隔离测试 {sdk_tests} 项，含分块容量和中断 RPC 失效保护。默认分析和选择均关闭 thinking，输出上限分别取宿主上限与 1,024／256 的较小值。当前经过验证的调用不传 response_format。

A 场景实际验证了分段增量合并、累计重发去重和父模型安全保留。合格晋升和回滚使用首轮官方公开输入构造的受控夹具及合成标签。它们用于触发协议分支。现实投影的候选成绩以平台评测为准。

回载测试使用 4 核 CPU 配额、8 GiB、仅回环网卡、非 root 用户和只读根目录。审核 OCI 清单及全部层文件共 {image['inspected_layer_files']:,} 项，核对 SDK 与运行文件字节、锁定测试与 checkpoint 文件排除、Python／NumPy 依赖及镜像配置。

实际 Gateway 调用和官方试运行次数均为 0。真实晋升、真实 ACK 和正式成绩仍需平台试运行证据。
""")
    write(target/"第一轮与第二轮实际差异说明.md","""# 第一轮与第二轮实际差异说明

| 项目 | 首轮实际情况 | 本次镜像 |
|---|---|---|
| SDK／入口 | SDK 1.0.2 的 Workspace v2，官方挂载父模型 | SDK 1.0.4 与原版入口模板，采用分块上传和 RPC 结果不明时的停用行为 |
| Qwen 决策 | 曾出现不可解析输出及始终选初始父的实际结果 | 增加前置训练分析和 TRAIN／WAIT 分流，默认关闭 thinking，验证 JSON 结构、证据引用、动作白名单和安全回退 |
| 气体训练 | 采用正式基线，未获得真正晋升 | 普通 CE、每回合 1 epoch、lr 0.0003。对合法历史和当前增量做 R4 校验、去重和承诺绑定。沿用官方评分，再以冻结阈值核对关键类 |
| B／C | 起始模型为最终选用模型 | 继续从正式挂载 checkpoint 续训。保留 RMSE、MAE 及 C 的 NASA score 门控，含可触发的训练、晋升及恢复 |
| 继承与超时 | 缺真实晋升后的父模型证据 | 离线实测晋升 ACK、下轮父元数据与 Adam、回滚、局部训练超时和无承诺时 WAIT |
| 镜像内容 | 归档按原样保留 | Python SDK、官方 CPU NumPy、运行源码与三任务配置。模型与公开数据由平台挂载 |

首轮实际结果为 A Macro-F1 0.406823、B RMSE 720.065935 分钟、C RMSE 56.225925 cycles。R6 的 Batch9 一次性独立结果仍为 FAIL。E2_holdout 的 0.9720 属开发留出结果。第二轮镜像未装入该候选、R6 研究权重或 Batch9 数据。B 的 40Hz 和 C 的 FD003 研究分支未装入。

镜像使用有序并集处理新增 train 行，也会去重累计重发的样本。配置名 incremental 表示本地合并模式。平台实际下发方式留给试运行观测。
""")
    write(target/"回退说明.md","""# 安全回退说明

保留平台的首轮历史版本、镜像条目和报告。若第二轮镜像导入或真实协议验收异常，保全原报告和截图，在平台历史中选回已验收的原版本。由队长操作新版本及实际试运行。

本机 P0 回退镜像为 `zhixun-r11-sdk:round1-p0-final`，ID 为 `sha256:13fbf76c57acfc742b5100aa727ba20c3342dfbe4937cf301910aa7a9a80fda4`。已有精确归档位于工程的 `outputs/experiments/r4-20261118/docker-save/p0-rollback.tar`。同目录的 image-identities.json 记录 P0、R2B 的完整 tar SHA。恢复指定归档前先核对文件摘要和 image ID。R4 与 R2B 保留原标签。

切换 SDK 或版本时使用新的平台运行记录和对应的初始挂载。遇到前沿未确认、缺 ACK 或 RPC 结果不明，保留已确认的父产物并查验宿主记录。禁止把待确认 state 或候选当成已晋升结果。
""")
    write(target/"构建测试与证据索引.md","""# 构建、测试与验收证据索引

- `验收证据/image-audit.json` 记录镜像 ID、tar 大小和 SHA、回载后资源及源码核验。
- `验收证据/source-manifest.json` 与 `验收证据/frozen-build-inputs.zip` 冻结全部构建输入。以相同已核验 Python 基底及 R4 CPU 依赖基底离线构建。归档中仅包含构建输入。
- `验收证据/build.log` 是最终构建日志。 `sdk-1.0.4-tests.log` 是官方三套隔离测试。
- `验收证据/acceptance.json` 与 A、B、C 子目录为运行证据。逐轮 JSON 记录模型决策、分块帧、分数、风险及模型继承。环境无外网，Gateway 为宿主替身。
- `验收证据/first-delivery-before.json` 和 `first-delivery-after.json` 是正式交付目录全部既有文件的独立前后快照。

历史失败过程及原始工具日志位于工程 `outputs/deliveries/trial2-20261118`。最终归档只取通过版本。
""")
    after=inventory(root,target)
    assert after==before, "preexisting delivery content changed during publication"
    write(evidence/"first-delivery-after.json",json.dumps(after,ensure_ascii=False,indent=2))
    write(evidence/"local-release-status.json",json.dumps({"overall":"READY_FOR_OFFICIAL_TRIAL_2",
        "checks":{n:"PASS" for n in CHECKS},"preexisting_files_unchanged":len(before),
        "sdk_tests":sdk_tests,"official_trials_started":0,"official_uploads":0,"real_gateway_calls":0,
        "upload_file":str(target/tar.name),"archive_sha256":sha,"image_id":image["image_id"]},ensure_ascii=False,indent=2))
    hashes={p.relative_to(target).as_posix():hash_file(p) for p in sorted(target.rglob("*")) if p.is_file()}
    write(target/"SHA256校验清单.txt","\n".join(f"{v}  {k}" for k,v in hashes.items()))
    assert all(hash_file(target/k)==h for k,h in hashes.items())
    print(json.dumps({"target":str(target),"archive":str(target/tar.name),"bytes":image["archive_size_bytes"],
        "sha256":sha,"preexisting_files_unchanged":len(before),"checksummed_files":len(hashes)},ensure_ascii=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=Path,required=True)
    parser.add_argument("--delivery-root",type=Path,required=True)
    args=parser.parse_args()
    publish(args.stage.resolve(),args.delivery_root.resolve())
