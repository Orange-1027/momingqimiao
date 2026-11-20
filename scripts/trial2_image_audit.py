"""Audit the reloaded trial archive, including every retained filesystem layer."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from r4_docker_archives import verify_archive, file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.manifest.read_bytes())
    value = json.loads(subprocess.check_output(["docker","image","inspect",args.tag],encoding="utf-8"))[0]
    identity, config = value["Id"], value["Config"]
    assert config["Labels"]["org.zhixun.trial2.source"] == file_hash(args.manifest)
    assert config["Labels"]["org.zhixun.sdk"] == "1.0.4"
    assert config["Entrypoint"] == ["python3","/app/harness.py"] and config["Cmd"] == ["describe"]
    assert config["User"] == "65534:65534"
    observed_env = dict(v.split("=", 1) for v in config["Env"])
    required_env = {"CONTEST_SUBMISSION":"contest_submission","CONTEST_TRIAL2":"1",
        "CONTEST_TRAINING_POLICY":"qwen","CONTEST_STRATEGY_THINKING":"0","CONTEST_GAS_HISTORY":"state",
        "CONTEST_GAS_HISTORY_PROJECTION":"incremental","CONTEST_GAS_RECIPE":"legacy"}
    assert all(observed_env[k]==v for k,v in required_env.items())
    internal = verify_archive(args.archive, identity, args.tag)
    layer_members = 0
    with tarfile.open(args.archive, "r") as outer:
        layers, = json.load(outer.extractfile("manifest.json"))
        for layer in layers["Layers"]:
            with tarfile.open(fileobj=outer.extractfile(layer),mode="r|*") as fs:
                for member in fs:
                    n = PurePosixPath(member.name.lower().lstrip("./"))
                    if not (member.isfile() or member.issym()):
                        continue
                    layer_members += 1
                    assert not (any(n.is_relative_to(PurePosixPath(parent)) for parent in (
                        "opt/zhixun","opt/harness","data","previous","model","state","baseline","qa"))
                        or n.suffix in {".npz",".npy",".sqlite",".sqlite3",".ckpt",".safetensors"}
                        or n.name in {"batch9.dat","batch10.dat",".env","id_rsa","id_ed25519","baseline-info.json"}
                        or any(part in {".git",".aws","swanlab"} for part in n.parts)), str(n)
    source_paths = [p for p in frozen["files"] if p.startswith(("runtime/","sdk/contest_harness/"))]
    code = """import hashlib,json,os,socket,sys
from pathlib import Path
import contest_harness,numpy
from contest_harness.protocol import SDK_VERSION
files={}
for key in sys.argv[1:]:
    if key.startswith('runtime/'):
        path=Path('/app')/key.removeprefix('runtime/')
    else:
        path=Path(contest_harness.__file__).parent/key.removeprefix('sdk/contest_harness/')
    files[key]=hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps({'sdk':SDK_VERSION,'numpy':numpy.__version__,'python':sys.version.split()[0],
    'files':files,'uid':os.getuid(),'app_writable':os.access('/app',os.W_OK),
    'cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
    'memory_max':Path('/sys/fs/cgroup/memory.max').read_text().strip(),
    'net':socket.if_nameindex(),'gpu_hidden':os.environ.get('CUDA_VISIBLE_DEVICES')==''}))
"""
    runtime = json.loads(subprocess.check_output(["docker","run","--rm","--platform","linux/amd64",
        "--network","none","--read-only","--cpus","4","--memory","8g","--entrypoint","python3",
        args.tag,"-c",code,*source_paths],encoding="utf-8"))
    assert runtime["files"] == {p:frozen["files"][p] for p in source_paths}
    assert runtime["sdk"]=="1.0.4" and runtime["numpy"]=="1.26.4" and runtime["python"]=="3.11.18"
    assert runtime["uid"]==65534 and runtime["app_writable"] is False
    period, quantum = map(int,runtime["cpu_max"].split())
    assert period == 4*quantum and int(runtime["memory_max"]) == 8*1024**3
    assert [row[1] for row in runtime["net"]]==["lo"] and runtime["gpu_hidden"]
    report = {"status":"PASS","tag":args.tag,"image_id":identity,"image_created":value["Created"],
        "image_size_bytes":value["Size"],"archive":args.archive.name,"archive_size_bytes":args.archive.stat().st_size,
        "archive_sha256":file_hash(args.archive),"source_manifest_sha256":file_hash(args.manifest),
        "inspected_layer_files":layer_members,"config_environment":required_env,
        "runtime":runtime,**internal}
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps({k:report[k] for k in ("status","image_id","archive_size_bytes","archive_sha256")}))


if __name__ == "__main__":
    main()
