"""Freeze and reload Docker archives, verifying either config or OCI-index IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "outputs/experiments/r2-20261118/accepted-p0-snapshot"
R2B = ROOT / "outputs/experiments/r2b-20261118/version/r2b-source-snapshot/platform_sdk"
PROBE = ROOT / "platform_sdk/r3_host_probe.py"
ENTRIES = (
    ("p0-rollback", "zhixun-r11-sdk:round1-p0-final",
     "sha256:13fbf76c57acfc742b5100aa727ba20c3342dfbe4937cf301910aa7a9a80fda4", R2, "contest_submission"),
    ("r2b-rollback", "zhixun-r11-sdk:r2b-history",
     "sha256:9b583cc9823e294705e1e2363531240bb170b022a6149a24c3c438279fb68206", R2B, "contest_submission"),
    ("r3-host-probe", "zhixun-r11-sdk:r3-host-probe-20261118", None, R2B, "r3_host_probe"),
)


def docker(*argv, capture=True):
    return subprocess.run(["docker", *map(str, argv)], check=True, encoding="utf-8",
                          capture_output=capture).stdout


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inspect(tag):
    return json.loads(docker("image", "inspect", tag))[0]


def verify_archive(path, image_id, tag):
    with tarfile.open(path, "r:") as archive:
        members = {member.name: member for member in archive if member.isfile()}
        manifest = json.load(archive.extractfile(members["manifest.json"]))
        rows = [r for r in manifest if tag in r["RepoTags"]]
        assert len(rows) == 1, manifest
        cfg = rows[0]["Config"]
        config_digest = "sha256:" + hashlib.file_digest(archive.extractfile(members[cfg]), "sha256").hexdigest()
        tagged = json.load(archive.extractfile(members["index.json"]))["manifests"]
        roots = [d["digest"] for d in tagged if
                 d.get("annotations", {}).get("io.containerd.image.name", "").removeprefix("docker.io/library/") == tag]
        # Docker 29 uses manifest or index IDs on the containerd store. Older
        # image archives may use the image-config digest as the inspect ID.
        assert image_id == config_digest or image_id in roots, (image_id, config_digest, roots)
        verified = set()

        def verify_descriptor(descriptor):
            value = descriptor["digest"].removeprefix("sha256:")
            if value in verified:
                return
            name = "blobs/sha256/" + value
            member = members[name]
            assert member.size == descriptor["size"]
            assert hashlib.file_digest(archive.extractfile(member), "sha256").hexdigest() == value
            verified.add(value)
            if descriptor["mediaType"].endswith(("manifest.v1+json", "manifest.v2+json",
                                                  "index.v1+json", "manifest.list.v2+json")):
                fields = json.load(archive.extractfile(member))
                for child in fields.get("manifests", []) + fields.get("layers", []):
                    verify_descriptor(child)
                if "config" in fields:
                    verify_descriptor(fields["config"])

        for descriptor in tagged:
            if descriptor["digest"] in roots:
                verify_descriptor(descriptor)
        assert verified, "no verified tagged OCI descriptors"
        assert config_digest.removeprefix("sha256:") in verified
        for layer in rows[0]["Layers"]:
            assert layer.rsplit("/", 1)[-1] in verified
    return {"archive_config_sha256": config_digest, "archive_index_roots": roots,
            "verified_oci_blobs": len(verified)}


def archive(output):
    assert docker("info", "--format", "{{.OSType}}").strip() == "linux"
    output.mkdir()
    indexed = []
    for name, tag, expected, source, entry in ENTRIES:
        current = inspect(tag)
        image_id = current["Id"]
        if expected:
            assert image_id == expected
        config = current["Config"]
        env = dict(pair.split("=", 1) for pair in config.get("Env", []))
        assert env["CONTEST_SUBMISSION"] == entry
        assert config["Entrypoint"] == ["python3", "/app/harness.py"] and config["Cmd"] == ["describe"]
        assert config["User"] == "65534:65534"
        sources = {"contest_submission.py": source / "contest_submission.py",
                   "baselines/train.py": source / "baselines/train.py",
                   "baselines/model.py": source / "baselines/model.py"}
        if entry == "r3_host_probe":
            sources["r3_host_probe.py"] = PROBE
            assert config["Labels"]["org.zhixun.r3.source"] == file_hash(PROBE)
            assert config["Labels"]["org.zhixun.r3.base"] == ENTRIES[1][2]
            assert "ZHIXUN_R3_PROBE_MODE" not in env and "ZHIXUN_R3_PROBE_CAMPAIGN" not in env
        description = json.loads(docker("run", "--rm", "--network", "none", "--read-only", tag, "describe"))
        assert description["sdk_version"] == "1.0.2"
        program = ("import hashlib,json,sys; from pathlib import Path; "
                   "print(json.dumps({p:hashlib.sha256((Path('/app')/p).read_bytes()).hexdigest() for p in sys.argv[1:]}))")
        runtime = json.loads(docker("run", "--rm", "--network", "none", "--read-only",
                                    "--entrypoint", "python3", tag, "-c", program, *sources))
        assert runtime == {name: file_hash(path) for name, path in sources.items()}
        path = output / (name + ".tar")
        partial = path.with_suffix(".tar.partial")
        docker("image", "save", "-o", partial, tag)
        internal = verify_archive(partial, image_id, tag)
        archive_sha = file_hash(partial)
        assert inspect(tag)["Id"] == image_id
        loaded = docker("image", "load", "-i", partial).strip()
        assert inspect(tag)["Id"] == image_id
        assert file_hash(partial) == archive_sha
        partial.rename(path)
        indexed.append({"name": name, "tag": tag, "image_id": image_id, "restored_image_id": inspect(tag)["Id"],
                        "archive_bytes": path.stat().st_size, "archive_sha256": archive_sha, "archive": path.name,
                        "runtime_source_sha256": runtime, "image_size_bytes": current["Size"],
                        "entrypoint": config["Entrypoint"], "command": config["Cmd"], "user": config["User"],
                        "environment": {k: v for k, v in env.items() if k.startswith(("CONTEST_", "ZHIXUN_R3_"))},
                        "describe": description, "docker_load_stdout": loaded, **internal})
        print(name, image_id, path.stat().st_size, archive_sha, flush=True)
    with (output / "image-identities.json").open("x", encoding="utf-8") as file:
        json.dump({"status": "DOCKER_ARCHIVE_READY", "images": indexed}, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    archive(parser.parse_args().output.resolve())
