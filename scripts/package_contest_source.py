"""Build an allowlisted contest source ZIP from an immutable Git commit."""
import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {".dockerignore", ".gitattributes", ".gitignore", "AGENTS.md", "README.md",
              "CONTRIBUTING.md", "THIRD_PARTY.md", "fixed-runtime-resources.json", "requirements.lock.txt"}
TREES = {"configs", "deploy", "docs", "platform_sdk", "r32-p0", "r32-p1", "r32-p2",
         "r32-p3", "r32-team", "scripts", "src", "tests"}
OUTPUT_SUFFIXES = {".sqlite", ".db", ".tar", ".zip", ".pdf", ".ppt", ".pptx", ".docx",
                   ".npz", ".joblib", ".pkl", ".safetensors", ".log", ".pem", ".key"}
PRIVATE_NAME = {".env", ".netrc", "id_rsa", "id_ed25519"}
SECRET = re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
                    rb"gh[pousr]_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9_-]{24,}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def include(path):
    parts = path.parts
    if len(parts) == 1:
        return path.name in ROOT_FILES
    if parts[0] not in TREES:
        return False
    if any(p in {".git", ".venv", "__pycache__", ".swanlab", "locked_final", "locked_terminal"}
           for p in parts):
        return False
    if path.suffix.lower() in OUTPUT_SUFFIXES or path.name in PRIVATE_NAME:
        return False
    if parts[0] == "r32-p0":
        # Historic source remains available. Omit derived case payloads and reports.
        if ".state" in parts or path.name in {"_training_scan_cache.json", "asset_inventory.json", "independent_counts.json"}:
            return False
        if parts[1] in {"work", "report"} or path.suffix == ".jsonl":
            return parts[1] == "kb" and "seeds" in parts
    return True


def pack(ref, output):
    commit = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    records = git("ls-tree", "-rz", commit).split(b"\0")
    blocked, written = [], 0
    if output.exists():
        raise FileExistsError(output)
    temp = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for record in filter(None, records):
                fields, name = record.split(b"\t", 1)
                mode, kind, object_id = fields.decode().split()
                path = PurePosixPath(name.decode())
                if not include(path):
                    continue
                if kind != "blob" or mode not in {"100644", "100755"}:
                    raise ValueError(f"Unsupported source entry {path}")
                data = git("cat-file", "blob", object_id)
                if SECRET.search(data):
                    blocked.append(str(path))
                    continue
                entry = zipfile.ZipInfo(str(path))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.create_system = 3
                entry.external_attr = int(mode, 8) << 16
                archive.writestr(entry, data)
                written += 1
        if blocked:
            raise ValueError("Potential credentials in files: " + ", ".join(blocked))
        if temp.stat().st_size > 50_000_000:
            raise ValueError("Source ZIP exceeds 50 MB")
        temp.rename(output)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    print(f"{commit} | {written} files | {output.stat().st_size} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ref", default="HEAD")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    pack(args.ref, args.output.resolve())
