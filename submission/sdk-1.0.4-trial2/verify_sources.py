import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
expected = json.loads((root / "source-manifest.json").read_text(encoding="utf-8"))["files"]
actual = {"Dockerfile"} | {
    path.relative_to(root).as_posix()
    for folder in ("runtime", "sdk")
    for path in (root / folder).rglob("*")
    if path.is_file()
}
if set(expected) != actual:
    raise SystemExit(f"File set mismatch: {set(expected) ^ actual}")
for name, digest in expected.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch: {name}")
print(f"Verified {len(expected)} frozen build files")

