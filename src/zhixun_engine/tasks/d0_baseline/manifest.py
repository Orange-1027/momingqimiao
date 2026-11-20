"""Verify the frozen D0-1 inputs declared in ``configs/m0/manifest.v1.json``.

Only the members listed in the machine manifest are touched. The official ZIPs
are read from a configurable directory, their SHA-256 and every declared member
digest are checked, and the task package is materialized into an isolated
per-task directory under the baseline root. Existing extracted files are never
overwritten; a mismatch aborts the run.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[4]
MANIFEST_FILE = REPO_ROOT / "configs" / "m0" / "manifest.v1.json"
CONTRACT_VERSION = "zhixun-m0/2026-11-11-v1"
ZIP_SHA_PATTERN = re.compile(r"^sha256:([0-9a-f]{64})$")
TASK_ORDER = (("A", "gas"), ("B", "bearing"), ("C", "engine"))
SOURCE_MEMBERS = ("model.py", "data.py", "train.py", "predict.py")
TRAIN_MEMBER = "public/train.jsonl"


class InputVerificationError(RuntimeError):
    """Raised when a frozen input cannot be proven to match the manifest."""


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def digest_hex(value: str) -> str:
    """Accept the manifest ``sha256:<hex>`` form and return bare lowercase hex."""

    match = ZIP_SHA_PATTERN.fullmatch(value or "")
    if not match:
        raise InputVerificationError("Unsupported digest form: {!r}".format(value))
    return match.group(1)


def normalize_digest(value: str) -> str:
    """Accept ``sha256:<hex>`` or a bare 64-character hex digest."""

    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        return value
    return digest_hex(value)


def read_verified_bytes(path: Path, expected_sha256: str, label: str = "file") -> bytes:
    """Return file bytes only after their SHA-256 matches the expected digest.

    The scoring side must hash the exact bytes it subsequently parses; reading
    once and comparing before use prevents a sealed prediction file from being
    swapped between digesting and scoring.
    """

    raw = Path(path).read_bytes()
    actual = sha256_bytes(raw)
    expected = normalize_digest(expected_sha256)
    if actual != expected:
        raise InputVerificationError(
            "{} digest mismatch: actual sha256:{} expected sha256:{}".format(
                label, actual, expected
            )
        )
    return raw


def load_manifest(path: Path | None = None) -> Dict[str, Any]:
    manifest_path = Path(path) if path else MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise InputVerificationError(
            "Unexpected contract_version: {!r}".format(manifest.get("contract_version"))
        )
    for key, _slug in TASK_ORDER:
        if key not in manifest.get("tasks", {}):
            raise InputVerificationError("Manifest misses task {}".format(key))
    return manifest


def _read_json_file(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise InputVerificationError(
            "{} mismatch: actual={!r} expected={!r}".format(label, actual, expected)
        )


@dataclass
class VerifiedTask:
    """Everything D0-1 is allowed to know about one frozen task package."""

    task_key: str
    task_slug: str
    task_type: str
    unit: str
    zip_name: str
    zip_path: Path
    zip_sha256: str
    baseline_dir: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    profile_path: Path
    profile_sha256: str
    profile: Dict[str, Any]
    validation_path: Path
    validation_sha256: str
    validation_rows: int
    train_rows: int
    train_member_sha256: str
    source_sha256: Dict[str, str]
    feature_paths: List[str]
    classes: List[str]
    hidden: int
    parameter_count: int
    steps: int
    epochs: int
    seed: int
    target_metrics: Dict[str, float]
    baseline_info: Dict[str, Any]
    training_report: Dict[str, Any]
    member_sha256: Dict[str, Dict[str, str]] = field(default_factory=dict)

    @property
    def model_version(self) -> str:
        return "d0-1-{}-{}".format(self.task_slug, self.checkpoint_sha256[:12])

    def to_json(self) -> Dict[str, Any]:
        return {
            "task_key": self.task_key,
            "task_slug": self.task_slug,
            "task_type": self.task_type,
            "unit": self.unit,
            "zip": {"name": self.zip_name, "sha256": "sha256:" + self.zip_sha256},
            "baseline_dir": str(self.baseline_dir),
            "checkpoint": {
                "path": str(self.checkpoint_path),
                "sha256": "sha256:" + self.checkpoint_sha256,
            },
            "profile": {
                "path": str(self.profile_path),
                "sha256": "sha256:" + self.profile_sha256,
                "content": self.profile,
            },
            "validation": {
                "path": str(self.validation_path),
                "member": self.member_sha256["validation"]["member"],
                "sha256": "sha256:" + self.validation_sha256,
                "rows": self.validation_rows,
            },
            "train": {
                "member": self.member_sha256["train"]["member"],
                "sha256": "sha256:" + self.train_member_sha256,
                "rows": self.train_rows,
            },
            "train_member_sha256": "sha256:" + self.train_member_sha256,
            "source_sha256": {
                name: "sha256:" + value for name, value in sorted(self.source_sha256.items())
            },
            "feature_schema": {
                "count": len(self.feature_paths),
                "sha256": "sha256:" + sha256_bytes(
                    json.dumps(self.feature_paths, ensure_ascii=False).encode("utf-8")
                ),
                "paths": list(self.feature_paths),
            },
            "classes": list(self.classes),
            "hidden": self.hidden,
            "parameter_count": self.parameter_count,
            "steps": self.steps,
            "epochs": self.epochs,
            "seed": self.seed,
            "target_metrics": dict(self.target_metrics),
            "baseline_info": self.baseline_info,
            "training_report": self.training_report,
            "member_sha256": self.member_sha256,
            "model_version": self.model_version,
        }


def _extract_members(archive: zipfile.ZipFile, baseline_dir: Path) -> None:
    """Materialize package members without ever overwriting an existing file."""

    baseline_dir.mkdir(parents=True, exist_ok=True)
    for info in archive.infolist():
        target = baseline_dir / info.filename
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(info.filename))


def verify_task(
    manifest: Dict[str, Any],
    task_key: str,
    zip_dir: Path,
    baseline_root: Path,
    *,
    allow_extract: bool = True,
) -> VerifiedTask:
    key = task_key.upper()
    slug = dict(TASK_ORDER)[key]
    spec = manifest["tasks"][key]
    zip_path = Path(zip_dir) / spec["zip_name"]
    if not zip_path.is_file() or zip_path.is_symlink():
        raise InputVerificationError("Missing official ZIP: {}".format(zip_path))

    zip_sha256 = sha256_file(zip_path)
    _check_equal("ZIP sha256 {}".format(spec["zip_name"]), zip_sha256, digest_hex(spec["zip_sha256"]))

    members: Dict[str, Dict[str, str]] = {}
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        for logical, entry in spec["files"].items():
            member = entry["member"]
            if member not in names:
                raise InputVerificationError(
                    "ZIP {} misses member {} ({})".format(spec["zip_name"], member, logical)
                )
            member_sha = sha256_bytes(archive.read(member))
            expected = digest_hex(entry["sha256"])
            _check_equal("member {} of {}".format(member, spec["zip_name"]), member_sha, expected)
            members[logical] = {"member": member, "sha256": "sha256:" + member_sha}
        for name in SOURCE_MEMBERS:
            member = "baselines/" + name
            if member not in names:
                raise InputVerificationError(
                    "ZIP {} misses source {}".format(spec["zip_name"], member)
                )
            source_sha = sha256_bytes(archive.read(member))
            expected = digest_hex(spec["source_sha256"][name])
            _check_equal("source {}".format(member), source_sha, expected)

        baseline_dir = Path(baseline_root) / key
        if not baseline_dir.is_dir():
            if not allow_extract:
                raise InputVerificationError(
                    "Missing extracted baseline package: {}".format(baseline_dir)
                )
            _extract_members(archive, baseline_dir)

    checkpoint_path = baseline_dir / spec["files"]["checkpoint"]["member"]
    profile_path = baseline_dir / spec["files"]["profile"]["member"]
    validation_path = baseline_dir / spec["files"]["validation"]["member"]
    for logical, path in (
        ("checkpoint", checkpoint_path),
        ("profile", profile_path),
        ("validation", validation_path),
    ):
        if not path.is_file() or path.is_symlink():
            raise InputVerificationError("Missing extracted {}: {}".format(logical, path))
        expected = digest_hex(spec["files"][logical]["sha256"])
        actual = sha256_file(path)
        _check_equal("extracted {} sha256".format(path.name), actual, expected)
    for name in SOURCE_MEMBERS:
        path = baseline_dir / "baselines" / name
        if not path.is_file():
            raise InputVerificationError("Missing extracted source: {}".format(path))
        _check_equal(
            "extracted source {}".format(name),
            sha256_file(path),
            digest_hex(spec["source_sha256"][name]),
        )

    profile = _read_json_file(profile_path)
    _check_equal("profile.profile", profile.get("profile"), key)
    _check_equal("profile.task", profile.get("task"), spec["task_type"])
    _check_equal("profile.classes", list(profile.get("classes", [])), list(spec["classes"]))
    _check_equal("profile.seed", profile.get("seed"), spec["seed"])
    _check_equal("profile.epochs", profile.get("epochs"), spec["epochs"])
    if spec["task_type"] == "regression" and "target_unit" in profile:
        # B's dedicated B-RUL profile declares the unit; C's frozen profile does not,
        # so the manifest unit remains authoritative there.
        _check_equal("profile.target_unit", profile.get("target_unit"), spec["unit"])
    hidden = profile.get("hidden")
    if type(hidden) is not int or not 1 <= hidden <= 128:
        raise InputVerificationError("profile.hidden is invalid: {!r}".format(hidden))

    baseline_info = _read_json_file(baseline_dir / "baseline-info.json")
    _check_equal(
        "baseline-info.checkpoint_sha256",
        baseline_info.get("checkpoint_sha256"),
        spec["files"]["checkpoint"]["sha256"],
    )
    _check_equal("baseline-info.task", baseline_info.get("task"), spec["task_type"])
    parameter_count = baseline_info.get("parameter_count")
    if type(parameter_count) is not int or not 0 < parameter_count < 100000:
        raise InputVerificationError(
            "baseline-info.parameter_count is invalid: {!r}".format(parameter_count)
        )

    training_report = _read_json_file(baseline_dir / "training.json")
    _check_equal(
        "training.checkpoint_sha256",
        training_report.get("checkpoint_sha256"),
        spec["files"]["checkpoint"]["sha256"],
    )
    _check_equal(
        "training.validation_sha256",
        training_report.get("validation_sha256"),
        spec["files"]["validation"]["sha256"],
    )
    _check_equal(
        "training.profile_sha256",
        training_report.get("profile_sha256"),
        spec["files"]["profile"]["sha256"],
    )
    _check_equal("training.validation_rows", training_report.get("validation_rows"), spec["validation_rows"])
    for metric, value in spec["validation_metrics"].items():
        actual = training_report.get("validation_after", {}).get(metric)
        if actual is None or abs(float(actual) - float(value)) > 0.0:
            raise InputVerificationError(
                "training.validation_after.{} mismatch: actual={!r} expected={!r}".format(
                    metric, actual, value
                )
            )
    _check_equal(
        "training.source_sha256",
        training_report.get("source_sha256"),
        spec["source_sha256"],
    )

    history_path = baseline_dir / "history.jsonl"
    if history_path.is_file():
        rows = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise InputVerificationError("history.jsonl is empty")
        last = rows[-1].get("validation", {})
        for metric, value in spec["validation_metrics"].items():
            actual = last.get(metric)
            if actual is None or abs(float(actual) - float(value)) > 0.0:
                raise InputVerificationError(
                    "history last validation.{} mismatch: actual={!r} expected={!r}".format(
                        metric, actual, value
                    )
                )

    records = read_validation_records(validation_path)
    if len(records) != spec["validation_rows"]:
        raise InputVerificationError(
            "validation row count mismatch: actual={} expected={}".format(
                len(records), spec["validation_rows"]
            )
        )

    return VerifiedTask(
        task_key=key,
        task_slug=slug,
        task_type=spec["task_type"],
        unit=spec["unit"],
        zip_name=spec["zip_name"],
        zip_path=zip_path,
        zip_sha256=zip_sha256,
        baseline_dir=baseline_dir,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=digest_hex(spec["files"]["checkpoint"]["sha256"]),
        profile_path=profile_path,
        profile_sha256=digest_hex(spec["files"]["profile"]["sha256"]),
        profile=profile,
        validation_path=validation_path,
        validation_sha256=digest_hex(spec["files"]["validation"]["sha256"]),
        validation_rows=spec["validation_rows"],
        train_rows=spec["train_rows"],
        train_member_sha256=digest_hex(spec["files"]["train"]["sha256"]),
        source_sha256={name: digest_hex(value) for name, value in spec["source_sha256"].items()},
        feature_paths=list(spec["feature_paths"]),
        classes=list(spec["classes"]),
        hidden=hidden,
        parameter_count=parameter_count,
        steps=spec["steps"],
        epochs=spec["epochs"],
        seed=spec["seed"],
        target_metrics={metric: float(value) for metric, value in spec["validation_metrics"].items()},
        baseline_info=baseline_info,
        training_report=training_report,
        member_sha256=members,
    )


def read_validation_records(path: Path) -> List[Dict[str, Any]]:
    """Read ``id``/``inputs``/``answer`` rows and enforce unique sample IDs.

    Labels stay on the scoring side; callers must not forward ``answer`` to the
    predictor.
    """

    records: List[Dict[str, Any]] = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
                raise InputVerificationError(
                    "validation line {} must contain id, inputs and answer".format(number)
                )
            identity = row["id"]
            if not isinstance(identity, str) or not identity or identity in seen:
                raise InputVerificationError(
                    "validation line {} has a nonempty unique string id".format(number)
                )
            if not isinstance(row["inputs"], dict):
                raise InputVerificationError(
                    "validation line {} inputs must be an object".format(number)
                )
            seen.add(identity)
            records.append(row)
    if not records:
        raise InputVerificationError("validation dataset is empty")
    return records


def fixed_sample_indices(count: int, wanted: int = 6) -> List[int]:
    """Deterministic small sample used to compare row-wise and batch entry points."""

    if count <= 0:
        return []
    candidates = [0, 1, 2, count // 2, count - 2, count - 1]
    seen = set()
    result = []
    for index in candidates:
        if 0 <= index < count and index not in seen:
            seen.add(index)
            result.append(index)
    return result[:wanted]


def compare_metric_block(
    actual: Dict[str, float], expected: Dict[str, float], tolerance: float
) -> Dict[str, Any]:
    missing = sorted(set(expected).difference(actual))
    if missing:
        raise InputVerificationError("Missing recomputed metrics: {}".format(", ".join(missing)))
    comparison = {}
    all_pass = True
    for key in sorted(expected):
        diff = abs(float(actual[key]) - float(expected[key]))
        passed = diff <= tolerance
        all_pass = all_pass and passed
        comparison[key] = {
            "actual": float(actual[key]),
            "target": float(expected[key]),
            "abs_diff": diff,
            "pass": passed,
        }
    return {"per_metric": comparison, "all_pass": all_pass, "tolerance": tolerance}


def summarize_digest_table(paths: Iterable[Tuple[str, Path]]) -> Dict[str, str]:
    return {label: "sha256:" + sha256_file(path) for label, path in paths}
