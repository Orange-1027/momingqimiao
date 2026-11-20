"""Frozen delivery identity for the contest.harness.workspace.v2 platform image.

The delivery has several *independent* identities that must never be swapped:

* the **source** bytes of every runtime file the image COPYs (``source_sha256``),
* the **dependency declarations** that the base image is built from,
* the **image** itself (Docker tag != Docker image ID != ``docker save`` tar
  digest -- the tag is a mutable name, the last two are content identities),
* the **baseline configs** copied into the image,
* the runtime **checkpoint** bytes the SDK verifies (not part of this
  source manifest).

This module writes and checks one deterministic JSON manifest for the delivery
that is about to be built from ``platform_sdk/``.  The manifest contains no
timestamps, no host paths, no data files, no historical experiment artifacts
and no secrets.  ``--check`` recomputes everything from the working tree and
fails closed on any drift.

Usage (PowerShell, from the repository root)::

    $py = (Resolve-Path '.venv/Scripts/python.exe').Path
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & $py platform_sdk/delivery_identity.py --check
    & $py platform_sdk/delivery_identity.py --write
    & $py platform_sdk/delivery_identity.py --json evidence/delivery-identity.json

Exit codes::

    0  consistent / written
    1  drift or policy violation found by --check
    2  usage error or unverifiable identity (missing manifest, missing
       COPY source, unparseable Dockerfile, changed official SDK, ...)

``--write`` is a deliberate release action: it may only run when the pristine
official SDK files in ``platform_sdk/sdk`` still equal the first-round archive
expectations.  It refuses to "bless" a modified official SDK.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import zipfile

SCHEMA = "zhixun-engine-delivery-identity/1"
MANIFEST_PATH = Path(__file__).resolve().parent / "delivery-identity.json"
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DOCKERFILE_PATH = PACKAGE_DIR / "Dockerfile"
SDK_DIR = PACKAGE_DIR / "sdk"

# Frozen contract of the only formal entry point (official workspace v2).
EXPECTED_ENTRYPOINT = ("python3", "/app/harness.py")
EXPECTED_COMMANDS = ("describe", "train", "predict")
EXPECTED_PROTOCOL = "contest.harness.workspace.v2"
EXPECTED_SDK_NAME = "contest_harness"
EXPECTED_SDK_VERSION = "1.0.2"
EXPECTED_SUBMISSION_DEFAULT = "contest_submission"
ALLOWED_TRAINING_POLICIES = ("legacy", "qwen")
EXPECTED_POLICY_DEFAULT = "legacy"
EXPECTED_THINKING_DEFAULT = "0"
EXPECTED_GAS_RECIPE_DEFAULT = "legacy"
ALLOWED_GAS_RECIPES = ("legacy", "r6_boundary_hard", "r6_boundary_hard_nocalib")
EXPECTED_GAS_HISTORY_DEFAULT = "off"
ALLOWED_GAS_HISTORIES = ("off", "state")
EXPECTED_DECISION_TOKEN_LIMIT = 256
#: R17 opt-in training-strength preset switch (numbers-only continuation budget).
EXPECTED_STEPS_ENV = "CONTEST_TRAINING_STEPS"
EXPECTED_STEPS_OFF = "off"
EXPECTED_STEP_PRESETS = {
    "A": {"r17_default": {"epochs": 1, "learning_rate": 0.003}},
    "B": {},
    "C": {"r17_default": {"epochs": 10, "learning_rate": 0.0002}},
}
#: R17 adaptive output-token budget module (replaces the R11-R16 soft caps).
R17_BUDGET_MODULE = "r17_budget.py"
EXPECTED_BUDGET_SCHEMA = "zhixun-r17-token-budget/1.0"
EXPECTED_BUDGET_POLICY_VERSION = "r17-v1"
EXPECTED_BASE_IMAGE_ARG = "BASE_IMAGE"
EXPECTED_POLICY_ARG = "TRAINING_POLICY"
EXPECTED_POLICY_ARG_DEFAULT = "legacy"
SDK_PRISTINE_FILE_COUNT = 18
SDK_PRISTINE_PATTERNS = ("**/*.py", "pyproject.toml", "HARNESS_SDK.md")

# Local evidence archive used only when (re)generating the pristine SDK pins.
# Override with ZHIXUN_SDK_PRISTINE_ZIP on another host; --check never reads it.
DEFAULT_PRISTINE_ARCHIVE = Path(
    r"D:\Users\1713810750\北京市“人工智能+”创新赛\配套材料\正式交付"
    r"\2026-11-17_SDK1.0.2首轮送测\zhixun-engine-r11-sdk-source.zip"
)
PRISTINE_ARCHIVE_ENV = "ZHIXUN_SDK_PRISTINE_ZIP"
PRISTINE_ARCHIVE_EVIDENCE = (
    "配套材料/正式交付/2026-11-17_SDK1.0.2首轮送测")
PRISTINE_MEMBER_PREFIX = "platform_sdk/sdk/"

# Paths that must never appear in a delivery identity manifest.
FORBIDDEN_PREFIXES = (
    "data", "outputs", "logs", "reports", "state", "history", "archive",
    ".venv", ".venv-d01", ".git",
)
FORBIDDEN_NAMES = (".env",)
FORBIDDEN_GLOBS = (
    ".env.*", "*.npz", "*.sqlite", "*.sqlite3", "*.db",
    "*.log", "*.pem", "*.key",
)
FORBIDDEN_KEYS = re.compile(
    r"(?i)(generated_at|written_at|updated_at|created_at|timestamp)")
HOST_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
BYTECODE_SUFFIXES = (".pyc", ".pyo")
CONFIG_NAMES = ("A", "B", "C")
LOCAL_RUNTIME_MODULES = ("baselines", "contest_harness")


class DeliveryIdentityError(RuntimeError):
    """Unverifiable identity; the CLI exits with status 2 (fail closed)."""


class ForbiddenCopyError(DeliveryIdentityError):
    """The Dockerfile would COPY data/outputs/secrets into the image."""

    def __init__(self, message, sources=()):
        super().__init__(message)
        self.sources = tuple(sources)


class ContractViolationError(DeliveryIdentityError):
    """A frozen contract (entrypoint, protocol, SDK version, policy) changed."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_relative(path):
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def display_path(path):
    try:
        return repo_relative(path)
    except ValueError:
        return str(path)


def _require(condition, message):
    if not condition:
        raise DeliveryIdentityError(message)


def _sha_prefix(value):
    return value[:12] + "..." if value else "none"


def _short(value, limit=160):
    text = json.dumps(value, ensure_ascii=True, sort_keys=True)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _module_assignment(source, name, origin):
    """Return a module-level literal assignment (TASKS, PREDICT_ARGV, ...)."""
    try:
        tree = ast.parse(source, filename=origin)
    except SyntaxError as exc:
        raise DeliveryIdentityError(
            "SOURCE_SYNTAX_ERROR: %s: %s" % (origin, exc)) from exc
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                try:
                    return ast.literal_eval(node.value)
                except (ValueError, TypeError) as exc:
                    raise DeliveryIdentityError(
                        "SOURCE_SYMBOL_NOT_LITERAL: %s:%s" % (origin, name)) from exc
    raise DeliveryIdentityError("SOURCE_SYMBOL_MISSING: %s:%s" % (origin, name))


def _read_text(path):
    return Path(path).read_text(encoding="utf-8")


def _symbol_for_environment(tree, source, variable):
    """Find the function that reads an environment switch (``file:symbol``)."""
    lines = source.splitlines()
    names = {variable}
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and node.value.value == variable):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            segment = "\n".join(lines[node.lineno - 1:node.end_lineno])
            if any(name in segment for name in names):
                return node.name
    return None


def _environment_switch(source, variable, origin, allowed_expected, default_expected):
    """Read one environment switch from the source with layered evidence.

    Handles both ``os.environ.get("VAR", "default")`` and the stricter forms
    used by the current round (read raw value, then resolve the unset case with
    an explicit conditional or early return).  Returns the frozen value plus the
    symbol it is read in, so the manifest stays self-describing.
    """
    try:
        tree = ast.parse(source, filename=origin)
    except SyntaxError as exc:
        raise DeliveryIdentityError(
            "SOURCE_SYNTAX_ERROR: %s: %s" % (origin, exc)) from exc
    allowed = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str)
                for item in node.elts):
            values = [item.value for item in node.elts]
            if set(allowed_expected).issubset(values):
                allowed = values
                break
    if allowed is None:
        raise DeliveryIdentityError(
            "SOURCE_ENV_ALLOWED_MISSING: %s:%s" % (origin, variable))
    default = None
    evidence = None
    direct = re.search(
        r"environ\.get\(\s*\"%s\"\s*,\s*\"([^\"]*)\"\s*\)" % re.escape(variable),
        source)
    if direct:
        default, evidence = direct.group(1), "os.environ.get default argument"
    if default is None:
        # Several switches resolve their unset case with the same literal
        # pattern; pick the first resolution whose literal is an allowed value of
        # this switch (a value outside ``allowed`` would be a contract violation
        # anyway, so this stays strict).
        for conditional in re.finditer(
                r"\"([^\"]*)\"\s+if\s+[A-Za-z_][\w.]*\s+is\s+None\s+else", source):
            if conditional.group(1) in allowed:
                default = conditional.group(1)
                evidence = "unset value resolved by 'literal if raw is None else raw'"
                break
    if default is None:
        returned = re.search(
            r"is\s+None\s*:\s*\n\s*return\s+(True|False)", source)
        if returned:
            default = "1" if returned.group(1) == "True" else default_expected
            evidence = ("unset value returns requested=%s; env default recorded as %r"
                        % (returned.group(1), default))
    if default is None:
        raise DeliveryIdentityError(
            "SOURCE_ENV_DEFAULT_MISSING: %s:%s" % (origin, variable))
    if default != default_expected:
        raise ContractViolationError(
            "SOURCE_ENV_DEFAULT_VIOLATION: %s %r != %r"
            % (variable, default, default_expected))
    if set(allowed) != set(allowed_expected):
        raise ContractViolationError(
            "SOURCE_ENV_ALLOWED_VIOLATION: %s %r" % (variable, allowed))
    symbol = _symbol_for_environment(tree, source, variable)
    if not symbol:
        raise DeliveryIdentityError(
            "SOURCE_ENV_SYMBOL_MISSING: %s:%s" % (origin, variable))
    requested = None
    returned = re.search(r"is\s+None\s*:\s*\n\s*return\s+(True|False)", source)
    if returned and returned.group(1) in ("True", "False"):
        requested = returned.group(1) == "True"
    return {
        "env": variable,
        "default": default,
        "allowed": list(allowed),
        "read_at": "%s:%s" % (origin, symbol),
        "default_evidence": evidence,
        "default_requested": requested,
    }


def _is_forbidden_path(value):
    """True when a manifest path matches an exclusion policy pattern."""
    text = str(value).replace("\\", "/")
    for prefix in FORBIDDEN_PREFIXES:
        if text == prefix or text.startswith(prefix + "/"):
            return True
        if ("/" + prefix + "/") in text:
            return True
    name = text.rsplit("/", 1)[-1]
    if name in FORBIDDEN_NAMES:
        return True
    for glob in FORBIDDEN_GLOBS:
        from fnmatch import fnmatch
        if fnmatch(name, glob):
            return True
    return False


def _is_bytecode(path):
    path = Path(path)
    return any(part == "__pycache__" for part in path.parts) or (
        path.suffix.lower() in BYTECODE_SUFFIXES)


def _walk_leaves(value, path=""):
    """Yield (json-path, value) for every leaf; used for policy validation."""
    if isinstance(value, dict):
        for key in value:
            child = "%s.%s" % (path, key) if path else str(key)
            yield from _walk_leaves(value[key], child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_leaves(item, "%s[%d]" % (path, index))
    else:
        yield path, value


# ---------------------------------------------------------------------------
# Dockerfile parsing / COPY resolution
# ---------------------------------------------------------------------------

def parse_copy_instructions(text):
    """Parse COPY instructions with their logical source line numbers.

    Only the plain ``COPY src [src...] dest`` form is accepted.  Flags such as
    ``--from`` or JSON array syntax are rejected: fail closed instead of
    guessing at an identity we cannot verify.  Continuation lines are joined;
    comments and blank lines are skipped.
    """
    logical = []
    buffer = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if not buffer:
            start = number
        if stripped.endswith("\\"):
            buffer += stripped[:-1].rstrip() + " "
            continue
        buffer += stripped
        logical.append((start, buffer))
        buffer = ""
    if buffer:
        logical.append((start, buffer))

    instructions = []
    for line_number, line in logical:
        tokens = line.split()
        if not tokens or tokens[0].upper() != "COPY":
            continue
        if len(tokens) < 3:
            raise DeliveryIdentityError(
                "DOCKERFILE_COPY_UNPARSEABLE: line %d: %s" % (line_number, line))
        arguments = tokens[1:]
        flags = [item for item in arguments if item.startswith("--")]
        if flags:
            raise DeliveryIdentityError(
                "DOCKERFILE_COPY_UNSUPPORTED_FLAGS: line %d: %s"
                % (line_number, " ".join(flags)))
        if arguments[-1].startswith("["):
            raise DeliveryIdentityError(
                "DOCKERFILE_COPY_UNSUPPORTED_JSON_FORM: line %d" % line_number)
        sources, destination = arguments[:-1], arguments[-1]
        if not sources:
            raise DeliveryIdentityError(
                "DOCKERFILE_COPY_MISSING_SOURCE: line %d" % line_number)
        instructions.append({"line": line_number, "sources": tuple(sources),
                             "destination": destination})
    return instructions


def read_dockerfile():
    """Read and validate the frozen image definition (fail closed)."""
    _require(DOCKERFILE_PATH.is_file(), "DOCKERFILE_MISSING: %s" % display_path(DOCKERFILE_PATH))
    text = _read_text(DOCKERFILE_PATH)
    args = dict(re.findall(
        r"(?m)^ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(\S+)\s*$", text))
    _require(EXPECTED_BASE_IMAGE_ARG in args,
             "DOCKERFILE_BASE_IMAGE_ARG_MISSING: %s" % EXPECTED_BASE_IMAGE_ARG)
    if not re.search(r"(?m)^FROM\s+\$\{%s\}\s*$" % EXPECTED_BASE_IMAGE_ARG, text):
        raise ContractViolationError(
            "DOCKERFILE_FROM_MUST_USE_ARG: FROM ${%s}" % EXPECTED_BASE_IMAGE_ARG)
    entrypoint = _dockerfile_json_line(text, "ENTRYPOINT")
    if tuple(entrypoint) != EXPECTED_ENTRYPOINT:
        raise ContractViolationError(
            "DOCKERFILE_ENTRYPOINT_VIOLATION: %r != %r"
            % (entrypoint, list(EXPECTED_ENTRYPOINT)))
    default_command = _dockerfile_json_line(text, "CMD")
    if tuple(default_command) != (EXPECTED_COMMANDS[0],):
        raise ContractViolationError(
            "DOCKERFILE_CMD_VIOLATION: %r" % (default_command,))
    submission_default = _dockerfile_env_value(text, "CONTEST_SUBMISSION")
    if not submission_default:
        raise ContractViolationError(
            "DOCKERFILE_SUBMISSION_ENV_MISSING: CONTEST_SUBMISSION")
    policy_wiring = "CONTEST_TRAINING_POLICY=${%s}" % EXPECTED_POLICY_ARG
    if policy_wiring not in text:
        raise ContractViolationError(
            "DOCKERFILE_POLICY_WIRING_MISSING: %s" % policy_wiring)
    if args.get(EXPECTED_POLICY_ARG) != EXPECTED_POLICY_ARG_DEFAULT:
        raise ContractViolationError(
            "DOCKERFILE_POLICY_ARG_VIOLATION: %s=%s"
            % (EXPECTED_POLICY_ARG, args.get(EXPECTED_POLICY_ARG)))
    base_image_default = args[EXPECTED_BASE_IMAGE_ARG]
    instructions = parse_copy_instructions(text)
    _require(instructions, "DOCKERFILE_HAS_NO_COPY")
    return {
        "text": text,
        "sha256": sha256_bytes(text.encode("utf-8")),
        "args": args,
        "entrypoint": list(entrypoint),
        "default_command": list(default_command),
        "submission_default": submission_default,
        "base_image_arg": EXPECTED_BASE_IMAGE_ARG,
        "base_image_default": base_image_default,
        "policy_arg": EXPECTED_POLICY_ARG,
        "policy_arg_default": args[EXPECTED_POLICY_ARG],
        "policy_wiring": "CONTEST_TRAINING_POLICY=${%s}" % EXPECTED_POLICY_ARG,
        "copy": instructions,
    }


def _dockerfile_json_line(text, keyword):
    match = re.search(r"(?m)^%s\s+(\[[^\]]*\])\s*$" % keyword, text)
    if not match:
        raise DeliveryIdentityError("DOCKERFILE_%s_MISSING" % keyword)
    try:
        value = json.loads(match.group(1))
    except ValueError as exc:
        raise DeliveryIdentityError(
            "DOCKERFILE_%s_INVALID" % keyword) from exc
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise DeliveryIdentityError("DOCKERFILE_%s_INVALID" % keyword)
    return value


def _dockerfile_env_value(text, name):
    match = re.search(r"(?m)(?:^ENV\s+|^\s+%s=)%s=(\S+)" % (re.escape(name), re.escape(name)), text)
    if not match:
        match = re.search(r"(?m)%s=(\S+)" % re.escape(name), text)
    if not match:
        return None
    return match.group(1).strip('"')


def resolve_copy_files(instructions):
    """Map ``platform_sdk/...`` repository paths to sha256 for every COPYed file.

    Directories are resolved recursively.  Build-cache artifacts (``__pycache__``
    and bytecode) are not source and are excluded from the identity; a single
    file COPY source may never be bytecode.  Data files, historical outputs and
    secrets abort the build identity (fail closed).
    """
    context_root = PACKAGE_DIR.resolve()
    files = {}
    for instruction in instructions:
        for source in instruction["sources"]:
            _check_copy_source_policy(source)
            target = (PACKAGE_DIR / source)
            try:
                resolved = target.resolve()
            except OSError as exc:
                raise DeliveryIdentityError(
                    "DOCKERFILE_COPY_UNRESOLVABLE: %s" % source) from exc
            try:
                resolved.relative_to(context_root)
            except ValueError as exc:
                raise DeliveryIdentityError(
                    "DOCKERFILE_COPY_ESCAPES_BUILD_CONTEXT: %s" % source) from exc
            if target.is_dir():
                children = sorted(
                    (item for item in target.rglob("*")
                     if item.is_file() and not _is_build_artifact(item)),
                    key=lambda item: item.as_posix())
                _require(children, "DOCKERFILE_COPY_SOURCE_EMPTY: %s" % source)
                for child in children:
                    _check_clean_build_file(child)
                    files[repo_relative(child)] = sha256_file(child)
            elif target.is_file():
                _check_clean_build_file(target)
                files[repo_relative(target)] = sha256_file(target)
            else:
                raise DeliveryIdentityError(
                    "DOCKERFILE_COPY_SOURCE_MISSING: %s (line %d)"
                    % (source, instruction["line"]))
    return dict(sorted(files.items()))


def _check_copy_source_policy(source):
    text = str(source).replace("\\", "/")
    if text.startswith("/") or HOST_PATH_RE.match(text):
        raise ForbiddenCopyError(
            "DOCKERFILE_COPY_ABSOLUTE_OR_HOST_PATH: %s" % text, [text])
    if _is_forbidden_path(text) or any(
            _is_forbidden_path(part) for part in text.split("/")):
        raise ForbiddenCopyError(
            "DOCKERFILE_COPY_FORBIDDEN_SOURCE: %s" % text, [text])
    if ".." in Path(text).parts:
        raise ForbiddenCopyError(
            "DOCKERFILE_COPY_ESCAPES_BUILD_CONTEXT: %s" % text, [text])


def _is_build_artifact(path):
    """True for interpreter/build caches that are not part of the source."""
    path = Path(path)
    return _is_bytecode(path) or path.name == ".DS_Store"


def _check_clean_build_file(path):
    if path.is_symlink():
        raise DeliveryIdentityError(
            "BUILD_CONTEXT_SYMLINK_NOT_SUPPORTED: %s" % display_path(path))
    if path.name in FORBIDDEN_NAMES or _is_forbidden_path(path.name):
        raise ForbiddenCopyError(
            "DOCKERFILE_COPY_FORBIDDEN_NAME: %s" % display_path(path),
            [display_path(path)])


# ---------------------------------------------------------------------------
# pristine official SDK
# ---------------------------------------------------------------------------

def sdk_pristine_relative_paths(sdk_dir=SDK_DIR):
    """Official SDK 1.0.2 files: ``**/*.py`` + ``pyproject.toml`` + ``HARNESS_SDK.md``."""
    sdk_dir = Path(sdk_dir)
    required = []
    for path in sorted(sdk_dir.rglob("*.py"), key=lambda item: item.as_posix()):
        if path.is_file():
            required.append(path)
    for name in SDK_PRISTINE_PATTERNS[1:]:
        candidate = sdk_dir / name
        if candidate.is_file():
            required.append(candidate)
    return sorted({repo_relative(path) for path in required})


def sdk_file_hashes(sdk_dir=SDK_DIR):
    return {path: sha256_file(REPO_ROOT / path)
            for path in sdk_pristine_relative_paths(sdk_dir)}


def pristine_archive_path():
    override = os.environ.get(PRISTINE_ARCHIVE_ENV)
    if override:
        return Path(override).expanduser()
    return DEFAULT_PRISTINE_ARCHIVE


def sdk_pristine_from_archive(archive):
    archive = Path(archive)
    _require(archive.is_file(),
             "SDK_PRISTINE_ARCHIVE_MISSING: %s (set %s)"
             % (archive, PRISTINE_ARCHIVE_ENV))
    files = {}
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            if member.is_dir() or not member.filename.startswith(PRISTINE_MEMBER_PREFIX):
                continue
            relative = member.filename[len(PRISTINE_MEMBER_PREFIX):]
            if not _is_pristine_member(relative):
                continue
            files["platform_sdk/sdk/" + relative] = sha256_bytes(handle.read(member))
    _require(files, "SDK_PRISTINE_ARCHIVE_EMPTY: %s" % archive)
    return dict(sorted(files.items()))


def _is_pristine_member(relative):
    text = str(relative).replace("\\", "/")
    if text.endswith(".py"):
        return True
    return text in SDK_PRISTINE_PATTERNS[1:]


def archive_provenance(archive):
    archive = Path(archive)
    return {
        "archive_name": archive.name,
        "archive_sha256": sha256_file(archive),
        "member_prefix": PRISTINE_MEMBER_PREFIX,
        "evidence_location": PRISTINE_ARCHIVE_EVIDENCE + "/" + archive.name,
        "note": ("sha256 期望值由首轮送测源码 zip 内的官方 SDK 文件计算；"
                 "--check 只与当前工作区文件逐项比较，不访问外部归档"),
    }


def resolve_pristine_files(existing_manifest=None):
    """Pick the pristine SDK pins for --write without ever inventing hashes."""
    archive = pristine_archive_path()
    if archive.is_file():
        from_archive = sdk_pristine_from_archive(archive)
        current = sdk_file_hashes()
        _require(from_archive == current,
                 "SDK_PRISTINE_MISMATCH: working tree platform_sdk/sdk differs "
                 "from the first-round archive; official SDK must stay untouched\n"
                 + _describe_map_difference(from_archive, current))
        return from_archive, archive_provenance(archive)
    if existing_manifest is not None:
        pinned = (existing_manifest.get("sdk_pristine") or {}).get("files") or {}
        if pinned:
            current = sdk_file_hashes()
            _require(pinned == current,
                     "SDK_PRISTINE_MISMATCH: working tree platform_sdk/sdk differs "
                     "from the pinned expectations in delivery-identity.json\n"
                     + _describe_map_difference(pinned, current))
            provenance = (existing_manifest.get("sdk_pristine") or {}).get("provenance")
            return dict(sorted(pinned.items())), provenance
    raise DeliveryIdentityError(
        "SDK_PRISTINE_SOURCE_UNAVAILABLE: provide the first-round SDK zip via "
        "%s or an existing delivery-identity.json" % PRISTINE_ARCHIVE_ENV)


def _describe_map_difference(expected, actual, limit=8):
    lines = []
    for path in sorted(set(expected) - set(actual))[:limit]:
        lines.append("  missing: %s" % path)
    for path in sorted(set(actual) - set(expected))[:limit]:
        lines.append("  unrecorded: %s" % path)
    for path in sorted(k for k in set(expected) & set(actual) if expected[k] != actual[k])[:limit]:
        lines.append("  changed: %s %s -> %s"
                     % (path, _sha_prefix(expected[path]), _sha_prefix(actual[path])))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Git state (read-only; never writes, never commits)
# ---------------------------------------------------------------------------

def _git(repo_root, *arguments):
    try:
        return subprocess.run(
            ["git", *arguments], cwd=str(repo_root), capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(repo_root=REPO_ROOT):
    """Truthful version-control identity; never fabricates a commit."""
    inside = _git(repo_root, "rev-parse", "--is-inside-work-tree")
    if inside is None or inside.returncode != 0:
        return {"status": "not_a_git_checkout", "commit": None,
                "note": "no Git work tree found; identity cannot be versioned"}
    head = _git(repo_root, "rev-parse", "--verify", "HEAD")
    if head is not None and head.returncode == 0:
        commit = head.stdout.strip()
        tracked = _git(repo_root, "ls-files")
        count = 0
        if tracked is not None and tracked.returncode == 0:
            count = len([line for line in tracked.stdout.splitlines() if line.strip()])
        return {"status": "tracked", "commit": commit, "tracked_file_count": count,
                "note": "HEAD commit recorded verbatim; the manifest is committed with it"}
    return {"status": "unversioned_no_commits", "commit": None, "tracked_file_count": 0,
            "note": ("本仓 main 尚无提交、文件未跟踪；Git 不能恢复可信历史，"
                     "本轮只做可版本化审查，不 add/commit/push")}


# ---------------------------------------------------------------------------
# manifest assembly
# ---------------------------------------------------------------------------

def _entry_section(dockerfile):
    submission_source = _read_text(PACKAGE_DIR / "contest_submission.py")
    submission_origin = "platform_sdk/contest_submission.py"
    tasks = _module_assignment(submission_source, "TASKS", submission_origin)
    predict_argv = _module_assignment(submission_source, "PREDICT_ARGV", submission_origin)
    decision_limit = _module_assignment(
        submission_source, "DECISION_TOKEN_LIMIT", submission_origin)
    if tuple(tasks) != ("classification", "regression"):
        raise ContractViolationError(
            "SUBMISSION_TASKS_VIOLATION: %r" % (list(tasks),))
    if tuple(predict_argv) != tuple(EXPECTED_ENTRYPOINT) + ("predict",):
        raise ContractViolationError(
            "SUBMISSION_PREDICT_ARGV_VIOLATION: %r" % (list(predict_argv),))
    if decision_limit != EXPECTED_DECISION_TOKEN_LIMIT:
        raise ContractViolationError(
            "SUBMISSION_DECISION_TOKEN_LIMIT_VIOLATION: %r" % (decision_limit,))
    protocol_source = _read_text(SDK_DIR / "contest_harness" / "protocol.py")
    protocol_origin = "platform_sdk/sdk/contest_harness/protocol.py"
    protocol = _module_assignment(protocol_source, "PROTOCOL", protocol_origin)
    sdk_name = _module_assignment(protocol_source, "SDK_NAME", protocol_origin)
    sdk_version = _module_assignment(protocol_source, "SDK_VERSION", protocol_origin)
    model_access = _module_assignment(protocol_source, "MODEL_ACCESS", protocol_origin)
    if protocol != EXPECTED_PROTOCOL:
        raise ContractViolationError("SDK_PROTOCOL_VIOLATION: %r" % (protocol,))
    if sdk_name != EXPECTED_SDK_NAME:
        raise ContractViolationError("SDK_NAME_VIOLATION: %r" % (sdk_name,))
    if sdk_version != EXPECTED_SDK_VERSION:
        raise ContractViolationError("SDK_VERSION_VIOLATION: %r" % (sdk_version,))
    if dockerfile["submission_default"] != EXPECTED_SUBMISSION_DEFAULT:
        raise ContractViolationError(
            "DOCKERFILE_SUBMISSION_DEFAULT_VIOLATION: %r"
            % (dockerfile["submission_default"],))
    build_command = (
        "docker build --network none --provenance=false --sbom=false "
        "--platform linux/amd64 -t <local-tag> platform_sdk")
    return {
        "formal_entrypoint": list(dockerfile["entrypoint"]),
        "commands": list(EXPECTED_COMMANDS),
        "command_lines": {
            command: " ".join(dockerfile["entrypoint"]) + " " + command
            for command in EXPECTED_COMMANDS
        },
        "cmd_default": list(dockerfile["default_command"]),
        "submission": {
            "env": "CONTEST_SUBMISSION",
            "default": dockerfile["submission_default"],
            "module": "platform_sdk/contest_submission.py",
            "required_attributes": ["train", "predict"],
            "declared_tasks": list(tasks),
        },
        "protocol": protocol,
        "model_access": model_access,
        "sdk": {
            "name": sdk_name,
            "version": sdk_version,
            "package": "platform_sdk/sdk",
        },
        "image": {
            "dockerfile": "platform_sdk/Dockerfile",
            "dockerfile_sha256": dockerfile["sha256"],
            "build_context": "platform_sdk",
            "build_command": build_command,
            "base_image": {
                "arg": dockerfile["base_image_arg"],
                "default": dockerfile["base_image_default"],
            },
            "image_id_recorded_here": False,
            "copy_source_ignored_artifacts": ["__pycache__/", "*.py[cod]",
                                              ".DS_Store"],
            "build_context_note": (
                "构建前应保证 platform_sdk 工作区无 __pycache__/字节码，"
                "或由 .dockerignore 排除；它们不属于源码身份"),
            "note": ("本清单只记录可重建的构建入口与 base image tag；"
                     "image ID / docker save tar digest / docker tag 是不同身份，"
                     "由实际构建后的证据单独记录，不在此伪造"),
        },
        "predict_argv": list(predict_argv),
    }


def _policy_section(dockerfile):
    submission_source = _read_text(PACKAGE_DIR / "contest_submission.py")
    submission_origin = "platform_sdk/contest_submission.py"
    strategy_source = _read_text(PACKAGE_DIR / "training_strategy.py")
    strategy_origin = "platform_sdk/training_strategy.py"
    training_switch = _environment_switch(
        submission_source, "CONTEST_TRAINING_POLICY", submission_origin,
        ALLOWED_TRAINING_POLICIES, EXPECTED_POLICY_DEFAULT)
    thinking_switch = _environment_switch(
        strategy_source, "CONTEST_STRATEGY_THINKING", strategy_origin,
        ("0", "1"), EXPECTED_THINKING_DEFAULT)
    recipe_switch = _environment_switch(
        submission_source, "CONTEST_GAS_RECIPE", submission_origin,
        ALLOWED_GAS_RECIPES, EXPECTED_GAS_RECIPE_DEFAULT)
    history_switch = _environment_switch(
        submission_source, "CONTEST_GAS_HISTORY", submission_origin,
        ALLOWED_GAS_HISTORIES, EXPECTED_GAS_HISTORY_DEFAULT)
    decision_limit = _module_assignment(
        submission_source, "DECISION_TOKEN_LIMIT", submission_origin)
    if decision_limit != EXPECTED_DECISION_TOKEN_LIMIT:
        raise ContractViolationError(
            "SOURCE_DECISION_TOKEN_LIMIT_VIOLATION: %r" % (decision_limit,))
    for source, origin, token in (
            (submission_source, submission_origin, "recommend_training("),
            (strategy_source, strategy_origin, "def recommend_training(")):
        if token not in source:
            raise DeliveryIdentityError(
                "SOURCE_STRATEGY_ENTRY_MISSING: %s" % origin)
    training_policy = {
        "env": training_switch["env"],
        "default": training_switch["default"],
        "allowed": training_switch["allowed"],
        "read_at": training_switch["read_at"],
        "default_evidence": training_switch["default_evidence"],
        "strategy_source": "platform_sdk/training_strategy.py:recommend_training",
        "image_arg": {
            "name": dockerfile["policy_arg"],
            "default": dockerfile["policy_arg_default"],
            "wired_to": "CONTEST_TRAINING_POLICY",
        },
        "meaning": ("legacy: 每轮固定小步续训后按确定性守卫选产物；"
                    "qwen: 训练前先做公开证据漂移诊断，可 WAIT 无训练"),
    }
    strategy_thinking = {
        "env": thinking_switch["env"],
        "default": thinking_switch["default"],
        "default_requested": thinking_switch["default_requested"],
        "allowed_values": thinking_switch["allowed"],
        "read_at": thinking_switch["read_at"],
        "default_evidence": thinking_switch["default_evidence"],
        "note": ("默认 0=不请求思考；策略 smoke 显式传 1 时与默认不同，"
                 "且 requested 不等于 Gateway 实际生效"),
    }
    gas_recipe = {
        "env": recipe_switch["env"],
        "default": recipe_switch["default"],
        "allowed": recipe_switch["allowed"],
        "read_at": recipe_switch["read_at"],
        "default_evidence": recipe_switch["default_evidence"],
        "meaning": ("legacy: 第一轮已验收训练路线（默认，行为不变）；"
                    "r6_boundary_hard: 迁移的R6配方（含冻结先验校准）；"
                    "r6_boundary_hard_nocalib: 仅训练机制的消融臂"),
        "frozen_in": "platform_sdk/baselines/configs/A.json:training_recipes",
        "scope": "仅数据集 A；B/C 始终使用 legacy 配方",
    }
    gas_history = {
        "env": history_switch["env"],
        "default": history_switch["default"],
        "allowed": history_switch["allowed"],
        "read_at": history_switch["read_at"],
        "default_evidence": history_switch["default_evidence"],
        "meaning": ("off: 默认关闭，不读取任何历史池、不额外携带候选文件，"
                    "训练/决策行为与第一轮及第二轮验收一致；"
                    "state: 通过 rnd.state_workspace + gas_history 池恢复历轮平台"
                    "下发的 /data/train 行，合并池写入 state 工作区并在候选 code_paths 中"
                    "携带 pool.npz/manifest.json，供下一轮 state 缺失时父产物回退"),
        "frozen_in": "platform_sdk/baselines/configs/A.json:history_replay",
        "implementation": "platform_sdk/baselines/history.py",
        "scope": "仅数据集 A；B/C 即使设置该开关也不生效",
        "causal_note": ("池只含平台下发的 /data/train 公开投影行；不含 validation/test "
                        "标签、未来标签或本地研究历史文件"),
    }
    submission_tree = ast.parse(submission_source, filename=submission_origin)
    steps_env = _module_assignment(submission_source, "STEPS_ENV", submission_origin)
    if steps_env != EXPECTED_STEPS_ENV:
        raise ContractViolationError(
            "SOURCE_STEPS_ENV_VIOLATION: %r" % (steps_env,))
    steps_off = _module_assignment(submission_source, "STEPS_OFF", submission_origin)
    if steps_off != EXPECTED_STEPS_OFF:
        raise ContractViolationError(
            "SOURCE_STEPS_DEFAULT_VIOLATION: %r" % (steps_off,))
    steps_symbol = _symbol_for_environment(submission_tree, submission_source,
                                           steps_env)
    if not steps_symbol:
        raise DeliveryIdentityError(
            "SOURCE_ENV_SYMBOL_MISSING: %s:%s" % (submission_origin, steps_env))
    for token in ("def step_preset_for(", "def round_policy():"):
        if token not in submission_source:
            raise DeliveryIdentityError(
                "SOURCE_ENTRY_MISSING: %s:%s" % (submission_origin, token))
    registered_presets = {}
    for name in CONFIG_NAMES:
        config_path = PACKAGE_DIR / "baselines" / "configs" / (name + ".json")
        try:
            payload = json.loads(_read_text(config_path))
        except ValueError as exc:
            raise DeliveryIdentityError(
                "CONFIG_INVALID_JSON: %s" % display_path(config_path)) from exc
        normalised = {}
        for preset_name, preset in sorted((payload.get("step_presets") or {}).items()):
            if not isinstance(preset, dict):
                raise DeliveryIdentityError(
                    "CONFIG_STEP_PRESET_INVALID: %s:%s"
                    % (display_path(config_path), preset_name))
            normalised[preset_name] = {"epochs": preset.get("epochs"),
                                       "learning_rate": preset.get("learning_rate")}
        if normalised != EXPECTED_STEP_PRESETS[name]:
            raise ContractViolationError(
                "SOURCE_STEP_PRESETS_VIOLATION: %s %r != %r"
                % (name, normalised, EXPECTED_STEP_PRESETS[name]))
        registered_presets[name] = normalised
    budget_source = _read_text(PACKAGE_DIR / R17_BUDGET_MODULE)
    budget_origin = "platform_sdk/" + R17_BUDGET_MODULE
    budget_schema = _module_assignment(budget_source, "SCHEMA", budget_origin)
    budget_version = _module_assignment(budget_source, "POLICY_VERSION", budget_origin)
    if budget_schema != EXPECTED_BUDGET_SCHEMA:
        raise ContractViolationError(
            "SOURCE_BUDGET_SCHEMA_VIOLATION: %r" % (budget_schema,))
    if budget_version != EXPECTED_BUDGET_POLICY_VERSION:
        raise ContractViolationError(
            "SOURCE_BUDGET_VERSION_VIOLATION: %r" % (budget_version,))
    if "token_budget_policy" not in submission_source:
        raise DeliveryIdentityError(
            "SOURCE_ROUND_POLICY_BUDGET_MISSING: %s" % submission_origin)
    training_steps = {
        "env": steps_env,
        "default": steps_off,
        "read_at": "%s:%s" % (submission_origin, steps_symbol),
        "default_evidence": ("unset value resolved to STEPS_OFF by "
                             "'STEPS_OFF if raw is None else raw'"),
        "meaning": ("off: 默认，B/C/A 均保持 R16 legacy 续训强度；"
                    "r17_default: 读取对应 profile 的 numbers-only step_presets "
                    "覆盖续训 epochs/learning_rate（不含采样/加权/校准机制）"),
        "frozen_in": "platform_sdk/baselines/configs/{A,C}.json:step_presets",
        "registered_presets": registered_presets,
        "scope": "A/C 登记 r17_default；B 未登记，设置该变量也不会改变 B 的 legacy 续训",
        "deployment": ("R17 候选镜像由 build_r17_candidate.py 以追加的 Dockerfile "
                       "ENV 显式打开 r17_default；platform_sdk/Dockerfile 保持 "
                       "unset=off 的 legacy 默认"),
        "resolver": "platform_sdk/contest_submission.py:step_preset_for",
    }
    token_budget = {
        "module": budget_origin,
        "schema": budget_schema,
        "policy_version": budget_version,
        "read_at": ("platform_sdk/r17_budget.py:analysis_limit / "
                    "platform_sdk/r17_budget.py:decision_limit"),
        "callers": {
            "analysis": "platform_sdk/training_strategy.py:recommend_training",
            "decision": "platform_sdk/contest_submission.py:decision",
        },
        "recorded_in": ("platform_sdk/contest_submission.py:round_policy "
                        "(token_budget_policy)"),
        "hard_limit": ("rnd.max_output_tokens（本轮授权上限）为硬限制，"
                       "请求永不超过它；未授权时退化为本模块 ceiling"),
        "replaces": ("R11-R16 的自设软上限 analysis min(1024, …) 与 "
                     "decision min(256, …)；DECISION_TOKEN_LIMIT 仅作历史常量保留"),
        "gateway_evidence": ("REAL_GATEWAY 2026-11-20: "
                            "sampling_max_tokens=65536 "
                            "(r17_budget.GATEWAY_SAMPLING_MAX_TOKENS)"),
    }
    return {
        "training_policy": training_policy,
        "strategy_thinking": strategy_thinking,
        "gas_recipe": gas_recipe,
        "gas_history": gas_history,
        "training_steps": training_steps,
        "token_budget": token_budget,
        "decision_token_limit": {
            "name": "DECISION_TOKEN_LIMIT",
            "value": decision_limit,
            "read_at": "platform_sdk/contest_submission.py:DECISION_TOKEN_LIMIT",
            "effective_request": (
                "historical R11-R16 cap only: R17 requests the decision budget from "
                "r17_budget.decision_limit(rnd, ...) and never caps it with this "
                "constant; the host authorisation rnd.max_output_tokens remains the "
                "hard limit"),
            "r17_note": ("DECISION_TOKEN_LIMIT=256 is kept as a re-readable history "
                         "constant (pinned by tests), not as a live request cap"),
        },
        "consistency": {
            "source_training_policy_default": training_switch["default"],
            "dockerfile_training_policy_arg_default": dockerfile["policy_arg_default"],
            "source_strategy_thinking_default": thinking_switch["default"],
            "source_gas_recipe_default": recipe_switch["default"],
            "source_gas_history_default": history_switch["default"],
            "source_training_steps_default": steps_off,
        },
    }


def _identity_kinds():
    return {
        "note": ("镜像 tag、docker image ID、docker save tar digest、"
                 "checkpoint 字节 sha256、源码文件 sha256 是不同身份，不可互换"),
        "kinds": {
            "source_sha256": {
                "unit": "文件字节的 sha256 十六进制摘要",
                "scope": ("进入镜像的 runtime 源文件与官方 SDK 文件；"
                          "对应 source_files / sdk_pristine.files"),
                "source_of_truth": "按当前工作区文件内容重算",
                "produced_by": "sha256(file.read_bytes())",
                "not_interchangeable_with": ["git commit", "image_id", "tar_digest"],
            },
            "dependency_lock": {
                "unit": "依赖声明文件的 sha256",
                "scope": "requirements.lock.txt 与 platform_sdk/sdk/pyproject.toml",
                "source_of_truth": "文件内容；不复制整份依赖",
                "produced_by": "sha256(file.read_bytes())",
                "not_interchangeable_with": ["已安装 wheel 集合", "base image ID"],
            },
            "image_id": {
                "unit": "docker 构建产物的内容身份（local image ID / repo digest）",
                "scope": "实际构建出的镜像；本清单只记录 Dockerfile 与 base image tag 入口",
                "source_of_truth": "实际 docker build 后的证据记录",
                "produced_by": "构建证据（由构建执行者记录）",
                "not_interchangeable_with": [
                    "docker tag（可变名字）", "docker save tar digest",
                    "source_sha256", "checkpoint_sha256"],
                "recorded_here": False,
            },
            "config_sha256": {
                "unit": "baselines 配置文件的 sha256",
                "scope": "platform_sdk/baselines/configs/{A,B,C}.json 及其关键字段",
                "source_of_truth": "配置文件内容",
                "produced_by": "sha256(file.read_bytes())",
                "not_interchangeable_with": ["source_sha256 整体", "image_id"],
            },
            "checkpoint_sha256": {
                "unit": "checkpoint.npz 文件字节的 sha256",
                "scope": "运行时模型产物；由 SDK 在轮次中校验，属于运行状态而非交付源码",
                "source_of_truth": "checkpoint 文件字节；跨 OS 的 ZIP 元数据差异需固定 create_system",
                "produced_by": "sha256(checkpoint.read_bytes())",
                "not_interchangeable_with": ["image_id", "tar_digest", "source_sha256"],
                "recorded_here": False,
            },
        },
    }


def _config_section():
    configs = {}
    for name in CONFIG_NAMES:
        path = PACKAGE_DIR / "baselines" / "configs" / (name + ".json")
        _require(path.is_file(), "CONFIG_MISSING: %s" % display_path(path))
        try:
            payload = json.loads(_read_text(path))
        except ValueError as exc:
            raise DeliveryIdentityError(
                "CONFIG_INVALID_JSON: %s" % display_path(path)) from exc
        if not isinstance(payload, dict):
            raise DeliveryIdentityError("CONFIG_NOT_OBJECT: %s" % display_path(path))
        profile = payload.get("profile")
        task = payload.get("task")
        if profile != name:
            raise DeliveryIdentityError(
                "CONFIG_PROFILE_MISMATCH: %s profile=%r" % (display_path(path), profile))
        if task not in ("classification", "regression"):
            raise DeliveryIdentityError(
                "CONFIG_TASK_INVALID: %s task=%r" % (display_path(path), task))
        target_unit = payload.get("target_unit")
        _require(target_unit is None or isinstance(target_unit, str),
                 "CONFIG_TARGET_UNIT_INVALID: %s" % display_path(path))
        configs[repo_relative(path)] = {
            "sha256": sha256_file(path),
            "profile": profile,
            "task": task,
            "target_unit": target_unit,
        }
    return dict(sorted(configs.items()))


def _dependency_section():
    lock_path = REPO_ROOT / "requirements.lock.txt"
    _require(lock_path.is_file(), "DEPENDENCY_LOCK_MISSING: requirements.lock.txt")
    pyproject_path = SDK_DIR / "pyproject.toml"
    _require(pyproject_path.is_file(), "SDK_PYPROJECT_MISSING")
    try:
        pyproject = tomllib.loads(_read_text(pyproject_path))
    except tomllib.TOMLDecodeError as exc:
        raise DeliveryIdentityError("SDK_PYPROJECT_INVALID") from exc
    project = pyproject.get("project") or {}
    sdk_dependency = {
        "path": "platform_sdk/sdk/pyproject.toml",
        "sha256": sha256_file(pyproject_path),
        "name": project.get("name"),
        "version": project.get("version"),
        "dependencies": list(project.get("dependencies") or []),
    }
    if sdk_dependency["name"] != "contest-harness":
        raise ContractViolationError(
            "SDK_PYPROJECT_NAME_VIOLATION: %r" % (sdk_dependency["name"],))
    if sdk_dependency["version"] != EXPECTED_SDK_VERSION:
        raise ContractViolationError(
            "SDK_PYPROJECT_VERSION_VIOLATION: %r" % (sdk_dependency["version"],))
    return {
        "requirements_lock": {
            "path": "requirements.lock.txt",
            "sha256": sha256_file(lock_path),
            "role": ("主环境依赖锁（研究链 / deploy 基础镜像构建输入）；"
                     "platform_sdk 镜像的依赖来自 BASE_IMAGE，不直接安装该文件"),
        },
        "sdk_pyproject": sdk_dependency,
        "note": "只记录依赖声明身份，不复制整份依赖；实际安装结果属于 base image",
    }


def _exclusions_section():
    return {
        "policy": ("清单只收录进入镜像的源码、官方 SDK 文件、依赖声明、配置与"
                   "Git 身份；数据、历史实验制品、动态输出、密钥永不进入清单"),
        "forbidden_prefixes": list(FORBIDDEN_PREFIXES),
        "forbidden_names": list(FORBIDDEN_NAMES),
        "forbidden_globs": list(FORBIDDEN_GLOBS),
        "no_host_absolute_paths": True,
        "no_timestamps": True,
        "checked_sections": [
            "source_files", "config_files",
            "dependency.requirements_lock", "dependency.sdk_pyproject",
            "sdk_pristine.files",
        ],
    }


def build_manifest(pristine_files, pristine_provenance=None, *, git_provenance=None):
    """Deterministically assemble the identity manifest for the current tree.

    ``pristine_files`` are the pinned official-SDK hashes ("platform_sdk/sdk/"
    repository paths).  ``--check`` passes the values stored in the manifest so
    that a changed SDK file is reported as drift; ``--write`` passes values
    freshly derived from the first-round archive (or the existing manifest when
    the archive is unavailable). A supplied git_provenance preserves the Git
    state at historical delivery creation during a source check.
    """
    dockerfile = read_dockerfile()
    source_files = resolve_copy_files(dockerfile["copy"])
    for required in ("platform_sdk/sdk/template/harness.py",
                     "platform_sdk/contest_submission.py",
                     "platform_sdk/sdk/contest_harness/__init__.py"):
        if required not in source_files:
            raise ContractViolationError(
                "IMAGE_ENTRY_SOURCE_NOT_COPIED: %s" % required)
    sdk_files = dict(sorted(pristine_files.items()))
    if len(sdk_files) != SDK_PRISTINE_FILE_COUNT:
        raise ContractViolationError(
            "SDK_PRISTINE_FILE_COUNT_VIOLATION: %d != %d"
            % (len(sdk_files), SDK_PRISTINE_FILE_COUNT))
    manifest = {
        "schema": SCHEMA,
        "purpose": ("唯一正式交付入口的确定性身份清单：不含时间戳、数据、"
                    "历史实验制品、密钥与动态输出"),
        "entry": _entry_section(dockerfile),
        "policy": _policy_section(dockerfile),
        "identity_kinds": _identity_kinds(),
        "dependency": _dependency_section(),
        "config_files": _config_section(),
        "source_files": source_files,
        "sdk_pristine": {
            "expected_version": EXPECTED_SDK_VERSION,
            "required_patterns": list(SDK_PRISTINE_PATTERNS),
            "file_count": len(sdk_files),
            "provenance": pristine_provenance,
            "files": sdk_files,
        },
        "git": git_state() if git_provenance is None else git_provenance,
        "exclusions": _exclusions_section(),
    }
    return manifest


def render_manifest(manifest):
    return json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"


def load_manifest(manifest_path=MANIFEST_PATH):
    manifest_path = Path(manifest_path)
    _require(manifest_path.is_file(),
             "MANIFEST_MISSING: %s (intentional releases run --write once)"
             % display_path(manifest_path))
    try:
        manifest = json.loads(_read_text(manifest_path))
    except ValueError as exc:
        raise DeliveryIdentityError(
            "MANIFEST_INVALID_JSON: %s" % display_path(manifest_path)) from exc
    if not isinstance(manifest, dict):
        raise DeliveryIdentityError("MANIFEST_NOT_OBJECT")
    return manifest


def write_manifest(manifest, manifest_path=MANIFEST_PATH):
    manifest_path = Path(manifest_path)
    manifest_path.write_text(render_manifest(manifest), encoding="utf-8")
    return manifest_path


# ---------------------------------------------------------------------------
# validation / drift detection
# ---------------------------------------------------------------------------

def validate_manifest(manifest):
    """Static identity-policy validation (no dependency on the working tree)."""
    problems = []
    required_sections = (
        "schema", "entry", "policy", "identity_kinds", "dependency",
        "config_files", "source_files", "sdk_pristine", "git", "exclusions")
    for section in required_sections:
        if section not in manifest:
            problems.append("missing section: %s" % section)
    if manifest.get("schema") != SCHEMA:
        problems.append("unexpected schema: %r" % (manifest.get("schema"),))

    source_files = manifest.get("source_files") or {}
    if not isinstance(source_files, dict) or not source_files:
        problems.append("source_files must be a non-empty mapping")
        source_files = {}
    for path, digest in source_files.items():
        if _is_forbidden_path(path):
            problems.append("forbidden source_files entry: %s" % path)
        if not SHA256_RE.fullmatch(str(digest)):
            problems.append("invalid sha256 for source_files: %s" % path)

    config_files = manifest.get("config_files") or {}
    expected_configs = {"platform_sdk/baselines/configs/%s.json" % name
                        for name in CONFIG_NAMES}
    if set(config_files) != expected_configs:
        problems.append("config_files keys differ from A/B/C: %r"
                        % sorted(config_files))
    for path, record in config_files.items():
        if not isinstance(record, dict) or not SHA256_RE.fullmatch(str(record.get("sha256"))):
            problems.append("invalid config record: %s" % path)

    sdk = manifest.get("sdk_pristine") or {}
    sdk_files = sdk.get("files") or {}
    if sdk.get("expected_version") != EXPECTED_SDK_VERSION:
        problems.append("unexpected sdk_pristine.expected_version: %r"
                        % (sdk.get("expected_version"),))
    if len(sdk_files) != SDK_PRISTINE_FILE_COUNT:
        problems.append("sdk_pristine file_count mismatch: %d != %d"
                        % (len(sdk_files), SDK_PRISTINE_FILE_COUNT))
    if sdk.get("file_count") != len(sdk_files):
        problems.append("sdk_pristine.file_count inconsistent with files")
    for path, digest in sdk_files.items():
        if not path.startswith("platform_sdk/sdk/"):
            problems.append("sdk_pristine path outside platform_sdk/sdk: %s" % path)
        if not SHA256_RE.fullmatch(str(digest)):
            problems.append("invalid sha256 for sdk_pristine: %s" % path)

    dependency = manifest.get("dependency") or {}
    for key, expected_path in (
            ("requirements_lock", "requirements.lock.txt"),
            ("sdk_pyproject", "platform_sdk/sdk/pyproject.toml")):
        record = dependency.get(key) or {}
        if record.get("path") != expected_path:
            problems.append("dependency.%s path mismatch: %r"
                            % (key, record.get("path")))
        if not SHA256_RE.fullmatch(str(record.get("sha256"))):
            problems.append("invalid dependency sha256: %s" % key)

    entry = manifest.get("entry") or {}
    if entry.get("formal_entrypoint") != list(EXPECTED_ENTRYPOINT):
        problems.append("entry.formal_entrypoint changed: %r"
                        % (entry.get("formal_entrypoint"),))
    if entry.get("commands") != list(EXPECTED_COMMANDS):
        problems.append("entry.commands changed: %r" % (entry.get("commands"),))
    image = entry.get("image") or {}
    if image.get("image_id_recorded_here") is not False:
        problems.append("entry.image must not claim a recorded image id")

    git = manifest.get("git") or {}
    if git.get("status") not in ("unversioned_no_commits", "tracked",
                                 "not_a_git_checkout"):
        problems.append("unexpected git status: %r" % (git.get("status"),))
    if git.get("status") == "unversioned_no_commits" and git.get("commit") is not None:
        problems.append("unversioned repository must not record a commit")
    if git.get("status") == "tracked" and not re.fullmatch(r"[0-9a-f]{40,64}",
                                                          str(git.get("commit"))):
        problems.append("tracked repository must record a commit hash")

    for label, value in _walk_leaves(manifest):
        if _is_forbidden_path(label.split(".")[-1]) and "forbidden" not in label:
            # only path-bearing sections are checked above; skip policy text
            continue
        if isinstance(value, str) and HOST_PATH_RE.match(value):
            problems.append("host absolute path in manifest: %s" % label)
        if "forbidden" not in label and re.search(
                r"(?i)(generated_at|written_at|updated_at|created_at)$", label):
            problems.append("timestamp-like key in manifest: %s" % label)
    return problems


def _runtime_import_requirements(source_files):
    """Local modules importable by the submission must exist inside the image."""
    problems = []
    submission_source = _read_text(PACKAGE_DIR / "contest_submission.py")
    required = set()
    try:
        tree = ast.parse(submission_source, filename="contest_submission.py")
    except SyntaxError as exc:
        raise DeliveryIdentityError(
            "SUBMISSION_SYNTAX_ERROR: %s" % exc) from exc
    for node in ast.walk(tree):
        roots = []
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots = [node.module.split(".")[0]]
        for root in roots:
            candidate_file = PACKAGE_DIR / (root + ".py")
            candidate_dirs = (PACKAGE_DIR / root, SDK_DIR / root)
            if candidate_file.is_file():
                required.add("platform_sdk/" + root + ".py")
                continue
            for candidate_dir in candidate_dirs:
                if candidate_dir.is_dir():
                    required.add(repo_relative(candidate_dir) + "/")
                    break
    missing = []
    for requirement in sorted(required):
        if requirement.endswith("/"):
            if not any(path.startswith(requirement) for path in source_files):
                missing.append("directory " + requirement)
        elif requirement not in source_files:
            missing.append("file " + requirement)
    if missing:
        problems.append(
            "image runtime import coverage incomplete: " + ", ".join(missing))
    return problems, len(required)


def dockerfile_copy_comparison(manifest):
    """Bidirectional coverage of source_files against the actual Dockerfile COPY."""
    problems = []
    try:
        instructions = parse_copy_instructions(_read_text(DOCKERFILE_PATH))
        copied = resolve_copy_files(instructions)
    except ForbiddenCopyError as exc:
        return None, list(exc.args), ["forbidden COPY source: %s" % exc]
    recorded = dict(manifest.get("source_files") or {})
    missing_from_image = sorted(set(recorded) - set(copied))
    unrecorded = sorted(set(copied) - set(recorded))
    changed = sorted(path for path in set(recorded) & set(copied)
                     if recorded[path] != copied[path])
    for path in missing_from_image:
        problems.append("listed source file is not COPYed into the image: %s" % path)
    for path in unrecorded:
        problems.append("image COPYs an unlisted source file: %s" % path)
    for path in changed:
        problems.append("COPYed source sha256 differs from manifest: %s" % path)
    summary = {"copied": len(copied), "recorded": len(recorded),
               "missing_from_image": len(missing_from_image),
               "unrecorded": len(unrecorded), "changed": len(changed)}
    return copied, problems, summary


def sdk_pristine_comparison(manifest):
    problems = []
    pinned = (manifest.get("sdk_pristine") or {}).get("files") or {}
    actual = sdk_file_hashes()
    for path in sorted(set(pinned) - set(actual)):
        problems.append("pinned official SDK file is missing: %s" % path)
    for path in sorted(set(actual) - set(pinned)):
        problems.append("official SDK has an unpinned file: %s" % path)
    for path in sorted(k for k in set(pinned) & set(actual) if pinned[k] != actual[k]):
        problems.append("official SDK file changed (must stay pristine): %s" % path)
    summary = {"pinned": len(pinned), "current": len(actual),
               "missing": len(set(pinned) - set(actual)),
               "unpinned": len(set(actual) - set(pinned)),
               "changed": len([k for k in set(pinned) & set(actual)
                               if pinned[k] != actual[k]])}
    return problems, summary


def diff_manifests(stored, generated):
    added, removed, changed = [], [], []

    def walk(old, new, path):
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted(set(old) | set(new), key=str):
                child = "%s.%s" % (path, key) if path else str(key)
                if key not in new:
                    removed.append((child, old[key]))
                elif key not in old:
                    added.append((child, new[key]))
                else:
                    walk(old[key], new[key], child)
        elif isinstance(old, list) and isinstance(new, list):
            for index in range(max(len(old), len(new))):
                child = "%s[%d]" % (path, index)
                if index >= len(new):
                    removed.append((child, old[index]))
                elif index >= len(old):
                    added.append((child, new[index]))
                else:
                    walk(old[index], new[index], child)
        elif old != new or type(old) is not type(new):
            changed.append((path, old, new))

    walk(stored, generated, "")
    return {"added": sorted(added), "removed": sorted(removed),
            "changed": sorted(changed)}


def check_manifest(manifest_path=MANIFEST_PATH):
    """Recompute and compare everything; returns a report dict (never writes)."""
    stored = load_manifest(manifest_path)
    report = {"ok": False, "problems": [], "drift": None, "generated": None,
              "coverage": None, "sdk": None, "stored": stored}
    problems = report["problems"]
    problems.extend(validate_manifest(stored))
    pristine = (stored.get("sdk_pristine") or {}).get("files")
    provenance = (stored.get("sdk_pristine") or {}).get("provenance")
    if not pristine:
        problems.append("stored manifest has no sdk_pristine pins; cannot check")
        return report
    # The pre-Git R18 delivery records its original provenance. The live HEAD
    # is captured separately from that historical manifest at baseline creation.
    stored_git = stored.get("git") or {}
    historical_git = (stored_git if stored_git.get("status") == "unversioned_no_commits"
                      else None)
    try:
        generated = build_manifest(pristine, provenance, git_provenance=historical_git)
    except (DeliveryIdentityError, ContractViolationError) as exc:
        problems.append("cannot recompute manifest from working tree: %s" % exc)
        return report
    report["generated"] = generated
    drift = diff_manifests(stored, generated)
    report["drift"] = drift
    for path, value in drift["added"]:
        problems.append("added: %s = %s" % (path, _short(value)))
    for path, value in drift["removed"]:
        problems.append("removed: %s (was %s)" % (path, _short(value)))
    for path, old, new in drift["changed"]:
        problems.append("changed: %s: %s -> %s" % (path, _short(old), _short(new)))
    try:
        _, coverage_problems, coverage = dockerfile_copy_comparison(stored)
    except DeliveryIdentityError as exc:
        problems.append("cannot verify Dockerfile COPY coverage: %s" % exc)
        coverage = None
    else:
        problems.extend(coverage_problems)
        if coverage is not None:
            try:
                import_problems, import_count = _runtime_import_requirements(
                    stored.get("source_files") or {})
            except DeliveryIdentityError as exc:
                problems.append("cannot verify runtime imports: %s" % exc)
                import_count = 0
            else:
                problems.extend(import_problems)
                coverage["runtime_local_modules"] = import_count
        report["coverage"] = coverage
    sdk_problems, sdk_summary = sdk_pristine_comparison(stored)
    problems.extend(sdk_problems)
    report["sdk"] = sdk_summary
    report["ok"] = not problems
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _summary_lines(report):
    stored = report["stored"]
    entry = stored.get("entry") or {}
    policy = stored.get("policy") or {}
    lines = []
    lines.append("schema: %s" % stored.get("schema"))
    lines.append(
        "entry: %s [%s]; submission=%s (%s); protocol=%s; sdk=%s %s"
        % (" ".join(entry.get("formal_entrypoint") or []),
           ", ".join(entry.get("commands") or []),
           (entry.get("submission") or {}).get("default"),
           (entry.get("submission") or {}).get("env"),
           entry.get("protocol"),
           (entry.get("sdk") or {}).get("name"),
           (entry.get("sdk") or {}).get("version")))
    training = (policy.get("training_policy") or {})
    thinking = (policy.get("strategy_thinking") or {})
    decision = (policy.get("decision_token_limit") or {})
    gas_recipe = (policy.get("gas_recipe") or {})
    gas_history = (policy.get("gas_history") or {})
    lines.append(
        "policy: CONTEST_TRAINING_POLICY=%s (allowed %s); "
        "CONTEST_STRATEGY_THINKING=%s; %s=%s; Dockerfile ARG %s=%s"
        % (training.get("default"), "|".join(training.get("allowed") or []),
           thinking.get("default"), decision.get("name"), decision.get("value"),
           (training.get("image_arg") or {}).get("name"),
           (training.get("image_arg") or {}).get("default")))
    lines.append(
        "policy: CONTEST_GAS_RECIPE=%s (allowed %s); CONTEST_GAS_HISTORY=%s "
        "(allowed %s)"
        % (gas_recipe.get("default"), "|".join(gas_recipe.get("allowed") or []),
           gas_history.get("default"), "|".join(gas_history.get("allowed") or [])))
    coverage = report.get("coverage")
    source_files = stored.get("source_files") or {}
    if coverage is None:
        lines.append("source_files: %d pinned; Dockerfile COPY coverage: unavailable"
                     % len(source_files))
    else:
        lines.append(
            "source_files: %d pinned; Dockerfile COPY coverage: %d copied, "
            "%d recorded, %d unrecorded, %d missing, %d changed"
            % (len(source_files), coverage["copied"], coverage["recorded"],
               coverage["unrecorded"], coverage["missing_from_image"],
               coverage["changed"]))
        lines.append("runtime_imports: %d local module requirement(s) present in image"
                     % coverage.get("runtime_local_modules", 0))
    sdk = report.get("sdk") or {}
    lines.append("sdk_pristine: %d files; %d unchanged, %d changed, %d missing, "
                 "%d unpinned"
                 % (sdk.get("current", 0),
                    sdk.get("current", 0) - sdk.get("changed", 0)
                    - sdk.get("missing", 0),
                    sdk.get("changed", 0), sdk.get("missing", 0),
                    sdk.get("unpinned", 0)))
    dependency = stored.get("dependency") or {}
    lines.append(
        "dependency: requirements.lock.txt sha256=%s; sdk/pyproject.toml sha256=%s"
        % (_sha_prefix((dependency.get("requirements_lock") or {}).get("sha256")),
           _sha_prefix((dependency.get("sdk_pyproject") or {}).get("sha256"))))
    configs = stored.get("config_files") or {}
    config_summary = ", ".join(
        "%s=%s/%s" % (path.rsplit("/", 1)[-1].removesuffix(".json"),
                      record.get("task"), record.get("sha256", "")[:8])
        for path, record in configs.items())
    lines.append("config_files: %d verified (%s)" % (len(configs), config_summary))
    git = stored.get("git") or {}
    lines.append("git: %s (commit: %s)" % (git.get("status"),
                                           git.get("commit") or "none"))
    return lines


def run_check(manifest_path=MANIFEST_PATH, print_report=True):
    report = check_manifest(manifest_path)
    if print_report:
        print("delivery identity check: %s" % display_path(manifest_path))
        for line in _summary_lines(report):
            print("  " + line)
        drift = report.get("drift") or {"added": [], "removed": [], "changed": []}
        print("  drift: added=%d removed=%d changed=%d"
              % (len(drift["added"]), len(drift["removed"]), len(drift["changed"])))
        if report["problems"]:
            print("FAILED: %d problem(s)" % len(report["problems"]))
            for problem in report["problems"]:
                print("  PROBLEM: " + problem)
        else:
            print("OK: delivery identity is consistent "
                  "(no drift, no timestamp, no forbidden entry)")
    return 0 if report["ok"] else 1


def run_write(manifest_path=MANIFEST_PATH, print_report=True):
    existing = None
    if Path(manifest_path).is_file():
        existing = load_manifest(manifest_path)
    pristine, provenance = resolve_pristine_files(existing)
    manifest = build_manifest(pristine, provenance)
    problems = validate_manifest(manifest)
    try:
        _, copy_problems, coverage = dockerfile_copy_comparison(manifest)
    except DeliveryIdentityError as exc:
        raise DeliveryIdentityError(
            "cannot verify Dockerfile COPY coverage: %s" % exc) from exc
    problems.extend(copy_problems)
    import_problems, import_count = _runtime_import_requirements(
        manifest.get("source_files") or {})
    problems.extend(import_problems)
    if problems:
        raise DeliveryIdentityError(
            "MANIFEST_INVALID: refusing to write an unverifiable manifest\n"
            + "\n".join("  " + problem for problem in problems[:10]))
    write_manifest(manifest, manifest_path)
    if print_report:
        print("written: %s" % display_path(manifest_path))
        print("  source_files: %d (COPY coverage %d/%d)"
              % (len(manifest["source_files"]), coverage["copied"],
                 coverage["recorded"]))
        print("  runtime_imports: %d local module requirement(s) covered"
              % import_count)
        print("  sdk_pristine: %d official SDK files pinned"
              % len(manifest["sdk_pristine"]["files"]))
        print("  git: %s" % manifest["git"]["status"])
        print("OK: deterministic manifest written (no timestamp)")
    return 0


def run_json(output_path, manifest_path=MANIFEST_PATH, print_report=True):
    existing = None
    if Path(manifest_path).is_file():
        existing = load_manifest(manifest_path)
    pristine, provenance = resolve_pristine_files(existing)
    manifest = build_manifest(pristine, provenance)
    output_path = Path(output_path)
    if str(output_path) == "-":
        sys.stdout.write(json.dumps(manifest, ensure_ascii=True, indent=2) + "\n")
    else:
        if output_path.parent and not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest(manifest, output_path)
        if print_report:
            print("json-written: %s" % display_path(output_path))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="delivery_identity.py",
        description="Frozen delivery identity manifest for the platform_sdk image.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true",
                        help="rewrite platform_sdk/delivery-identity.json "
                             "(intentional release action)")
    action.add_argument("--check", action="store_true",
                        help="recompute and fail on any drift (exit 1)")
    parser.add_argument("--json", metavar="PATH",
                        help="write the recomputed manifest to PATH ('-' = stdout)")
    args = parser.parse_args(argv)
    try:
        if args.check:
            code = run_check()
            if args.json:
                report = check_manifest()
                generated = report.get("generated")
                if generated is not None:
                    output_path = Path(args.json)
                    if str(output_path) == "-":
                        sys.stdout.write(json.dumps(generated, ensure_ascii=True, indent=2) + "\n")
                    else:
                        write_manifest(generated, output_path)
                        print("json-written (recomputed): %s" % display_path(output_path))
            return code
        if args.write:
            code = run_write()
            if args.json:
                run_json(args.json)
            return code
        if args.json:
            return run_json(args.json)
        parser.print_help(sys.stderr)
        print("ERROR: one of --write/--check/--json is required", file=sys.stderr)
        return 2
    except ForbiddenCopyError as exc:
        print("ERROR: forbidden Dockerfile COPY source: %s" % exc, file=sys.stderr)
        return 2
    except DeliveryIdentityError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
