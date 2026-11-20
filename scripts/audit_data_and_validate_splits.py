#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""智训引擎数据审计与切分配置校验脚本（只用 Python 标准库）。

第一阶段（audit）：
    以只读方式核对三套原始数据集，产出可复现的事实 JSON、逐文件哈希清单、
    unit->文件清单和 metadata_only 目录指纹。

第二阶段（validate）：
    按 ``配套材料/.../_work/split_config_schema.md`` 的契约校验
    ``configs/data_splits/*.json`` 与 ``configs/data_protocol.json``。

设计约束
--------
* 只用标准库（Python 3.8+），可在 Windows 本机 venv 与 Linux 上直接运行。
* 原始数据只读：只统计、只计算哈希，不修改、不移动、不复制、不下采样落盘。
* 数据根（--data-root > ZHIXUN_DATA_ROOT > 平台默认候选）与输出目录
  （--out-dir > ZHIXUN_AUDIT_DIR > <repo>/outputs/data_audit）均可覆盖；
  本机 D 盘路径只作为 Windows 默认候选值，Linux 环境必须显式提供。
* 可复现：事实文件（dataset_audit / file_inventory / manifest / digest）不含
  时间戳与绝对路径，重跑（哈希命中缓存）输出字节一致；运行元数据（命令、耗时、
  真实数据根、缓存命中数）只写入 ``audit.json``。
* 内容哈希与 metadata_only 指纹严格区分，字段名与说明都显式标注。

常用命令
--------
    python scripts/audit_data_and_validate_splits.py audit --hash-workers 8
    python scripts/audit_data_and_validate_splits.py validate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCRIPT_VERSION = "1.0.0"
AUDIT_SCHEMA_VERSION = "zxe-data-audit/1.0.0"
MANIFEST_SCHEMA_VERSION = "zxe-data-manifest/1.0.0"
DIGEST_SCHEMA_VERSION = "zxe-audit-digest/1.0.0"
VALIDATION_SCHEMA_VERSION = "zxe-validation/1.0.0"
HASH_CACHE_SCHEMA_VERSION = "zxe-hash-cache/1"
HASH_CHUNK_BYTES = 4 * 1024 * 1024
DEFAULT_HASH_WORKERS = 8

# 相对数据根的固定布局（与切分配置 data_source.source_subdir 的取值保持一致）
GAS_SUBDIR = "gas+sensor+array+drift+dataset/Dataset"
BEARING_SUBDIR = "XJTU-SY_Bearing_Datasets"
CMAPSS_SUBDIR = "CMAPSSData"

# 仅作为 Windows 本机默认候选；可用 --data-root 或 ZHIXUN_DATA_ROOT 覆盖。
WINDOWS_DEFAULT_DATA_ROOT = r"D:\Users\1713810750\北京市“人工智能+”创新赛\数据集"
POSIX_DEFAULT_DATA_ROOT_CANDIDATES = ("/data", "/mnt/data")
DATA_ROOT_ENV = "ZHIXUN_DATA_ROOT"
AUDIT_DIR_ENV = "ZHIXUN_AUDIT_DIR"

BEARING_CSV_HEADER = "Horizontal_vibration_signals,Vertical_vibration_signals"
BEARING_COLUMNS = 2
BEARING_ROWS_PER_FILE = 32768
CMAPSS_TOTAL_COLUMNS = 26
CMAPSS_SENSOR_COLUMNS = 21
CMAPSS_SETTING_COLUMNS = 3

# XJTU-SY 公开说明（转写自本机 PDF：Introduction_to_XJTU-SY_Bearing_Dataset.pdf）
# 仅登记为“公开说明”，逐时间窗标签需另行定义，不能从该表直接得到。
XJTU_PUBLIC_SPEC = {
    "source": "XJTU-SY_Bearing_Datasets/Introduction_to_XJTU-SY_Bearing_Dataset.pdf",
    "sampling_frequency_hz": 25600,
    "points_per_snapshot": 32768,
    "seconds_per_snapshot": 1.28,
    "sampling_period_minutes": 1,
    "tested_bearing_model": "LDK UER204",
    "conditions": {
        "35Hz12kN": {"speed_rpm": 2100, "radial_force_kN": 12},
        "37.5Hz11kN": {"speed_rpm": 2250, "radial_force_kN": 11},
        "40Hz10kN": {"speed_rpm": 2400, "radial_force_kN": 10},
    },
}
XJTU_PUBLIC_BEARING_TABLE = {
    "Bearing1_1": {"files": 123, "lifetime": "2 h 3 min", "fault_element": "Outer race"},
    "Bearing1_2": {"files": 161, "lifetime": "2 h 41 min", "fault_element": "Outer race"},
    "Bearing1_3": {"files": 158, "lifetime": "2 h 38 min", "fault_element": "Outer race"},
    "Bearing1_4": {"files": 122, "lifetime": "2 h 2 min", "fault_element": "Cage"},
    "Bearing1_5": {"files": 52, "lifetime": "52 min", "fault_element": "Inner race and outer race"},
    "Bearing2_1": {"files": 491, "lifetime": "8 h 11 min", "fault_element": "Inner race"},
    "Bearing2_2": {"files": 161, "lifetime": "2 h 41 min", "fault_element": "Outer race"},
    "Bearing2_3": {"files": 533, "lifetime": "8 h 53 min", "fault_element": "Cage"},
    "Bearing2_4": {"files": 42, "lifetime": "42 min", "fault_element": "Outer race"},
    "Bearing2_5": {"files": 339, "lifetime": "5 h 39 min", "fault_element": "Outer race"},
    "Bearing3_1": {"files": 2538, "lifetime": "42 h 18 min", "fault_element": "Outer race"},
    "Bearing3_2": {"files": 2496, "lifetime": "41 h 36 min", "fault_element": "Inner race, ball, cage and outer race"},
    "Bearing3_3": {"files": 371, "lifetime": "6 h 11 min", "fault_element": "Inner race"},
    "Bearing3_4": {"files": 1515, "lifetime": "25 h 15 min", "fault_element": "Inner race"},
    "Bearing3_5": {"files": 114, "lifetime": "1 h 54 min", "fault_element": "Outer race"},
}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    """数据根/目录缺失等环境错误（退出码 2）。"""


def now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def canonical_json_bytes(obj: Any) -> bytes:
    """稳定规范化：UTF-8、键排序、紧凑分隔符、无 NaN。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_of(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def write_json(path: Path, obj: Any) -> None:
    """UTF-8、ensure_ascii=False、缩进 2、键排序、LF、末尾换行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def rel_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def parse_lifetime_minutes(text: str) -> Optional[int]:
    """'2 h 3 min' -> 123; '52 min' -> 52; 解析失败返回 None。"""
    m = re.fullmatch(r"\s*(?:(\d+)\s*h)?\s*(?:(\d+)\s*min)?\s*", text)
    if not m or (m.group(1) is None and m.group(2) is None):
        return None
    return int(m.group(1) or 0) * 60 + int(m.group(2) or 0)


def percentile_sorted(sorted_vals: List[float], pct: float) -> Optional[float]:
    if not sorted_vals:
        return None
    n = len(sorted_vals)
    idx = int(-(-pct * n // 100)) - 1  # ceil(pct/100*n)-1
    idx = max(0, min(n - 1, idx))
    return sorted_vals[idx]


def summarize_numbers(values: Iterable[float]) -> Dict[str, Any]:
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return {"count": 0, "min": None, "max": None, "mean": None,
                "median": None, "p10": None, "p90": None}
    mid = n // 2
    median = vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2.0
    return {
        "count": n,
        "min": vals[0],
        "max": vals[-1],
        "mean": round(sum(vals) / n, 4),
        "median": round(median, 4),
        "p10": round(percentile_sorted(vals, 10.0), 4),
        "p90": round(percentile_sorted(vals, 90.0), 4),
    }


def summarize_ints(values: Iterable[int]) -> Dict[str, Any]:
    return summarize_numbers([float(v) for v in values])


def progress(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------


def resolve_data_root(cli_value: Optional[str]) -> Tuple[Path, str]:
    """优先命令行，其次环境变量，最后平台默认候选；全部不存在时报错。"""
    if cli_value:
        candidates = [(Path(cli_value).expanduser(), "cli")]
    elif os.environ.get(DATA_ROOT_ENV):
        candidates = [(Path(os.environ[DATA_ROOT_ENV]).expanduser(), "env:" + DATA_ROOT_ENV)]
    elif os.name == "nt":
        candidates = [(Path(WINDOWS_DEFAULT_DATA_ROOT), "windows_default")]
    else:
        candidates = [(Path(p), "posix_candidate") for p in POSIX_DEFAULT_DATA_ROOT_CANDIDATES]
        candidates.append((Path.cwd() / "data", "cwd_data_candidate"))

    checked: List[str] = []
    for root, source in candidates:
        root = root.resolve()
        checked.append(str(root))
        if (root / GAS_SUBDIR).is_dir() and (root / BEARING_SUBDIR).is_dir() and (root / CMAPSS_SUBDIR).is_dir():
            return root, source
    raise ConfigError(
        "找不到有效数据根（需同时包含 {gas}/{bearing}/{cmapss} 三个子目录）。已检查: {checked}。"
        "请用 --data-root 或环境变量 {env} 指定。".format(
            gas=GAS_SUBDIR, bearing=BEARING_SUBDIR, cmapss=CMAPSS_SUBDIR,
            checked=checked, env=DATA_ROOT_ENV,
        )
    )


def resolve_out_dir(cli_value: Optional[str]) -> Path:
    if cli_value:
        out = Path(cli_value).expanduser()
    elif os.environ.get(AUDIT_DIR_ENV):
        out = Path(os.environ[AUDIT_DIR_ENV]).expanduser()
    else:
        out = repo_root() / "outputs" / "data_audit"
    return out.resolve()


# ---------------------------------------------------------------------------
# 文件扫描与哈希清单
# ---------------------------------------------------------------------------


def file_target(rel_path: str, path: Path) -> Dict[str, Any]:
    st = path.stat()
    return {
        "rel_path": rel_path,
        "path": path,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def load_hash_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        progress("[warn] 无法读取哈希缓存 {}: {}".format(path, exc))
        return {}
    if not isinstance(data, dict) or data.get("schema_version") != HASH_CACHE_SCHEMA_VERSION:
        progress("[warn] 哈希缓存 schema 不匹配，忽略并重建")
        return {}
    entries = data.get("entries")
    return entries if isinstance(entries, dict) else {}


def save_hash_cache(path: Path, entries: Dict[str, Dict[str, Any]]) -> None:
    write_json(path, {
        "schema_version": HASH_CACHE_SCHEMA_VERSION,
        "hash_method": "sha256",
        "note": "以 (size, mtime_ns) 判定文件未变；仅为重跑加速，不参与内容哈希可信度判定",
        "entries": entries,
    })


def _hash_one(target: Dict[str, Any], cache: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rel = target["rel_path"]
    size = target["size"]
    mtime_ns = target["mtime_ns"]
    cached = cache.get(rel)
    if (
        isinstance(cached, dict)
        and cached.get("size") == size
        and cached.get("mtime_ns") == mtime_ns
        and isinstance(cached.get("sha256"), str)
        and isinstance(cached.get("newlines"), int)
        and isinstance(cached.get("ends_with_newline"), bool)
        and "first_line" in cached
    ):
        return {
            "rel_path": rel,
            "size": size,
            "mtime_ns": mtime_ns,
            "sha256": cached["sha256"],
            "newlines": cached["newlines"],
            "ends_with_newline": cached["ends_with_newline"],
            "first_line": cached.get("first_line"),
            "from_cache": True,
        }
    hasher = hashlib.sha256()
    newlines = 0
    tail = b""
    first_line: Optional[str] = None
    first_chunk = True
    with target["path"].open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            newlines += chunk.count(b"\n")
            if first_chunk:
                first_line = chunk.split(b"\n", 1)[0][:4096].decode("ascii", "replace").rstrip("\r")
                first_chunk = False
            tail = chunk[-1:]
    st = target["path"].stat()
    if st.st_size != size:
        raise RuntimeError("文件在审计过程中被修改: {}".format(rel))
    return {
        "rel_path": rel,
        "size": size,
        "mtime_ns": mtime_ns,
        "sha256": hasher.hexdigest(),
        "newlines": newlines,
        "ends_with_newline": (tail == b"\n") if size else False,
        "first_line": first_line,
        "from_cache": False,
    }


def build_inventory(
    targets: List[Dict[str, Any]],
    cache: Dict[str, Dict[str, Any]],
    workers: int,
    skip_hash: bool,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """对 targets 全量（或跳过）计算 SHA-256，返回按 rel_path 排序的条目与统计。"""
    results: Dict[str, Dict[str, Any]] = {}
    stats = {
        "file_count": len(targets),
        "bytes_total": sum(t["size"] for t in targets),
        "files_hashed": 0,
        "cache_hits": 0,
        "bytes_hashed": 0,
        "workers": workers,
        "hash_method": "sha256",
        "skipped": bool(skip_hash),
    }
    if skip_hash:
        for t in targets:
            results[t["rel_path"]] = {
                "rel_path": t["rel_path"], "size": t["size"], "mtime_ns": t["mtime_ns"],
                "sha256": None, "newlines": None, "ends_with_newline": None,
                "first_line": None, "from_cache": False,
            }
        return results, stats

    workers = max(1, int(workers))
    start = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_hash_one, t, cache): t for t in targets}
        for fut in as_completed(future_map):
            res = fut.result()
            results[res["rel_path"]] = res
            done += 1
            if res["from_cache"]:
                stats["cache_hits"] += 1
            else:
                stats["files_hashed"] += 1
                stats["bytes_hashed"] += res["size"]
            if done % 500 == 0 or done == len(targets):
                elapsed = max(time.perf_counter() - start, 1e-9)
                rate = stats["bytes_hashed"] / elapsed / 1024 / 1024
                progress("  哈希进度 {}/{} 文件，已读 {:.1f} MiB，{:.1f} MiB/s（累计 {:.1f}s）".format(
                    done, len(targets), stats["bytes_hashed"] / 1024 / 1024, rate,
                    time.perf_counter() - start))
    elapsed = time.perf_counter() - start
    stats["elapsed_seconds"] = round(elapsed, 3)
    rate_mib = stats["bytes_hashed"] / elapsed / 1024 / 1024 if elapsed > 0 else 0.0
    stats["measured_mib_per_s"] = round(rate_mib, 2)
    if rate_mib > 0:
        stats["estimated_full_cold_seconds"] = round(stats["bytes_total"] / 1024 / 1024 / rate_mib, 1)
    else:
        stats["estimated_full_cold_seconds"] = None
    return results, stats


def inventory_entries(results: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    entries = []
    for rel in sorted(results):
        r = results[rel]
        entries.append({
            "rel_path": r["rel_path"],
            "size": r["size"],
            "mtime_ns": r["mtime_ns"],
            "sha256": r["sha256"],
        })
    return entries


def dataset_of_rel_path(rel: str) -> str:
    if rel.startswith(GAS_SUBDIR + "/"):
        return "gas"
    if rel.startswith(BEARING_SUBDIR + "/"):
        return "bearing"
    if rel.startswith(CMAPSS_SUBDIR + "/"):
        return "cmapss"
    return "unclassified"


def is_csv_like(rel: str) -> bool:
    return rel.lower().endswith(".csv")


# ---------------------------------------------------------------------------
# 气体数据集（UCI Gas sensor array drift）
# ---------------------------------------------------------------------------

GAS_BATCH_RE = re.compile(r"^batch(\d+)\.dat$")
GAS_TOKEN_RE = re.compile(r"^(\d+):(-?\d+(?:\.\d+)?)$")


def scan_gas_targets(data_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    base = data_root / GAS_SUBDIR
    if not base.is_dir():
        raise ConfigError("缺少气体数据目录: {}".format(base))
    targets: List[Dict[str, Any]] = []
    extras: List[Dict[str, Any]] = []
    for p in sorted(base.glob("*.dat")):
        m = GAS_BATCH_RE.match(p.name)
        if not m:
            extras.append({"rel_path": rel_posix(p, data_root), "size": p.stat().st_size,
                           "reason": "文件名不符合 batch{n}.dat"})
            continue
        rel = rel_posix(p, data_root)
        t = file_target(rel, p)
        t["batch"] = int(m.group(1))
        targets.append(t)
    if not targets:
        raise ConfigError("气体数据目录中没有 batch*.dat: {}".format(base))
    targets.sort(key=lambda t: t["batch"])
    return targets, extras


def audit_gas(
    data_root: Path,
    targets: List[Dict[str, Any]],
    entries: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """逐批统计行数、类别支持、格式一致性、重复特征向量与时间顺序可验证性。"""
    batches: List[Dict[str, Any]] = []
    label_by_batch: Dict[str, Dict[str, int]] = {}
    global_class_counts: Dict[str, int] = {}
    signature_index: Dict[str, List[Tuple[int, int, str]]] = {}
    invalid_lines: List[Dict[str, Any]] = []
    total_rows = 0
    total_bytes = 0
    header_present = False
    first_token_non_numeric = 0

    class_values: List[str] = []
    for t in targets:
        batch_no = t["batch"]
        rel = t["rel_path"]
        e = entries[rel]
        total_bytes += e["size"]
        class_counts: Dict[str, int] = {}
        rows = 0
        index_order_ok = 0
        batch_labels: List[str] = []
        last_label = None
        label_runs = 0
        with t["path"].open("r", encoding="ascii", newline="") as fh:
            for lineno, raw in enumerate(fh, 1):
                line = raw.rstrip("\n").rstrip("\r")
                if not line.strip():
                    invalid_lines.append({"unit": "gas.batch{}".format(batch_no),
                                          "line": lineno, "reason": "空行"})
                    continue
                parts = line.split(" ")
                if len(parts) != 129:
                    if len(invalid_lines) < 20:
                        invalid_lines.append({
                            "unit": "gas.batch{}".format(batch_no), "line": lineno,
                            "reason": "token 数 {} != 129".format(len(parts)),
                            "sample": line[:120],
                        })
                    continue
                label = parts[0]
                rows += 1
                total_rows += 1
                class_counts[label] = class_counts.get(label, 0) + 1
                batch_labels.append(label)
                if last_label is None or label != last_label:
                    label_runs += 1
                last_label = label
                if label not in global_class_counts:
                    global_class_counts[label] = 0
                global_class_counts[label] += 1
                expected = 1
                ok = True
                for token in parts[1:]:
                    m = GAS_TOKEN_RE.match(token)
                    if not m:
                        ok = False
                        break
                    if int(m.group(1)) != expected:
                        ok = False
                        break
                    expected += 1
                if ok:
                    index_order_ok += 1
                feature_blob = " ".join(parts[1:])
                sig = sha256_bytes(feature_blob.encode("ascii"))
                signature_index.setdefault(sig, []).append((batch_no, lineno, label))
        if batch_labels:
            first_token_non_numeric += 1 if not batch_labels[0].isdigit() else 0
            header_present = header_present or not batch_labels[0].isdigit()
        unit_id = "gas.batch{}".format(batch_no)
        label_by_batch[unit_id] = class_counts
        for label in global_class_counts:
            class_counts.setdefault(label, 0)
        batches.append({
            "unit_id": unit_id,
            "batch": batch_no,
            "file": rel,
            "size": e["size"],
            "sha256": e["sha256"],
            "rows": rows,
            "feature_count": 128,
            "index_order_ok_rows": index_order_ok,
            "class_counts": dict(sorted(class_counts.items(), key=lambda kv: int(kv[0]))),
            "present_classes": sorted([k for k, v in class_counts.items() if v > 0], key=int),
            "missing_classes": sorted([k for k, v in class_counts.items() if v == 0], key=int),
            "label_runs": label_runs if rows else 0,
            "label_sequence_head": batch_labels[:20],
        })
        if rows and len(batch_labels) != rows:
            invalid_lines.append({"unit": unit_id, "reason": "行计数不一致"})

    class_values = sorted(global_class_counts, key=int)
    # 补全“全局类别 × 每批”支持矩阵（缺失记 0）
    support_matrix: Dict[str, Dict[str, int]] = {}
    for label in class_values:
        support_matrix[label] = {}
        for b in batches:
            support_matrix[label][b["unit_id"]] = b["class_counts"].get(label, 0)

    # 可观测的批内标签排列：游程数远小于行数说明按类别成块；接近行数说明逐行交替。
    class_blocked_batches = [
        b["unit_id"] for b in batches
        if b["rows"] > 0 and b["label_runs"] <= 3 * max(1, len([c for c, v in b["class_counts"].items() if v > 0]))
    ]
    interleaved_batches = [b["unit_id"] for b in batches if b["unit_id"] not in class_blocked_batches]

    duplicate_groups = {sig: hits for sig, hits in signature_index.items() if len(hits) > 1}
    within_batch = 0
    across_batch = 0
    label_conflict = 0
    cross_pair_counts: Dict[str, int] = {}
    for hits in duplicate_groups.values():
        batch_set = {h[0] for h in hits}
        if len(batch_set) == 1:
            within_batch += 1
        else:
            across_batch += 1
        if len({h[2] for h in hits}) > 1:
            label_conflict += 1
        ordered = sorted(batch_set)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                key = "batch{}--batch{}".format(ordered[i], ordered[j])
                cross_pair_counts[key] = cross_pair_counts.get(key, 0) + 1

    total_rows_from_entries = sum(b["rows"] for b in batches)
    static_units = {}
    for b in batches:
        static_units[b["unit_id"]] = {
            "rows": b["rows"],
            "class_counts": b["class_counts"],
            "present_classes": b["present_classes"],
            "missing_classes": b["missing_classes"],
        }
    return {
        "dataset_key": "uci_gas_sensor_array_drift",
        "source_subdir": GAS_SUBDIR,
        "format": {
            "file_pattern": "batch{n}.dat, n=1..10",
            "encoding": "ascii",
            "line_endings": "LF",
            "separator": "单个空格",
            "header_present": bool(header_present),
            "tokens_per_line": 129,
            "label_column_index": 0,
            "feature_count": 128,
            "feature_token_format": "index:value，index 为 1..128 且逐行严格升序",
            "detection_basis": [
                "全量逐行 split(' ') 后 token 数恒为 129；首 token 恒为 1..6 的单字符标签；其余 128 个 token 全部匹配 ^\\d+:[-0-9.]+$ 且 index 序列恒为 1..128",
                "文件首行不是文本表头（首 token 为数字标签），因此判定无表头、标签在第 0 列",
                "公开 UCI 分发包内无 readme；文件本身不含类别名、时间戳或设备列，类别名不可由文件内容确认",
            ],
            "nonconforming_lines": invalid_lines[:20],
            "nonconforming_line_count": len(invalid_lines),
        },
        "classes": {
            "values": class_values,
            "value_count": len(class_values),
            "source": "每行第 0 列标签（数据文件内仅数字标签，无类别名映射）",
            "global_counts": dict(sorted(global_class_counts.items(), key=lambda kv: int(kv[0]))),
        },
        "batch_count": len(batches),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "batches": batches,
        "class_support_matrix": support_matrix,
        "missing_class_summary": {
            "classes_never_missing": [
                label for label in class_values
                if all(support_matrix[label][b["unit_id"]] > 0 for b in batches)
            ],
            "per_batch_missing": {b["unit_id"]: b["missing_classes"] for b in batches},
        },
        "duplicate_analysis": {
            "signature_method": (
                "对每行去掉标签后的 128 个 index:value token 以单空格连接，取 SHA-256 全量精确去重；"
                "属于精确字符串相等（非抽样、非近似），同一特征向量不同浮点写法不会合并"
            ),
            "total_rows": total_rows,
            "unique_feature_vectors": len(signature_index),
            "duplicate_groups": len(duplicate_groups),
            "rows_in_duplicate_groups": sum(len(v) for v in duplicate_groups.values()),
            "within_batch_duplicate_groups": within_batch,
            "across_batch_duplicate_groups": across_batch,
            "label_conflict_groups": label_conflict,
            "cross_batch_group_counts": dict(sorted(cross_pair_counts.items())),
        },
        "time_order": {
            "explicit_time_field": False,
            "timestamp_or_index_column": None,
            "in_file_time_order_verifiable": False,
            "batch_file_order_interpretable_as_time": "documented_convention_only",
            "reason": (
                "数据行只有 标签+128 维特征，没有时间戳/序号列；批内行顺序无法从文件内部验证为采集时间顺序。"
                "批间先后（batch1→batch10）按公开数据集说明的采集批次理解，属文档约定，不能由本文件单独证明。"
            ),
            "file_mtime_note": "文件 mtime 为解压/复制时间（zip 条目时间戳仅说明打包日期），不能当作采集时间。",
            "label_sequence_head_note": "label_sequence_head/label_runs 记录批内标签顺序，供判断是否按类别聚集排列。",
            "observed_label_ordering": {
                "class_blocked_batches": class_blocked_batches,
                "interleaved_batches": interleaved_batches,
                "criterion": "label_runs <= 3 × 该批出现类别数 视为基本按类别成块",
                "note": (
                    "batch1–6 的同标签连续游程仅 5–14 段（远小于行数，基本按类别成块），"
                    "batch7–10 的游程达 54–3600（逐行频繁换类）。这直接说明行序是文件内排列方式，"
                    "不是采集时间顺序，不能按行号做时间切分。"
                ),
            },
        },
        "static_facts_for_validate": {
            "units": static_units,
            "total_rows": total_rows_from_entries,
            "classes": class_values,
            "class_support_matrix": support_matrix,
        },
    }


# ---------------------------------------------------------------------------
# 轴承数据集（XJTU-SY）
# ---------------------------------------------------------------------------

BEARING_DIR_RE = re.compile(r"^Bearing(\d+)_(\d+)$")
CONDITION_RE = re.compile(r"^\d+(?:\.\d+)?Hz\d+kN$")


def scan_bearing_targets(data_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    base = data_root / BEARING_SUBDIR
    if not base.is_dir():
        raise ConfigError("缺少轴承数据目录: {}".format(base))
    targets: List[Dict[str, Any]] = []
    extras: List[Dict[str, Any]] = []
    bearings: List[Dict[str, Any]] = []
    condition_dirs = sorted([d for d in base.iterdir() if d.is_dir() and CONDITION_RE.match(d.name)],
                            key=lambda d: d.name)
    for cond_dir in condition_dirs:
        b_dirs = sorted([d for d in cond_dir.iterdir() if d.is_dir() and BEARING_DIR_RE.match(d.name)],
                        key=lambda d: (int(BEARING_DIR_RE.match(d.name).group(1)),
                                       int(BEARING_DIR_RE.match(d.name).group(2))))
        for b_dir in b_dirs:
            m = BEARING_DIR_RE.match(b_dir.name)
            bearing_no, sub_no = int(m.group(1)), int(m.group(2))
            code = "Bearing{}_{}".format(bearing_no, sub_no)
            seq_targets: List[Dict[str, Any]] = []
            for p in b_dir.glob("*.csv"):
                stem = p.stem
                if not stem.isdigit():
                    extras.append({"rel_path": rel_posix(p, data_root), "size": p.stat().st_size,
                                   "reason": "文件名不是数字序号"})
                    continue
                t = file_target(rel_posix(p, data_root), p)
                t["seq"] = int(stem)
                seq_targets.append(t)
            seq_targets.sort(key=lambda t: t["seq"])
            for t in seq_targets:
                t["condition"] = cond_dir.name
                t["bearing_code"] = code
                t["unit_id"] = "bearing.{}.{}".format(cond_dir.name, code)
            targets.extend(seq_targets)
            bearings.append({
                "unit_id": "bearing.{}.{}".format(cond_dir.name, code),
                "code": code,
                "condition": cond_dir.name,
                "seqs": [t["seq"] for t in seq_targets],
                "targets": seq_targets,
            })
    # 顶层 PDF 也纳入哈希清单（公开说明来源）
    for p in sorted(base.glob("*.pdf")):
        targets.append(file_target(rel_posix(p, data_root), p))
    if not bearings:
        raise ConfigError("轴承目录下没有 BearingX_Y 子目录: {}".format(base))
    return targets, extras, bearings


def audit_bearing(
    data_root: Path,
    targets: List[Dict[str, Any]],
    entries: Dict[str, Dict[str, Any]],
    bearings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total_files = 0
    total_bytes = 0
    total_data_rows = 0
    condition_index: Dict[str, Dict[str, Any]] = {}
    bearing_facts: List[Dict[str, Any]] = []
    newline_histogram: Dict[str, int] = {}
    header_bad: List[str] = []
    sample_parse: Dict[str, Any] = {"files_fully_parsed": 0, "rows_checked": 0, "violations": []}

    for b in bearings:
        seqs = b["seqs"]
        file_count = len(seqs)
        missing = sorted(set(range(1, seqs[-1] + 1)) - set(seqs)) if seqs else []
        unit_bytes = 0
        rows_list: List[int] = []
        for t in b["targets"]:
            e = entries[t["rel_path"]]
            unit_bytes += e["size"]
            total_bytes += e["size"]
            total_files += 1
            if e["first_line"] != BEARING_CSV_HEADER:
                header_bad.append(t["rel_path"])
            if e["newlines"] is None:
                continue
            lines = e["newlines"] + (0 if e["ends_with_newline"] else 1)
            data_rows = lines - 1
            rows_list.append(data_rows)
            total_data_rows += data_rows
            key = str(data_rows)
            newline_histogram[key] = newline_histogram.get(key, 0) + 1
        cond = b["condition"]
        cinfo = condition_index.setdefault(cond, {
            "condition": cond,
            "bearing_count": 0,
            "file_count": 0,
            "bytes": 0,
            "parameters": XJTU_PUBLIC_SPEC["conditions"].get(cond),
        })
        cinfo["bearing_count"] += 1
        cinfo["file_count"] += file_count
        cinfo["bytes"] += unit_bytes
        public = XJTU_PUBLIC_BEARING_TABLE.get(b["code"], {})
        public_lifetime_min = parse_lifetime_minutes(public.get("lifetime", "")) if public else None
        bearing_facts.append({
            "unit_id": b["unit_id"],
            "code": b["code"],
            "condition": cond,
            "file_count": file_count,
            "seq_min": seqs[0] if seqs else None,
            "seq_max": seqs[-1] if seqs else None,
            "missing_seqs": missing,
            "bytes": unit_bytes,
            "rows_per_file": {
                "min": min(rows_list) if rows_list else None,
                "max": max(rows_list) if rows_list else None,
                "uniform": len(set(rows_list)) <= 1,
                "expected": BEARING_ROWS_PER_FILE,
            },
            "columns": BEARING_COLUMNS,
            "header": BEARING_CSV_HEADER,
            "file_index_time_meaning": "文件序号(order)×1 min = 采样时刻（公开说明：采样周期 1 min，每文件 1.28 s 波形）",
            "public_statement": {
                "source": XJTU_PUBLIC_SPEC["source"],
                "file_count": public.get("files"),
                "lifetime": public.get("lifetime"),
                "lifetime_minutes": public_lifetime_min,
                "fault_element": public.get("fault_element"),
                "note": "仅为公开说明的整机寿命/失效部位，不是逐时间窗标签",
            },
            "public_consistency": {
                "file_count_match": public.get("files") == file_count,
                "lifetime_minutes_equals_file_count": public_lifetime_min == file_count,
            },
        })
        # 每台抽首/中/末 3 个文件做全行两列浮点解析校验
        picks = []
        if b["targets"]:
            picks = [b["targets"][0], b["targets"][len(b["targets"]) // 2], b["targets"][-1]]
        for t in picks:
            sample_parse["files_fully_parsed"] += 1
            with t["path"].open("r", encoding="ascii", newline="") as fh:
                head = fh.readline().rstrip("\r\n")
                if head != BEARING_CSV_HEADER:
                    sample_parse["violations"].append({"file": t["rel_path"], "reason": "表头不一致", "header": head})
                n = 0
                for lineno, raw in enumerate(fh, 2):
                    line = raw.rstrip("\r\n")
                    if not line:
                        continue
                    n += 1
                    parts = line.split(",")
                    if len(parts) != 2:
                        sample_parse["violations"].append({"file": t["rel_path"], "line": lineno,
                                                           "reason": "列数 {} != 2".format(len(parts))})
                        continue
                    for value in parts:
                        try:
                            float(value)
                        except ValueError:
                            sample_parse["violations"].append({"file": t["rel_path"], "line": lineno,
                                                               "reason": "非浮点值: {}".format(value[:40])})
                            break
                sample_parse["rows_checked"] += n
                if n != BEARING_ROWS_PER_FILE:
                    sample_parse["violations"].append({"file": t["rel_path"], "reason": "行数 {} != {}".format(
                        n, BEARING_ROWS_PER_FILE)})

    static_units = {}
    for bf in bearing_facts:
        static_units[bf["unit_id"]] = {
            "condition": bf["condition"],
            "file_count": bf["file_count"],
            "seq_range": [bf["seq_min"], bf["seq_max"]],
            "missing_seqs": bf["missing_seqs"],
            "rows_per_file": bf["rows_per_file"]["min"],
            "rows_total": (bf["rows_per_file"]["min"] or 0) * bf["file_count"],
        }

    duplicate_hash_groups = 0
    hash_to_files: Dict[str, List[str]] = {}
    for t in targets:
        e = entries[t["rel_path"]]
        if e["sha256"] and t["rel_path"].lower().endswith(".csv"):
            hash_to_files.setdefault(e["sha256"], []).append(t["rel_path"])
    duplicate_hash_groups = sum(1 for v in hash_to_files.values() if len(v) > 1)

    return {
        "dataset_key": "xjtu_sy_bearing",
        "source_subdir": BEARING_SUBDIR,
        "public_spec": XJTU_PUBLIC_SPEC,
        "public_bearing_table": XJTU_PUBLIC_BEARING_TABLE,
        "condition_count": len(condition_index),
        "bearing_count": len(bearing_facts),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_data_rows": total_data_rows,
        "file_layout": {
            "format": "CSV（英文逗号分隔），每文件 1 行表头 + 32768 行 × 2 列",
            "header": BEARING_CSV_HEADER,
            "columns": ["Horizontal_vibration_signals", "Vertical_vibration_signals"],
            "rows_per_file": BEARING_ROWS_PER_FILE,
            "row_count_histogram": dict(sorted(newline_histogram.items(), key=lambda kv: int(kv[0]))),
            "header_mismatch_files": header_bad[:20],
            "header_mismatch_count": len(header_bad),
        },
        "sample_verification": sample_parse,
        "conditions": [condition_index[k] for k in sorted(condition_index)],
        "bearings": bearing_facts,
        "duplicate_analysis": {
            "method": "对全部轴承 CSV 的 SHA-256 去重，检测内容完全相同的文件",
            "duplicate_file_hash_groups": duplicate_hash_groups,
            "note": "不同轴承/不同时刻的波形文件预期各不相同",
        },
        "time_order": {
            "explicit_time_field": False,
            "file_index_is_time_order": True,
            "basis": (
                "公开说明：采样频率 25.6 kHz，每文件 32768 点=1.28 s，采样周期 1 min；"
                "文件按 1..N 连续编号，编号即采样时刻序号。文件内部是 1.28 s 波形，不构成跨分钟的绝对时间戳。"
            ),
            "gap_free_sequences": all(not bf["missing_seqs"] for bf in bearing_facts),
        },
        "static_facts_for_validate": {
            "units": static_units,
            "total_files": total_files,
            "total_data_rows": total_data_rows,
        },
    }


# ---------------------------------------------------------------------------
# CMAPSS
# ---------------------------------------------------------------------------

CMAPSS_FILE_RE = re.compile(r"^(train|test|RUL)_(FD\d{3})\.txt$")


def scan_cmapss_targets(data_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    base = data_root / CMAPSS_SUBDIR
    if not base.is_dir():
        raise ConfigError("缺少 CMAPSS 数据目录: {}".format(base))
    targets: List[Dict[str, Any]] = []
    extras: List[Dict[str, Any]] = []
    subsets: List[str] = []
    for p in sorted(base.iterdir()):
        if not p.is_file():
            continue
        rel = rel_posix(p, data_root)
        if p.suffix.lower() in (".txt", ".pdf"):
            t = file_target(rel, p)
            m = CMAPSS_FILE_RE.match(p.name)
            if m:
                t["kind"] = m.group(1)
                t["subset"] = m.group(2)
                if m.group(2) not in subsets:
                    subsets.append(m.group(2))
            else:
                t["kind"] = "doc"
                t["subset"] = None
            targets.append(t)
        else:
            extras.append({"rel_path": rel, "size": p.stat().st_size,
                           "reason": "非 .txt/.pdf 文件，未纳入哈希清单"})
    subsets.sort()
    if not subsets:
        raise ConfigError("CMAPSS 目录中没有 train/test/RUL 文件: {}".format(base))
    targets.sort(key=lambda t: t["rel_path"])
    return targets, extras, subsets


def _read_cmapss_split(path: Path) -> Dict[str, Any]:
    unit_rows: Dict[int, List[int]] = {}
    column_counts: Dict[str, int] = {}
    non_float_tokens: Dict[str, int] = {}
    settings_clusters: Dict[Tuple[float, float, float], Dict[str, Any]] = {}
    sensor_min = [float("inf")] * CMAPSS_SENSOR_COLUMNS
    sensor_max = [float("-inf")] * CMAPSS_SENSOR_COLUMNS
    row_count = 0
    with path.open("r", encoding="ascii") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            tokens = line.split()
            row_count += 1
            column_counts[str(len(tokens))] = column_counts.get(str(len(tokens)), 0) + 1
            if len(tokens) != CMAPSS_TOTAL_COLUMNS:
                continue
            unit = int(tokens[0])
            cycle = int(tokens[1])
            unit_rows.setdefault(unit, []).append(cycle)
            try:
                setting = (float(tokens[2]), float(tokens[3]), float(tokens[4]))
            except ValueError:
                non_float_tokens["setting"] = non_float_tokens.get("setting", 0) + 1
                continue
            key = (round(setting[0]) + 0.0, round(setting[1], 2) + 0.0, round(setting[2], 1) + 0.0)
            cluster = settings_clusters.setdefault(key, {"settings": list(key), "rows": 0, "units": set()})
            cluster["rows"] += 1
            cluster["units"].add(unit)
            for idx in range(CMAPSS_SENSOR_COLUMNS):
                token = tokens[5 + idx]
                try:
                    value = float(token)
                except ValueError:
                    non_float_tokens["sensor"] = non_float_tokens.get("sensor", 0) + 1
                    continue
                if value < sensor_min[idx]:
                    sensor_min[idx] = value
                if value > sensor_max[idx]:
                    sensor_max[idx] = value
    constant_sensors = [
        idx + 1 for idx in range(CMAPSS_SENSOR_COLUMNS)
        if sensor_min[idx] == sensor_max[idx] and sensor_min[idx] != float("inf")
    ]
    units = []
    for unit in sorted(unit_rows):
        cycles = unit_rows[unit]
        units.append({
            "unit_number": unit,
            "rows": len(cycles),
            "cycle_first": cycles[0] if cycles else None,
            "cycle_last": cycles[-1] if cycles else None,
        })
    clusters = []
    for key in sorted(settings_clusters):
        c = settings_clusters[key]
        clusters.append({
            "settings": list(c["settings"]),
            "rows": c["rows"],
            "unit_count": len(c["units"]),
        })
    return {
        "unit_count": len(units),
        "rows": row_count,
        "units": units,
        "column_count_distribution": dict(sorted(column_counts.items())),
        "non_float_token_counts": dict(sorted(non_float_tokens.items())),
        "cycle_contiguous_from_1": all(
            u["cycle_first"] == 1 and u["cycle_last"] == u["rows"] for u in units
        ),
        "unit_ids_contiguous": [u["unit_number"] for u in units] == list(range(1, len(units) + 1)),
        "sequence_length": summarize_ints([u["rows"] for u in units]),
        "operating_conditions": {
            "clustered_count": len(clusters),
            "clustering_method": "对(column3,column4,column5)取 (round(col3), round(col4,2), round(col5,1)) 聚类",
            "clusters": clusters,
        },
        "constant_sensor_columns": constant_sensors,
        "sensor_column_ranges": {
            "sensor_{:02d}".format(i + 1): {"min": sensor_min[i], "max": sensor_max[i]}
            for i in range(CMAPSS_SENSOR_COLUMNS)
            if sensor_min[i] != float("inf")
        },
    }


def _parse_cmapss_readme(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="cp1252", errors="replace")
    claims: Dict[str, Dict[str, Any]] = {}
    current = None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("data set:"):
            current = s.split(":", 1)[1].strip()
            claims[current] = {}
            continue
        if current is None or ":" not in s:
            continue
        key, value = s.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key.startswith("train"):
            claims[current]["train_trajectories"] = int(re.sub(r"[^0-9]", "", value) or 0)
        elif key.startswith("test"):
            claims[current]["test_trajectories"] = int(re.sub(r"[^0-9]", "", value) or 0)
        elif key.startswith("conditions"):
            claims[current]["conditions"] = value
        elif key.startswith("fault"):
            claims[current]["fault_modes"] = value
    return {
        "file": path.name,
        "encoding": "cp1252 (ANSI)",
        "claims": claims,
        "column_claim": (
            "readme 自述 26 列；但列说明把第 6–26 列（21 列）依次标为 sensor measurement 1..26，"
            "末列标签 26 与列号 26 的 21 个传感器位自相矛盾"
        ),
    }


def audit_cmapss(
    data_root: Path,
    targets: List[Dict[str, Any]],
    entries: Dict[str, Dict[str, Any]],
    subsets: List[str],
) -> Dict[str, Any]:
    by_subset: Dict[str, Dict[str, Any]] = {}
    total_rows = 0
    static_units: Dict[str, Dict[str, Any]] = {}
    static_test_rul: Dict[str, int] = {}
    readme_target = None
    for t in targets:
        if t["rel_path"].endswith("readme.txt"):
            readme_target = t
    readme_facts = _parse_cmapss_readme(readme_target["path"]) if readme_target else None

    for subset in subsets:
        subset_facts: Dict[str, Any] = {}
        train_units: List[int] = []
        test_units: List[int] = []
        for split in ("train", "test"):
            t = next((x for x in targets if x.get("subset") == subset and x.get("kind") == split), None)
            if t is None:
                continue
            parsed = _read_cmapss_split(t["path"])
            total_rows += parsed["rows"]
            entry = entries[t["rel_path"]]
            split_facts = dict(parsed)
            split_facts["file"] = t["rel_path"]
            split_facts["sha256"] = entry["sha256"]
            split_facts["size"] = entry["size"]
            if split == "train":
                train_units = [u["unit_number"] for u in parsed["units"]]
            else:
                test_units = [u["unit_number"] for u in parsed["units"]]
            subset_facts[split] = split_facts

        rul_facts: Dict[str, Any] = {}
        rul_target = next((x for x in targets if x.get("subset") == subset and x.get("kind") == "RUL"), None)
        if rul_target is not None:
            values = [int(x) for x in rul_target["path"].read_text(encoding="ascii").split()]
            by_unit = {}
            # RUL 文件按 test unit 顺序给出；实测 test unit 编号为 1..N 连续，可直接按行号映射。
            test_unit_numbers = [u["unit_number"] for u in subset_facts.get("test", {}).get("units", [])]
            line_order_matches = test_unit_numbers == list(range(1, len(values) + 1))
            if line_order_matches and len(values) == len(test_unit_numbers):
                for unit_number, value in zip(test_unit_numbers, values):
                    by_unit[str(unit_number)] = value
                    static_test_rul["rul.{}.test.unit{}".format(subset, unit_number)] = value
            rul_entry = entries[rul_target["rel_path"]]
            rul_facts = {
                "file": rul_target["rel_path"],
                "sha256": rul_entry["sha256"],
                "size": rul_entry["size"],
                "count": len(values),
                "distribution": summarize_ints(values),
                "all_integers": all(isinstance(v, int) for v in values),
                "all_positive": all(v > 0 for v in values),
                "line_order_matches_test_unit_number_order": line_order_matches,
                "by_test_unit": by_unit,
                "matches_test_unit_count": len(values) == len(test_unit_numbers),
                "note": "RUL 文件行序即 test unit 编号升序（实测 test unit 为 1..N 连续）；值为该 test 轨迹末尾之后的剩余寿命",
            }
        overlap = sorted(set(train_units) & set(test_units))
        subset_facts["unit_id_overlap_train_test"] = {
            "overlap_count": len(overlap),
            "train_unit_count": len(train_units),
            "test_unit_count": len(test_units),
            "unit_id_sets_equal": set(train_units) == set(test_units),
            "note": "train/test 的 unit 编号同用 1..N，但 readme 说明每条轨迹来自不同发动机；编号重叠不代表同一设备",
        }
        if "test" in subset_facts:
            subset_facts["test"]["rul"] = rul_facts
            for u in subset_facts["test"]["units"]:
                unit_id = "rul.{}.test.unit{}".format(subset, u["unit_number"])
                static_units[unit_id] = {
                    "subset": subset,
                    "split": "test",
                    "unit_number": u["unit_number"],
                    "rows": u["rows"],
                    "rul": static_test_rul.get(unit_id),
                }
        if "train" in subset_facts:
            for u in subset_facts["train"]["units"]:
                unit_id = "rul.{}.train.unit{}".format(subset, u["unit_number"])
                static_units[unit_id] = {
                    "subset": subset,
                    "split": "train",
                    "unit_number": u["unit_number"],
                    "rows": u["rows"],
                    "rul": None,
                }
        by_subset[subset] = subset_facts

    readme_comparison: Dict[str, Any] = {}
    if readme_facts:
        for subset, claim in readme_facts["claims"].items():
            actual = by_subset.get(subset, {})
            actual_train = actual.get("train", {}).get("unit_count")
            actual_test = actual.get("test", {}).get("unit_count")
            actual_conditions = actual.get("train", {}).get("operating_conditions", {}).get("clustered_count")
            mismatches = []
            if claim.get("train_trajectories") != actual_train:
                mismatches.append({"field": "train_trajectories",
                                   "readme": claim.get("train_trajectories"), "actual": actual_train})
            if claim.get("test_trajectories") != actual_test:
                mismatches.append({"field": "test_trajectories",
                                   "readme": claim.get("test_trajectories"), "actual": actual_test})
            expected_conditions = 1 if "ONE" in claim.get("conditions", "").upper() else 6
            if actual_conditions != expected_conditions:
                mismatches.append({"field": "conditions",
                                   "readme": claim.get("conditions"), "actual_clustered": actual_conditions})
            readme_comparison[subset] = {
                "claims": claim,
                "actual": {
                    "train_trajectories": actual_train,
                    "test_trajectories": actual_test,
                    "operating_conditions_clustered": actual_conditions,
                },
                "mismatches": mismatches,
            }
    readme_anomalies = []
    for subset, comp in sorted(readme_comparison.items()):
        for mm in comp["mismatches"]:
            readme_anomalies.append("{}: readme {}={} 与实测 {} 不符".format(
                subset, mm["field"], mm["readme"], mm["actual"]))
    return {
        "dataset_key": "nasa_cmapss",
        "source_subdir": CMAPSS_SUBDIR,
        "subsets": by_subset,
        "subset_count": len(by_subset),
        "total_rows": total_rows,
        "file_layout": {
            "format": "空格分隔纯文本，无表头，每行 26 个数字 token",
            "columns": CMAPSS_TOTAL_COLUMNS,
            "column_semantics": {
                "1": "unit number",
                "2": "cycle (time in cycles，从 1 连续递增)",
                "3-5": "operational setting 1-3",
                "6-26": "sensor measurement 1-21（共 21 个传感器列）",
            },
            "detection_basis": [
                "全量逐行 split() 后 token 数恒为 26（实测，非 readme 推断）",
                "第 1/2 列恒为整数且第 2 列按 unit 从 1 连续递增；第 3-5 列在 FD001/FD003 恒定于 0/0/100，在 FD002/FD004 聚类为 6 组工况",
                "readme 声称 26 列但列说明编号自相矛盾；按通用口径与实测结构为 2 轨迹列 + 3 工况列 + 21 传感器列",
            ],
        },
        "readme": readme_facts,
        "readme_vs_actual": {
            "comparison": readme_comparison,
            "anomalies": readme_anomalies,
            "column_semantics_anomaly": {
                "readme_total_columns_claim": 26,
                "actual_total_columns": CMAPSS_TOTAL_COLUMNS,
                "readme_last_sensor_label": 26,
                "actual_sensor_columns": CMAPSS_SENSOR_COLUMNS,
                "detail": (
                    "readme 自述 26 列、并把第 6–26 列（共 21 个列位）依次标注为 sensor measurement 1..26，"
                    "末列标签 26 与列号 26 的 21 个传感器位自相矛盾；实测每行 26 token，"
                    "按 2 轨迹列 + 3 工况列 + 21 传感器列解释才自洽"
                ),
            },
        },
        "static_facts_for_validate": {
            "units": static_units,
            "test_rul": static_test_rul,
            "unit_counts": {
                subset: {
                    "train": by_subset[subset].get("train", {}).get("unit_count"),
                    "test": by_subset[subset].get("test", {}).get("unit_count"),
                } for subset in by_subset
            },
        },
    }


# ---------------------------------------------------------------------------
# 目录级 metadata_only 指纹与 manifest
# ---------------------------------------------------------------------------


def metadata_only_fingerprint(rel_prefix: str, files: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """基于 (rel_path,size,mtime_ns) 的目录指纹；显式声明不是内容哈希。"""
    matched = [f for f in files if f["rel_path"] == rel_prefix or f["rel_path"].startswith(rel_prefix + "/")]
    lines = ["{}\x00{}\x00{}\n".format(f["rel_path"], f["size"], f["mtime_ns"]) for f in matched]
    lines.sort()
    return {
        "label": label,
        "rel_path": rel_prefix,
        "kind": "metadata_only",
        "is_content_hash": False,
        "content_hash_note": (
            "metadata_only 指纹：仅由 (相对路径, 字节数, mtime_ns) 组成，不是文件内容 SHA-256，"
            "不能用于内容完整性或跨机器可信比对"
        ),
        "fingerprint_sha256": sha256_bytes("".join(lines).encode("utf-8")),
        "method": "sha256(sorted('rel_path\\0size\\0mtime_ns\\n') UTF-8)",
        "file_count": len(matched),
        "total_bytes": sum(f["size"] for f in matched),
    }


def build_directory_fingerprints(
    files: List[Dict[str, Any]],
    condition_names: List[str],
) -> List[Dict[str, Any]]:
    fingerprints = [
        metadata_only_fingerprint(GAS_SUBDIR, files, "gas:dataset"),
        metadata_only_fingerprint(BEARING_SUBDIR, files, "bearing:dataset"),
        metadata_only_fingerprint(CMAPSS_SUBDIR, files, "cmapss:dataset"),
    ]
    for cond in condition_names:
        fingerprints.append(metadata_only_fingerprint(
            "{}/{}".format(BEARING_SUBDIR, cond), files, "bearing:condition:{}".format(cond)))
    return sorted(fingerprints, key=lambda f: f["label"])


def build_manifest(
    gas_facts: Dict[str, Any],
    bearing_facts: Dict[str, Any],
    cmapss_facts: Dict[str, Any],
    entries: Dict[str, Dict[str, Any]],
    directories: List[Dict[str, Any]],
    archives: List[Dict[str, Any]],
) -> Dict[str, Any]:
    units: List[Dict[str, Any]] = []

    for b in gas_facts["batches"]:
        e = entries[b["file"]]
        units.append({
            "unit_id": b["unit_id"],
            "task": "gas",
            "dataset_key": gas_facts["dataset_key"],
            "attributes": {"batch": b["batch"], "classes_present": b["present_classes"]},
            "rows": b["rows"],
            "file_count": 1,
            "files": [{"rel_path": e["rel_path"], "size": e["size"],
                       "mtime_ns": e["mtime_ns"], "sha256": e["sha256"]}],
        })

    for bf in bearing_facts["bearings"]:
        files = []
        for t in [x for x in bearing_facts_data_targets(bf, entries)]:
            files.append(t)
        units.append({
            "unit_id": bf["unit_id"],
            "task": "bearing",
            "dataset_key": bearing_facts["dataset_key"],
            "attributes": {"condition": bf["condition"], "code": bf["code"],
                           "seq_range": [bf["seq_min"], bf["seq_max"]]},
            "rows": bf["file_count"] * BEARING_ROWS_PER_FILE,
            "file_count": len(files),
            "files": files,
        })

    for unit_id in sorted(cmapss_facts["static_facts_for_validate"]["units"]):
        info = cmapss_facts["static_facts_for_validate"]["units"][unit_id]
        rel = "{}/train_{}.txt".format(CMAPSS_SUBDIR, info["subset"]) if info["split"] == "train" \
            else "{}/test_{}.txt".format(CMAPSS_SUBDIR, info["subset"])
        e = entries[rel]
        files = [{"rel_path": e["rel_path"], "size": e["size"], "mtime_ns": e["mtime_ns"],
                  "sha256": e["sha256"], "purpose": "{}_split".format(info["split"]),
                  "embedded_unit_rows": info["rows"]}]
        if info["split"] == "test":
            rul_rel = "{}/RUL_{}.txt".format(CMAPSS_SUBDIR, info["subset"])
            re_ = entries[rul_rel]
            files.append({"rel_path": re_["rel_path"], "size": re_["size"], "mtime_ns": re_["mtime_ns"],
                          "sha256": re_["sha256"], "purpose": "rul_truth"})
        units.append({
            "unit_id": unit_id,
            "task": "rul",
            "dataset_key": cmapss_facts["dataset_key"],
            "attributes": {"subset": info["subset"], "split": info["split"],
                           "unit_number": info["unit_number"], "rul_truth": info["rul"]},
            "rows": info["rows"],
            "file_count": len(files),
            "files": files,
        })

    units.sort(key=lambda u: (u["task"], u["unit_id"]))
    unique_files = {}
    for u in units:
        for f in u["files"]:
            unique_files[f["rel_path"]] = f["size"]
    by_task: Dict[str, Dict[str, Any]] = {}
    for task in ("gas", "bearing", "rul"):
        task_units = [u for u in units if u["task"] == task]
        task_files = {}
        for u in task_units:
            for f in u["files"]:
                task_files[f["rel_path"]] = f["size"]
        by_task[task] = {
            "unit_count": len(task_units),
            "file_count": len(task_files),
            "total_bytes": sum(task_files.values()),
            "units": [u["unit_id"] for u in task_units],
        }
    manifest: Dict[str, Any] = {
        "manifest_schema": MANIFEST_SCHEMA_VERSION,
        "audit_schema": AUDIT_SCHEMA_VERSION,
        "hash_method": "sha256",
        "canonicalization": "sha256(UTF-8 json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':')))",
        "unit_count": len(units),
        "unit_file_scope_note": (
            "本清单只列 unit→数据文件；readme/PDF 等非 unit 文件与全部内容哈希见 file_inventory.json"
        ),
        "units": units,
        "directories_metadata_only": directories,
        "archives_metadata_only": archives,
        "totals": {
            "unit_count": len(units),
            "file_count": len(unique_files),
            "file_reference_count": sum(len(u["files"]) for u in units),
            "total_bytes": sum(unique_files.values()),
            "by_task": by_task,
        },
    }
    manifest["manifest_id"] = digest_of(manifest)
    return manifest


def bearing_facts_data_targets(bf: Dict[str, Any], entries: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """由轴承事实重建 unit 的文件清单（依赖 entries 中的 rel_path/size/mtime/hash）。"""
    base = "{}/{}/{}".format(BEARING_SUBDIR, bf["condition"], bf["code"])
    files = []
    for seq in range(bf["seq_min"], bf["seq_max"] + 1):
        rel = "{}/{}.csv".format(base, seq)
        e = entries.get(rel)
        if e is None:
            continue
        files.append({"rel_path": e["rel_path"], "size": e["size"],
                      "mtime_ns": e["mtime_ns"], "sha256": e["sha256"], "seq": seq})
    return files


# ---------------------------------------------------------------------------
# audit 子命令
# ---------------------------------------------------------------------------


def cmd_audit(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    data_root, root_source = resolve_data_root(args.data_root)
    out_dir = resolve_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / ".hash_cache.json"

    progress("[audit] 数据根: {} (来源: {})".format(data_root, root_source))
    progress("[audit] 输出目录: {}".format(out_dir))

    gas_targets, gas_extras = scan_gas_targets(data_root)
    bearing_targets, bearing_extras, bearings = scan_bearing_targets(data_root)
    cmapss_targets, cmapss_extras, subsets = scan_cmapss_targets(data_root)

    all_targets = gas_targets + bearing_targets + cmapss_targets
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for t in all_targets:
        if t["rel_path"] in seen:
            continue
        seen.add(t["rel_path"])
        deduped.append(t)
    all_targets = deduped

    cache = load_hash_cache(cache_path) if not args.skip_hash else {}
    progress("[audit] 待哈希文件 {} 个，共 {:.2f} GiB；workers={}".format(
        len(all_targets), sum(t["size"] for t in all_targets) / 1024 ** 3,
        1 if args.skip_hash else args.hash_workers))
    entries, hash_stats = build_inventory(
        all_targets, cache, args.hash_workers, args.skip_hash)

    # 缓存只保留本次清单内的文件
    if not args.skip_hash:
        new_cache = {
            rel: {
                "size": e["size"],
                "mtime_ns": e["mtime_ns"],
                "sha256": e["sha256"],
                "newlines": e["newlines"],
                "ends_with_newline": e["ends_with_newline"],
                "first_line": e["first_line"],
            }
            for rel, e in entries.items()
        }
        save_hash_cache(cache_path, new_cache)
        cache_size = len(new_cache)
    else:
        cache_size = None

    progress("[audit] 哈希完成：hash={} cache_hit={} 用时 {:.2f}s，{:.1f} MiB/s".format(
        hash_stats["files_hashed"], hash_stats["cache_hits"],
        hash_stats.get("elapsed_seconds", 0.0), hash_stats.get("measured_mib_per_s", 0.0)))

    gas_facts = audit_gas(data_root, gas_targets, entries)
    bearing_facts = audit_bearing(data_root, bearing_targets, entries, bearings)
    cmapss_facts = audit_cmapss(data_root, cmapss_targets, entries, subsets)

    inventory_files = inventory_entries(entries)
    newline_by_dataset: Dict[str, Dict[str, int]] = {}
    for f in inventory_files:
        ds = dataset_of_rel_path(f["rel_path"])
        bucket = newline_by_dataset.setdefault(ds, {"file_count": 0, "total_bytes": 0})
        bucket["file_count"] += 1
        bucket["total_bytes"] += f["size"]

    condition_names = sorted({bf["condition"] for bf in bearing_facts["bearings"]})
    directories = build_directory_fingerprints(inventory_files, condition_names)

    archives = []
    for p in sorted(data_root.iterdir()):
        if p.is_file() and p.suffix.lower() == ".zip":
            st = p.stat()
            archives.append({
                "rel_path": p.name,
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "kind": "metadata_only",
                "is_content_hash": False,
                "hashed": False,
                "reason": "原始数据压缩包，与已解压并逐文件哈希的目录内容重复；不重复纳入内容哈希",
            })

    cmapss_rows = cmapss_facts["total_rows"]
    cross_dataset = {
        "file_count": len(inventory_files),
        "total_bytes": sum(f["size"] for f in inventory_files),
        "by_dataset": {
            ds: {
                "file_count": info["file_count"],
                "total_bytes": info["total_bytes"],
            } for ds, info in sorted(newline_by_dataset.items())
        },
        "archive_files_metadata_only": archives,
        "unclassified_files": gas_extras + bearing_extras + cmapss_extras,
        "data_rows": {
            "gas": gas_facts["total_rows"],
            "bearing": bearing_facts["total_data_rows"],
            "cmapss": cmapss_rows,
            "total": gas_facts["total_rows"] + bearing_facts["total_data_rows"] + cmapss_rows,
            "note": "gas/CMAPSS 为全部数值行；bearing 为去掉每文件表头后的波形快照行数（每行 2 个采样点列）",
        },
        "hash_feasibility": {
            "full_hash_status": "completed" if not args.skip_hash else "skipped_by_flag",
            "hash_targets_bytes": hash_stats["bytes_total"],
            "hash_method": "sha256",
            "content_hash_file": "file_inventory.json",
            "timing_note": "首次全量实测耗时/吞吐/线程数只记录在 audit.json 的 hash_run 字段；本事实文件不含时间字段以保证重跑字节一致",
        },
    }

    dataset_audit = {
        "audit_schema": AUDIT_SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "data_layout": {
            "gas_subdir": GAS_SUBDIR,
            "bearing_subdir": BEARING_SUBDIR,
            "cmapss_subdir": CMAPSS_SUBDIR,
        },
        "datasets": {
            "gas": gas_facts,
            "bearing": bearing_facts,
            "cmapss": cmapss_facts,
        },
        "cross_dataset": cross_dataset,
    }

    file_inventory = {
        "inventory_schema": "zxe-file-inventory/1.0.0",
        "audit_schema": AUDIT_SCHEMA_VERSION,
        "hash_method": "sha256",
        "path_base": "相对数据根 (--data-root / ZHIXUN_DATA_ROOT)",
        "note": "sha256 为文件内容哈希；目录级 metadata_only 指纹见 manifest.json 的 directories_metadata_only",
        "summary": {
            "file_count": len(inventory_files),
            "total_bytes": sum(f["size"] for f in inventory_files),
            "by_dataset": {ds: info for ds, info in sorted(newline_by_dataset.items())},
        },
        "files": inventory_files,
    }

    manifest = build_manifest(gas_facts, bearing_facts, cmapss_facts, entries, directories, archives)

    audit_digest = {
        "digest_schema": DIGEST_SCHEMA_VERSION,
        "audit_schema": AUDIT_SCHEMA_VERSION,
        "digest_method": "sha256(canonical JSON: sort_keys, separators=(',',':'), ensure_ascii=False, UTF-8)",
        "generated_at_excluded": True,
        "data_root_excluded": True,
        "section_digests": {
            "gas": digest_of(gas_facts),
            "bearing": digest_of(bearing_facts),
            "cmapss": digest_of(cmapss_facts),
            "cross_dataset": digest_of(cross_dataset),
        },
        "dataset_audit_digest": digest_of(dataset_audit),
        "file_inventory_digest": digest_of(file_inventory),
        "manifest_id": manifest["manifest_id"],
        "unit_count": manifest["totals"]["unit_count"],
        "file_count": len(inventory_files),
        "total_bytes": sum(f["size"] for f in inventory_files),
        "hash_cache_state": "written" if cache_size is not None else "not_written",
    }
    audit_digest["audit_id"] = digest_of(audit_digest)

    write_json(out_dir / "dataset_audit.json", dataset_audit)
    write_json(out_dir / "file_inventory.json", file_inventory)
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "audit.digest.json", audit_digest)

    elapsed = time.perf_counter() - started
    run_record = {
        "run_schema": "zxe-audit-run/1.0.0",
        "audit_schema": AUDIT_SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "command": {
            "argv": sys.argv,
            "subcommand": "audit",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "generated_at_utc": now_utc_iso(),
        "elapsed_seconds": round(elapsed, 3),
        "data_root": {"resolved": str(data_root), "source": root_source},
        "out_dir": str(out_dir),
        "hash_run": {
            "workers": args.hash_workers,
            "skip_hash": bool(args.skip_hash),
            "file_count": hash_stats["file_count"],
            "files_hashed": hash_stats["files_hashed"],
            "cache_hits": hash_stats["cache_hits"],
            "bytes_total": hash_stats["bytes_total"],
            "bytes_hashed": hash_stats["bytes_hashed"],
            "elapsed_seconds": hash_stats.get("elapsed_seconds"),
            "measured_mib_per_s": hash_stats.get("measured_mib_per_s"),
            "estimated_full_cold_seconds": hash_stats.get("estimated_full_cold_seconds"),
            "cache_entries_written": cache_size,
        },
        "outputs": {
            "dataset_audit": "dataset_audit.json",
            "file_inventory": "file_inventory.json",
            "manifest": "manifest.json",
            "audit_digest": "audit.digest.json",
            "hash_cache": ".hash_cache.json",
        },
        "summary": {
            "gas_batches": gas_facts["batch_count"],
            "gas_rows": gas_facts["total_rows"],
            "gas_classes": gas_facts["classes"]["values"],
            "bearing_count": bearing_facts["bearing_count"],
            "bearing_files": bearing_facts["total_files"],
            "bearing_rows": bearing_facts["total_data_rows"],
            "cmapss_subsets": cmapss_facts["subset_count"],
            "cmapss_rows": cmapss_facts["total_rows"],
            "total_files": len(inventory_files),
            "total_bytes": sum(f["size"] for f in inventory_files),
            "units_in_manifest": manifest["totals"]["unit_count"],
        },
    }
    write_json(out_dir / "audit.json", run_record)

    print(json.dumps(run_record["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    print("")
    print("审计产物目录: {}".format(out_dir))
    for name in ("audit.json", "dataset_audit.json", "file_inventory.json", "manifest.json",
                 "audit.digest.json", ".hash_cache.json"):
        p = out_dir / name
        print("  {}  ({:.2f} MiB)".format(p, p.stat().st_size / 1024 / 1024 if p.exists() else 0))
    print("耗时: {:.2f}s，退出码 0".format(elapsed))
    return 0


# ---------------------------------------------------------------------------
# validate 子命令（按 _work/split_config_schema.md 契约 + Lead 2026-11-11 最新约定实现）
#
# 约定要点：
#  * gas 角色 unit 列表键名可用 units / unit_ids；bearing 用 unit_ids；
#    rul 角色用 unit_ranges（[{subset,split,start,end}]），streams 事件用 unit_range / unit_ranges。
#  * gas 的 old_domain_audit 是行级 holdout 目标角色，允许与 init_fit 共用 unit（按行互斥），
#    其余角色必须 unit 级互斥；行级覆盖按“每 unit 各行角色行数之和 == 该 unit 总行数”核验。
#  * 运行时行为（先封存后开放等）静态无法证明的检查标 not_applicable / warn，不冒充 pass。
# ---------------------------------------------------------------------------

ROLE_NAMES = ["init_fit", "init_valid", "dev_stream", "candidate_gate", "locked_final", "old_domain_audit"]
ROLE_EXPECTED = {
    "init_fit": {"fit_eligible": True, "label_access": "available_before_deploy"},
    "init_valid": {"fit_eligible": False, "label_access": "available_before_deploy"},
    "dev_stream": {"fit_eligible": True, "label_access": "after_seal_ack"},
    "candidate_gate": {"fit_eligible": False, "label_access": "after_candidate_freeze"},
    "locked_final": {"fit_eligible": False, "label_access": "after_final_scoring_only"},
    "old_domain_audit": {"fit_eligible": False, "label_access": "audit_only"},
}
TASK_NAMES = ("gas", "bearing", "rul")
TASK_FACTS_KEY = {"gas": "gas", "bearing": "bearing", "rul": "cmapss"}
TASK_UNIT_KIND = {"gas": "batch", "bearing": "bearing", "rul": "engine"}
TASK_SUBDIR = {"gas": GAS_SUBDIR, "bearing": BEARING_SUBDIR, "rul": CMAPSS_SUBDIR}
TASK_DATASET_KEY = {"gas": "uci_gas_sensor_array_drift", "bearing": "xjtu_sy_bearing",
                    "rul": "nasa_cmapss"}
VALID_CHECK_STATUS = ("pass", "fail", "warn", "not_applicable")
BEARING_CONDITION_ORDER = ["35Hz12kN", "37.5Hz11kN", "40Hz10kN"]


class CheckLog:
    """收集校验项：status ∈ pass/fail/warn/not_applicable。"""

    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []

    def add(self, check_id: str, task: str, status: str, detail: str,
            evidence: Optional[Any] = None) -> None:
        if status not in VALID_CHECK_STATUS:
            raise ValueError("非法 status: {}".format(status))
        entry: Dict[str, Any] = {"id": check_id, "task": task, "status": status, "detail": detail}
        if evidence is not None:
            entry["evidence"] = evidence
        self.checks.append(entry)

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c["status"] == status)

    def has_fail(self) -> bool:
        return any(c["status"] == "fail" for c in self.checks)


def _short_list(items: List[Any], limit: int = 20) -> List[Any]:
    if len(items) <= limit:
        return list(items)
    return list(items[:limit]) + ["...(共 {} 项，仅列前 {})".format(len(items), limit)]


def _expect_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _expect_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class UnitResolver:
    """把配置里的 unit_id 解析为 dataset_audit/manifest 使用的规范 unit_id。

    规范命名（audit 侧）：
      gas      gas.batch1 ... gas.batch10
      bearing  bearing.<condition>.BearingX_Y
      rul      rul.FD001.train.unit1 / rul.FD001.test.unit1
    """

    def __init__(self, task: str, canonical_units: Iterable[str]) -> None:
        self.task = task
        self.canonical = set(canonical_units)
        self._by_code: Dict[str, str] = {}
        if task == "bearing":
            for uid in self.canonical:
                m = re.search(r"Bearing(\d+)_(\d+)$", uid)
                if m:
                    self._by_code.setdefault(
                        "Bearing{}_{}".format(int(m.group(1)), int(m.group(2))), uid)

    def resolve(self, raw: Any) -> Optional[str]:
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text:
            return None
        if text in self.canonical:
            return text
        if self.task == "gas":
            m = re.fullmatch(r"(?:gas\.)?batch0*(\d+)", text, re.I)
            if m:
                cand = "gas.batch{}".format(int(m.group(1)))
                return cand if cand in self.canonical else None
        elif self.task == "bearing":
            m = re.search(r"Bearing(\d+)_(\d+)", text, re.I)
            if m:
                code = "Bearing{}_{}".format(int(m.group(1)), int(m.group(2)))
                cond_map = {"1": "35Hz12kN", "2": "37.5Hz11kN", "3": "40Hz10kN"}
                cm = re.search(r"(\d+(?:\.\d+)?Hz\d+kN)", text)
                cond = cm.group(1) if cm else cond_map.get(m.group(1))
                if cond:
                    cand = "bearing.{}.{}".format(cond, code)
                    if cand in self.canonical:
                        return cand
                if code in self._by_code:
                    return self._by_code[code]
        elif self.task == "rul":
            m = re.search(r"(FD\d{3})[^A-Za-z0-9]*(train|test)[^0-9]*(\d+)", text, re.I)
            if m:
                cand = "rul.{}.{}.unit{}".format(m.group(1).upper(), m.group(2).lower(),
                                                 int(m.group(3)))
                return cand if cand in self.canonical else None
        return None


class TaskValidator:
    """单个任务切分配置的静态校验器。"""

    def __init__(self, task: str, cfg: Any, cfg_rel: str, facts: Dict[str, Any],
                 data_root: Path, manifest_units: Dict[str, Dict[str, Any]],
                 inventory: Dict[str, Any], log: CheckLog) -> None:
        self.task = task
        self.cfg = cfg if isinstance(cfg, dict) else {}
        self.cfg_rel = cfg_rel
        self.facts = facts
        self.facts_task = facts[TASK_FACTS_KEY[task]]
        self.data_root = data_root
        self.manifest_units = manifest_units
        self.inventory = inventory
        self.log = log
        self.units_meta = self.facts_task.get("static_facts_for_validate", {}).get("units", {})
        self.canonical = list(self.units_meta.keys())
        self.resolver = UnitResolver(task, self.canonical)
        self.role_units: Dict[str, List[str]] = {}
        self.role_ranges: Dict[str, List[Dict[str, Any]]] = {}
        self.role_cfgs: Dict[str, Dict[str, Any]] = {}
        self.holdout_selected: Dict[str, set] = {}
        self.holdout_by_unit: Dict[str, Dict[str, int]] = {}
        self._gas_labels: Optional[Dict[str, List[str]]] = None
        self.meta: Dict[str, Any] = {}

    # -- 公共小工具 ------------------------------------------------------
    def unit_rows(self, unit_id: str) -> int:
        info = self.units_meta.get(unit_id, {})
        if self.task == "bearing":
            return int(info.get("rows_total") or 0)
        return int(info.get("rows") or 0)

    def unit_file_count(self, unit_id: str) -> int:
        info = self.units_meta.get(unit_id, {})
        if self.task == "gas":
            return 1
        if self.task == "bearing":
            return int(info.get("file_count") or 0)
        return 1

    def gas_labels(self) -> Dict[str, List[str]]:
        if self._gas_labels is None:
            self._gas_labels = _load_gas_row_labels(self.data_root, self.canonical)
        return self._gas_labels

    # -- §1 基础结构 -----------------------------------------------------
    def validate_schema(self) -> None:
        cfg = self.cfg
        required = ["schema_version", "protocol_version", "task", "title", "status", "data_source",
                    "unit_model", "label_model", "roles", "holdout_rules", "streams",
                    "role_transitions", "windowing", "checks", "provenance"]
        missing = [k for k in required if k not in cfg]
        self.log.add("task.{}.schema.required_keys".format(self.task), self.task,
                     "fail" if missing else "pass",
                     "{} 顶层键{}".format(self.cfg_rel, "缺少: {}".format(missing) if missing else "齐全"))
        if cfg.get("task") != self.task:
            self.log.add("task.{}.schema.task_field".format(self.task), self.task, "fail",
                         "配置 task={!r} 与文件名不符".format(cfg.get("task")))
        else:
            self.log.add("task.{}.schema.task_field".format(self.task), self.task, "pass",
                         "task 字段一致")
        if cfg.get("status") not in ("draft", "frozen_for_development"):
            self.log.add("task.{}.schema.status".format(self.task), self.task, "fail",
                         "status={!r} 非法".format(cfg.get("status")))
        else:
            self.log.add("task.{}.schema.status".format(self.task), self.task, "pass",
                         "status={}".format(cfg.get("status")))
        for key in ("schema_version", "protocol_version"):
            if not _expect_string(cfg.get(key)):
                self.log.add("task.{}.schema.{}".format(self.task, key), self.task, "fail",
                             "{} 必须非空字符串".format(key))

    # -- §1 来源 ---------------------------------------------------------
    def validate_source(self) -> None:
        source = self.cfg.get("data_source")
        if not isinstance(source, dict):
            self.log.add("task.{}.source".format(self.task), self.task, "fail",
                         "data_source 缺失或不是对象")
            return
        expected_subdir = TASK_SUBDIR[self.task]
        subdir = source.get("source_subdir")
        if subdir != expected_subdir:
            self.log.add("task.{}.source.subdir".format(self.task), self.task, "fail",
                         "source_subdir={!r} 与审计布局 {!r} 不一致".format(subdir, expected_subdir))
        elif not (self.data_root / subdir).is_dir():
            self.log.add("task.{}.source.exists".format(self.task), self.task, "fail",
                         "数据根下找不到 source_subdir: {}".format(subdir))
        else:
            self.log.add("task.{}.source.exists".format(self.task), self.task, "pass",
                         "数据源存在: {}".format(subdir))
        if source.get("dataset_key") != TASK_DATASET_KEY[self.task]:
            self.log.add("task.{}.source.dataset_key".format(self.task), self.task, "warn",
                         "dataset_key={!r} 与审计事实 {!r} 不同".format(
                             source.get("dataset_key"), TASK_DATASET_KEY[self.task]))
        else:
            self.log.add("task.{}.source.dataset_key".format(self.task), self.task, "pass",
                         "dataset_key 与审计一致")
        for key in ("display_name", "provenance_class", "official_package_identity",
                    "license_note", "citation", "path_policy"):
            if not _expect_string(source.get(key)):
                self.log.add("task.{}.source.field.{}".format(self.task, key), self.task, "warn",
                             "data_source.{} 缺失或为空".format(key))
        # 真条文件级存在性：每个 unit 的文件必须存在（内容哈希统一在 cross 检查里经缓存核验）
        missing = []
        for role_units in self.role_units.values():
            for unit_id in role_units:
                for rel in self._unit_files(unit_id):
                    if not (self.data_root / rel).is_file():
                        missing.append(rel)
        if missing:
            self.log.add("task.{}.source.unit_files_exist".format(self.task), self.task, "fail",
                         "{} 个 unit 文件在数据根下不存在".format(len(missing)),
                         {"missing": _short_list(sorted(set(missing)), 10)})
        else:
            self.log.add("task.{}.source.unit_files_exist".format(self.task), self.task, "pass",
                         "各角色 unit 的文件均存在")

    def _unit_files(self, unit_id: str) -> List[str]:
        unit = self.manifest_units.get(unit_id)
        if unit:
            return [f["rel_path"] for f in unit.get("files", [])]
        if self.task == "gas":
            m = re.fullmatch(r"gas\.batch(\d+)", unit_id)
            return [GAS_SUBDIR + "/batch{}.dat".format(int(m.group(1)))] if m else []
        return []

    # -- §1 unit_model ---------------------------------------------------
    def validate_unit_model(self) -> None:
        unit_model = self.cfg.get("unit_model")
        if not isinstance(unit_model, dict):
            self.log.add("task.{}.unit_model".format(self.task), self.task, "fail",
                         "unit_model 缺失或不是对象")
            return
        kind = unit_model.get("unit_kind")
        if kind != TASK_UNIT_KIND[self.task]:
            self.log.add("task.{}.unit_model.kind".format(self.task), self.task, "fail",
                         "unit_kind={!r} 期望 {!r}".format(kind, TASK_UNIT_KIND[self.task]))
        else:
            self.log.add("task.{}.unit_model.kind".format(self.task), self.task, "pass",
                         "unit_kind 正确")
        if not _expect_string(unit_model.get("unit_id_format")):
            self.log.add("task.{}.unit_model.id_format".format(self.task), self.task, "warn",
                         "unit_id_format 缺失")
        if not _expect_bool(unit_model.get("natural_time_available")):
            self.log.add("task.{}.unit_model.natural_time".format(self.task), self.task, "fail",
                         "natural_time_available 必须是布尔值")
        basis = unit_model.get("order_basis")
        if not _expect_string(basis):
            self.log.add("task.{}.unit_model.order_basis".format(self.task), self.task, "fail",
                         "order_basis 缺失")
            return
        basis_l = basis.lower()
        if self.task == "gas":
            if "batch" in basis_l:
                self.log.add("task.gas.unit_model.order_basis", "gas", "pass",
                             "order_basis={}（等价 batch 批次序）".format(basis))
            else:
                self.log.add("task.gas.unit_model.order_basis", "gas", "fail",
                             "order_basis={!r} 未体现 batch 批次顺序".format(basis))
            natural_evidence = unit_model.get("natural_time_evidence")
            if _expect_string(natural_evidence):
                self.log.add("task.gas.unit_model.natural_time_claim", "gas", "pass",
                             "配置声明 natural_time_available=true 并显式限定为文档约定"
                             "（natural_time_evidence={}）；审计确认数据文件无时间戳、"
                             "批内行序不是时间顺序，二者不矛盾".format(natural_evidence),
                             {"natural_time_evidence": natural_evidence,
                              "natural_time_note": unit_model.get("natural_time_note"),
                              "explicit_time_field": self.facts_task.get(
                                  "time_order", {}).get("explicit_time_field"),
                              "in_file_time_order_verifiable": self.facts_task.get(
                                  "time_order", {}).get("in_file_time_order_verifiable")})
            else:
                self.log.add("task.gas.unit_model.natural_time_claim", "gas", "warn",
                             "配置声明 natural_time_available=true 但未登记证据边界；其依据只能是"
                             "UCI 官方批次-月份表（本机数据包内无该表、文件无时间戳），"
                             "静态审计无法从文件证实",
                             {"audit_time_order": self.facts_task.get("time_order")})
        elif self.task == "bearing":
            if "condition" in basis_l and "bearing" in basis_l:
                self.log.add("task.bearing.unit_model.order_basis", "bearing", "pass",
                             "order_basis={}（工况优先、轴承编号次序）".format(basis))
            else:
                self.log.add("task.bearing.unit_model.order_basis", "bearing", "fail",
                             "order_basis={!r} 未体现工况/轴承编号次序".format(basis))
            sampling = (self.cfg.get("data_source") or {}).get("sampling") if isinstance(
                self.cfg.get("data_source"), dict) else None
            public_spec = self.facts_task.get("public_spec", {})
            if isinstance(sampling, dict):
                mapping = {
                    "fs_hz": public_spec.get("sampling_frequency_hz"),
                    "points_per_file": public_spec.get("points_per_snapshot"),
                    "duration_s": public_spec.get("seconds_per_snapshot"),
                    "file_interval_min": public_spec.get("sampling_period_minutes"),
                }
                bad = {k: {"config": sampling.get(k), "audit": v}
                       for k, v in mapping.items() if sampling.get(k) != v}
                if sampling.get("file_index_is_time_order") is not True:
                    bad["file_index_is_time_order"] = {"config": sampling.get(
                        "file_index_is_time_order"), "audit_time_order": self.facts_task.get(
                        "time_order", {}).get("file_index_is_time_order")}
                self.log.add("task.bearing.unit_model.sampling", "bearing",
                             "fail" if bad else "pass",
                             "采样参数与审计公开说明一致性" if not bad else "采样参数与审计不一致",
                             {"mismatches": bad} if bad else {"sampling": sampling})
            gap_free = self.facts_task.get("time_order", {}).get("gap_free_sequences")
            if gap_free:
                self.log.add("task.bearing.unit_model.file_seq_continuity", "bearing", "pass",
                             "审计确认 15 台文件序号 1..N 连续无缺号（每文件 1.28s、间隔 1min）")
            else:
                self.log.add("task.bearing.unit_model.file_seq_continuity", "bearing", "fail",
                             "审计发现轴承文件序号存在缺号")
        elif self.task == "rul":
            if "subset" in basis_l and "unit" in basis_l:
                self.log.add("task.rul.unit_model.order_basis", "rul", "pass",
                             "order_basis={}（子集内 unit 编号序）".format(basis))
            else:
                self.log.add("task.rul.unit_model.order_basis", "rul", "fail",
                             "order_basis={!r} 未体现 subset/unit 次序".format(basis))
            # 子集属性与审计比对（readme 有误处以真实文件为准）
            props = (self.cfg.get("data_source") or {}).get("subset_properties")
            audit_subsets = self.facts_task.get("subsets", {})
            problems = []
            if isinstance(props, dict):
                for subset, claim in props.items():
                    actual = audit_subsets.get(subset)
                    if actual is None:
                        problems.append("{} 不在审计子集中".format(subset))
                        continue
                    a_train = actual.get("train", {}).get("unit_count")
                    a_test = actual.get("test", {}).get("unit_count")
                    a_cond = actual.get("train", {}).get("operating_conditions", {}).get(
                        "clustered_count")
                    if claim.get("train_units") != a_train:
                        problems.append("{} train_units {} != 实测 {}".format(
                            subset, claim.get("train_units"), a_train))
                    if claim.get("test_units") != a_test:
                        problems.append("{} test_units {} != 实测 {}".format(
                            subset, claim.get("test_units"), a_test))
                    if claim.get("conditions") != a_cond:
                        problems.append("{} conditions {} != 实测 {}".format(
                            subset, claim.get("conditions"), a_cond))
            else:
                problems.append("subset_properties 缺失")
            self.log.add("task.rul.data_source.subset_properties", "rul",
                         "fail" if problems else "pass",
                         "各子集 train/test 台数与工况数按真实文件核验",
                         {"problems": problems} if problems else None)
            readme_anomalies = (self.cfg.get("data_source") or {}).get("readme_anomalies")
            audit_anomalies = self.facts_task.get("readme_vs_actual", {}).get("anomalies", [])
            text = " ".join(readme_anomalies) if isinstance(readme_anomalies, list) else ""
            if audit_anomalies and not isinstance(readme_anomalies, list):
                self.log.add("task.rul.data_source.readme_anomalies", "rul", "warn",
                             "审计登记了 readme 与实测差异，但配置未列 readme_anomalies")
            elif isinstance(readme_anomalies, list) and (
                    "FD004" in text or "fd004" in text.lower()):
                self.log.add("task.rul.data_source.readme_anomalies", "rul", "pass",
                             "配置已登记 readme 与真实文件差异（FD004 台数/列说明）",
                             {"audit_anomalies": audit_anomalies})
            else:
                self.log.add("task.rul.data_source.readme_anomalies", "rul", "warn",
                             "配置 readme_anomalies 未覆盖审计登记的差异",
                             {"audit_anomalies": audit_anomalies})

    # -- §1 label_model --------------------------------------------------
    def validate_label_model(self) -> None:
        label_model = self.cfg.get("label_model")
        if not isinstance(label_model, dict):
            self.log.add("task.{}.label_model".format(self.task), self.task, "fail",
                         "label_model 缺失或不是对象")
            return
        status = label_model.get("label_status")
        if status not in ("available", "pending_official", "partially_available"):
            self.log.add("task.{}.label_model.status".format(self.task), self.task, "fail",
                         "label_status={!r} 非法".format(status))
        else:
            self.log.add("task.{}.label_model.status".format(self.task), self.task, "pass",
                         "label_status={}".format(status))
        if not _expect_string(label_model.get("target")):
            self.log.add("task.{}.label_model.target".format(self.task), self.task, "warn",
                         "label_model.target 缺失")
        if self.task == "gas":
            audit_classes = self.facts_task["classes"]["values"]
            if label_model.get("class_values") != audit_classes:
                self.log.add("task.gas.label_model.class_values", "gas", "fail",
                             "class_values 与实测 {!r} 不一致".format(audit_classes))
            else:
                self.log.add("task.gas.label_model.class_values", "gas", "pass",
                             "class_values 与实测类别 1..6 一致")
            for key in ("class_set_policy", "missing_class_metric_policy"):
                if not _expect_string(label_model.get(key)):
                    self.log.add("task.gas.label_model.{}".format(key), "gas", "warn",
                                 "{} 缺失".format(key))
            month_map = label_model.get("batch_month_map")
            if isinstance(month_map, dict):
                missing = [u for u in self.canonical if u not in month_map]
                self.log.add("task.gas.label_model.batch_month_map", "gas",
                             "fail" if missing else "pass",
                             "batch_month_map 覆盖 10 个 batch" if not missing else
                             "batch_month_map 缺少 unit: {}".format(missing),
                             {"note": "月份表来自 UCI 官方页面，静态审计无法从本地文件证实"})
            else:
                self.log.add("task.gas.label_model.batch_month_map", "gas", "warn",
                             "batch_month_map 缺失（批次时间序依据未登记）")
        else:
            if status == "available":
                self.log.add("task.{}.label_model.label_source".format(self.task), self.task,
                             "warn", "声明 label available，但审计事实无逐样本官方标签，需 notes 说明来源")

    # -- §2 roles --------------------------------------------------------
    def parse_roles(self) -> None:
        roles = self.cfg.get("roles")
        if not isinstance(roles, dict):
            self.log.add("task.{}.roles.present".format(self.task), self.task, "fail",
                         "roles 缺失或不是对象")
            return
        missing = [r for r in ROLE_NAMES if r not in roles]
        extra = [r for r in roles if r not in ROLE_NAMES]
        self.log.add("task.{}.roles.six_keys".format(self.task), self.task,
                     "fail" if (missing or extra) else "pass",
                     "六个固定角色{}".format("缺少 {} / 多余 {}".format(missing, extra)
                                        if (missing or extra) else "齐全"))
        resolver_issues: List[Dict[str, Any]] = []
        for role in ROLE_NAMES:
            rc = roles.get(role)
            self.role_cfgs[role] = rc if isinstance(rc, dict) else {}
            self.role_units[role] = []
            self.role_ranges[role] = []
            if not isinstance(rc, dict):
                self.log.add("task.{}.roles.{}.shape".format(self.task, role), self.task, "fail",
                             "角色 {} 缺失或不是对象".format(role))
                continue
            for key in ("purpose",):
                if not _expect_string(rc.get(key)):
                    self.log.add("task.{}.roles.{}.purpose".format(self.task, role), self.task,
                                 "warn", "角色 {} 缺少 {}".format(role, key))
            raw_units = None
            for key in ("unit_ids", "units"):
                if key in rc:
                    raw_units = rc[key]
                    break
            if raw_units is not None:
                if not isinstance(raw_units, list):
                    self.log.add("task.{}.roles.{}.units".format(self.task, role), self.task,
                                 "fail", "角色 {} 的 {} 不是数组".format(role, key))
                    continue
                units: List[str] = []
                for raw in raw_units:
                    uid = self.resolver.resolve(raw)
                    if uid is None:
                        resolver_issues.append({"role": role, "raw_unit": raw})
                    else:
                        units.append(uid)
                if len(units) != len(set(units)):
                    self.log.add("task.{}.roles.{}.unit_duplicate".format(self.task, role),
                                 self.task, "fail", "角色 {} 内 unit 重复".format(role))
                self.role_units[role] = units
            elif "unit_ranges" in rc:
                if self.task != "rul":
                    self.log.add("task.{}.roles.{}.unit_ranges".format(self.task, role), self.task,
                                 "fail", "只有 rul 允许 unit_ranges")
                self._parse_role_ranges(role, rc.get("unit_ranges"), resolver_issues)
            else:
                self.log.add("task.{}.roles.{}.units".format(self.task, role), self.task, "fail",
                             "角色 {} 缺少 unit_ids/units/unit_ranges".format(role))
            # fit_eligible / label_access / 布尔 flag
            expected = ROLE_EXPECTED[role]
            label_status = (self.cfg.get("label_model") or {}).get("label_status") \
                if isinstance(self.cfg.get("label_model"), dict) else None
            problems = []
            fit_eligible = rc.get("fit_eligible")
            if fit_eligible is not expected["fit_eligible"]:
                problems.append("fit_eligible={!r} 期望 {!r}".format(fit_eligible,
                                                                     expected["fit_eligible"]))
            actual_access = rc.get("label_access")
            allowed_access = {expected["label_access"]}
            if label_status in ("pending_official", "partially_available") and role in (
                    "init_fit", "init_valid"):
                allowed_access.add("pending_official")
            if actual_access not in allowed_access:
                problems.append("label_access={!r} 期望 {}".format(actual_access,
                                                                   sorted(allowed_access)))
            if not _expect_bool(rc.get("replay_eligible")):
                problems.append("replay_eligible 必须是布尔值")
            if not _expect_bool(rc.get("tunable_for_strategy")):
                problems.append("tunable_for_strategy 必须是布尔值")
            if role == "dev_stream" and rc.get("fit_eligible") is True and not _expect_string(
                    rc.get("fit_eligibility_note")):
                problems.append("dev_stream fit_eligible=true 但缺少 fit_eligibility_note")
            self.log.add("task.{}.roles.{}.flags".format(self.task, role), self.task,
                         "fail" if problems else "pass",
                         "角色 {} fit/label_access 静态约束".format(role),
                         {"problems": problems} if problems else
                         {"fit_eligible": fit_eligible, "label_access": actual_access})
        if resolver_issues:
            self.log.add("task.{}.roles.units_resolvable".format(self.task), self.task, "fail",
                         "{} 个角色 unit 无法解析为审计清单中的 unit".format(
                             len(resolver_issues)),
                         {"unresolved": _short_list(resolver_issues)})
        else:
            self.log.add("task.{}.roles.units_resolvable".format(self.task), self.task, "pass",
                         "六个角色的 unit 均可解析")

    def _parse_role_ranges(self, role: str, ranges: Any, resolver_issues: List[Dict[str, Any]]) -> None:
        if not isinstance(ranges, list):
            self.log.add("task.{}.roles.{}.unit_ranges".format(self.task, role), self.task,
                         "fail", "unit_ranges 不是数组")
            return
        units: List[str] = []
        parsed: List[Dict[str, Any]] = []
        problems: List[str] = []
        for index, spec in enumerate(ranges):
            expanded, issues = self._expand_rul_range(spec, "roles.{}.unit_ranges[{}]".format(
                role, index))
            problems.extend(issues)
            if expanded is not None:
                parsed.append(dict(spec, unit_ids=expanded))
                units.extend(expanded)
        if len(units) != len(set(units)):
            problems.append("unit_ranges 展开后存在重复 unit")
        # 同 (subset,split) 内范围不得重叠（连续/留空由时间序检查核验）
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for spec in parsed:
            groups.setdefault((spec["subset"], spec["split"]), []).append(spec)
        for (subset, split), specs in groups.items():
            ordered = sorted(specs, key=lambda s: s["start"])
            for prev, nxt in zip(ordered, ordered[1:]):
                if nxt["start"] <= prev["end"]:
                    problems.append("{}/{} 范围重叠: {}-{} 与 {}-{}".format(
                        subset, split, prev["start"], prev["end"], nxt["start"], nxt["end"]))
        self.role_ranges[role] = parsed
        self.role_units[role] = units
        if problems:
            self.log.add("task.{}.roles.{}.ranges".format(self.task, role), self.task, "fail",
                         "rul 角色 {} 的 unit_ranges 非法".format(role),
                         {"problems": _short_list(problems, 15)})
        else:
            self.log.add("task.{}.roles.{}.ranges".format(self.task, role), self.task, "pass",
                         "rul 角色 {} 的 {} 个 unit_range 合法且同子集不重叠".format(
                             role, len(parsed)),
                         {"ranges": parsed})

    def _expand_rul_range(self, spec: Any, where: str) -> Tuple[Optional[List[str]], List[str]]:
        problems: List[str] = []
        if not isinstance(spec, dict):
            return None, ["{} 不是对象".format(where)]
        subset = spec.get("subset")
        split = spec.get("split")
        start = spec.get("start")
        end = spec.get("end")
        subsets = self.facts_task.get("subsets", {})
        if subset not in subsets:
            problems.append("{} subset={!r} 不存在".format(where, subset))
        if split not in ("train", "test"):
            problems.append("{} split={!r} 非法".format(where, split))
        if not _is_int(start) or not _is_int(end) or start < 1 or end < start:
            problems.append("{} start/end 非法: {!r}/{!r}".format(where, start, end))
        if problems:
            return None, problems
        ids = ["rul.{}.{}.unit{}".format(subset, split, n) for n in range(start, end + 1)]
        missing = [uid for uid in ids if uid not in self.resolver.canonical]
        if missing:
            return None, ["{} 展开后有 {} 个 unit 不在审计清单: {}".format(
                where, len(missing), _short_list(missing, 5))]
        return ids, []

    # -- §2 unit 分配：全覆盖 + 互斥（含行级 holdout 例外） ------------------
    def _holdout_target_roles(self) -> Dict[str, List[str]]:
        """holdout 规则 id -> target_role（该角色是行级留出目标，允许与源 unit 共用设备）。"""
        out: Dict[str, List[str]] = {}
        rules = self.cfg.get("holdout_rules")
        if isinstance(rules, list):
            for rule in rules:
                if isinstance(rule, dict) and _expect_string(rule.get("id")):
                    out[rule["id"]] = [str(rule.get("target_role"))]
        return out

    def validate_unit_assignment(self) -> None:
        assignment: Dict[str, List[str]] = {}
        for role, units in self.role_units.items():
            for uid in units:
                assignment.setdefault(uid, []).append(role)
        unassigned = [uid for uid in self.canonical if uid not in assignment]
        if unassigned:
            self.log.add("task.{}.units.coverage".format(self.task), self.task, "fail",
                         "{} 个审计 unit 未出现在任何角色".format(len(unassigned)),
                         {"unassigned_units": _short_list(unassigned)})
        else:
            self.log.add("task.{}.units.coverage".format(self.task), self.task, "pass",
                         "{} 个 unit 全部纳入角色分配".format(len(self.canonical)))
        holdout_ids = set(self._holdout_target_roles())
        holdout_modes = {role: (self.role_cfgs.get(role) or {}).get("row_selection")
                         for role in ROLE_NAMES}
        overlap_ok = True
        overlaps: List[Dict[str, Any]] = []
        for uid, roles in assignment.items():
            if len(roles) <= 1:
                continue
            if len(roles) == 2:
                holdout_role = next((r for r in roles if isinstance(
                    holdout_modes.get(r), dict) and holdout_modes[r].get("mode") == "holdout"),
                    None)
                other_role = next((r for r in roles if r != holdout_role), None)
                if holdout_role and other_role:
                    ids = holdout_modes[holdout_role].get("holdout_ids") or []
                    other_sel = holdout_modes.get(other_role)
                    other_ids = other_sel.get("holdout_ids") if isinstance(other_sel, dict) else None
                    explained = bool(ids) and set(ids) <= holdout_ids and other_ids is not None \
                        and set(ids) <= set(other_ids)
                    if explained:
                        continue
            overlap_ok = False
            overlaps.append({"unit": uid, "roles": roles})
        if overlap_ok:
            self.log.add("task.{}.units.exclusive".format(self.task), self.task, "pass",
                         "unit 角色分配互斥（gas 的 old_domain_audit 行级 holdout 目标角色按契约 §3 "
                         "允许与源角色共用 unit，已在行级覆盖检查中核验）")
        else:
            self.log.add("task.{}.units.exclusive".format(self.task), self.task, "fail",
                         "{} 个 unit 被分配到多个角色且无法用行级 holdout 规则解释".format(
                             len(overlaps)),
                         {"overlaps": _short_list(overlaps)})
        # 行级 holdout 目标角色的 unit 必须是 holdout 规则 source_units 的子集
        for role, rc in self.role_cfgs.items():
            sel = rc.get("row_selection")
            if not isinstance(sel, dict) or sel.get("mode") != "holdout":
                continue
            ids = sel.get("holdout_ids") or []
            rules = {r.get("id"): r for r in (self.cfg.get("holdout_rules") or [])
                     if isinstance(r, dict)}
            role_units = set(self.role_units.get(role, []))
            for rid in ids:
                rule = rules.get(rid)
                if rule is None:
                    self.log.add("task.{}.roles.{}.row_selection".format(self.task, role),
                                 self.task, "fail", "引用了不存在的 holdout id: {}".format(rid))
                    continue
                source_units = set()
                for raw in rule.get("source_units", []) if isinstance(
                        rule.get("source_units"), list) else []:
                    uid = self.resolver.resolve(raw)
                    if uid:
                        source_units.add(uid)
                if not role_units <= source_units:
                    self.log.add("task.{}.roles.{}.holdout_units".format(self.task, role),
                                 self.task, "fail",
                                 "角色 {} 的 unit 不是 holdout {} 的 source_units 子集".format(
                                     role, rid),
                                 {"role_units": _short_list(sorted(role_units)),
                                  "source_units": _short_list(sorted(source_units))})

    # -- §3 行级 holdout 重算 -------------------------------------------
    def validate_holdouts(self) -> None:
        rules = self.cfg.get("holdout_rules")
        if not isinstance(rules, list):
            self.log.add("task.{}.holdout.shape".format(self.task), self.task, "fail",
                         "holdout_rules 必须是数组")
            return
        ids_seen: set = set()
        for rule in rules:
            if not isinstance(rule, dict):
                self.log.add("task.{}.holdout.entry".format(self.task), self.task, "fail",
                             "holdout_rules 条目必须是对象")
                continue
            rid = rule.get("id")
            if not _expect_string(rid):
                self.log.add("task.{}.holdout.id".format(self.task), self.task, "fail",
                             "holdout 规则缺少 id")
                continue
            if rid in ids_seen:
                self.log.add("task.{}.holdout.{}.unique".format(self.task, rid), self.task,
                             "fail", "holdout id 重复")
            ids_seen.add(rid)
            self._validate_one_holdout(rid, rule)
        # 按 unit 的 fraction 之和 <= 1
        fractions: Dict[str, float] = {}
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            for raw in rule.get("source_units", []) if isinstance(rule.get("source_units"),
                                                                 list) else []:
                uid = self.resolver.resolve(raw)
                if uid:
                    fractions[uid] = fractions.get(uid, 0.0) + float(rule.get("fraction") or 0.0)
        over = {uid: f for uid, f in fractions.items() if f > 1.0 + 1e-9}
        self.log.add("task.{}.holdout.fraction_sum".format(self.task), self.task,
                     "fail" if over else "pass",
                     "同一源 unit 的 holdout fraction 之和 {} 1".format("超过" if over else "不超过"),
                     {"over": over} if over else {"fractions": fractions})
        # row_selection 模式与引用一致性
        has_holdout_rules = bool(rules)
        for role, rc in self.role_cfgs.items():
            sel = rc.get("row_selection")
            if not isinstance(sel, dict):
                if not has_holdout_rules:
                    self.log.add("task.{}.roles.{}.row_selection".format(self.task, role),
                                 self.task, "pass",
                                 "本任务无 holdout_rules，角色 {} 未声明 row_selection，"
                                 "按 all_rows 处理".format(role))
                else:
                    self.log.add("task.{}.roles.{}.row_selection".format(self.task, role),
                                 self.task, "fail",
                                 "任务存在 holdout_rules 但角色 {} 缺少 row_selection".format(role))
                continue
            mode = sel.get("mode")
            if mode not in ("all_rows", "all_except_holdouts", "holdout"):
                self.log.add("task.{}.roles.{}.row_selection_mode".format(self.task, role),
                             self.task, "fail",
                             "row_selection.mode={!r} 非法（契约 §3 支持 all_rows/"
                             "all_except_holdouts，行级 holdout 目标角色用 holdout）".format(mode))
                continue
            if mode in ("all_except_holdouts", "holdout"):
                ids = sel.get("holdout_ids")
                if not isinstance(ids, list) or not ids:
                    self.log.add("task.{}.roles.{}.row_selection_ids".format(self.task, role),
                                 self.task, "fail", "{} 模式必须给出 holdout_ids".format(mode))
                elif not set(ids) <= ids_seen:
                    self.log.add("task.{}.roles.{}.row_selection_ids".format(self.task, role),
                                 self.task, "fail", "引用不存在的 holdout id: {}".format(
                                     sorted(set(ids) - ids_seen)))
                else:
                    self.log.add("task.{}.roles.{}.row_selection".format(self.task, role),
                                 self.task, "pass",
                                 "row_selection 模式 {} 引用有效 holdout {}".format(mode, ids))
            else:
                self.log.add("task.{}.roles.{}.row_selection".format(self.task, role),
                             self.task, "pass", "row_selection=all_rows")

    def _validate_one_holdout(self, rid: str, rule: Dict[str, Any]) -> None:
        target = rule.get("target_role")
        if target not in ROLE_NAMES:
            self.log.add("task.{}.holdout.{}.target_role".format(self.task, rid), self.task,
                         "fail", "target_role={!r} 非法".format(target))
        elif ROLE_EXPECTED[target]["fit_eligible"]:
            self.log.add("task.{}.holdout.{}.target_role".format(self.task, rid), self.task,
                         "fail", "target_role={} 是 fit_eligible，留出行不得进训练".format(target))
        else:
            self.log.add("task.{}.holdout.{}.target_role".format(self.task, rid), self.task,
                         "pass", "target_role={}（非 fit 角色）".format(target))
        if not _is_int(rule.get("seed")):
            self.log.add("task.{}.holdout.{}.seed".format(self.task, rid), self.task, "fail",
                         "seed 必须是整数")
        ranking = re.sub(r"\s+", "", str(rule.get("ranking", "")).lower())
        if not ("sha256" in ranking and "salt" in ranking and "unit_id" in ranking
                and "row_index" in ranking):
            self.log.add("task.{}.holdout.{}.ranking".format(self.task, rid), self.task, "fail",
                         "ranking={!r} 必须表达 sha256(salt|unit_id|row_index)".format(
                             rule.get("ranking")))
        else:
            self.log.add("task.{}.holdout.{}.ranking".format(self.task, rid), self.task, "pass",
                         "ranking 公式符合契约")
        result = self._recompute_holdout(rid, rule)
        if result is None:
            return
        selected, detail = result
        self.holdout_selected[rid] = selected
        counts: Dict[str, int] = {}
        for unit_id, _row in selected:
            counts[unit_id] = counts.get(unit_id, 0) + 1
        self.holdout_by_unit[rid] = counts
        self.log.add("task.{}.holdout.{}.recompute".format(self.task, rid), self.task, "pass",
                     "已从真实数据按 sha256(salt|unit_id|row_index) 重算，选中 {} 行".format(
                         len(selected)),
                     dict(detail, selected_per_unit=dict(sorted(counts.items()))))
        expected = rule.get("expected_selected_rows")
        if _is_int(expected) and expected != len(selected):
            self.log.add("task.{}.holdout.{}.expected_rows".format(self.task, rid), self.task,
                         "fail", "配置 expected_selected_rows={} 与重算 {} 不一致".format(
                             expected, len(selected)))
        # 规则 recompute 文本交叉核对：合计 N 行 / 每单位每类留出量
        text = str(rule.get("recompute", ""))
        m_total = re.search(r"合计\s*(\d+)\s*行", text)
        if m_total:
            claimed_total = int(m_total.group(1))
            self.log.add("task.{}.holdout.{}.recompute_note_total".format(self.task, rid),
                         self.task, "fail" if claimed_total != len(selected) else "pass",
                         "规则文本称合计 {} 行，按真实数据重算 {} 行".format(
                             claimed_total, len(selected)),
                         {"claimed": claimed_total, "recomputed": len(selected)})
        claims = re.findall(r"(batch\d+)\s*每类\s*([\d]+(?:/[\d]+)+)\s*共\s*(\d+)\s*行", text)
        per_unit_class = detail.get("per_unit_class_selected") or {}
        per_unit_sel = detail.get("per_unit_selected") or {}
        if claims:
            problems: List[Dict[str, Any]] = []
            for unit_name, claim_str, claim_total in claims:
                uid = self.resolver.resolve(unit_name)
                claim = [int(x) for x in claim_str.split("/")]
                actual_map = per_unit_class.get(uid) if uid else None
                actual = list(actual_map.values()) if actual_map else None
                if actual != claim:
                    problems.append({"unit": unit_name, "claimed": claim, "recomputed": actual})
                claimed_sum = int(claim_total)
                if uid and per_unit_sel.get(uid) != claimed_sum:
                    problems.append({"unit": unit_name, "claimed_total": claimed_sum,
                                     "recomputed_total": per_unit_sel.get(uid)})
            self.log.add("task.{}.holdout.{}.recompute_note_units".format(self.task, rid),
                         self.task, "fail" if problems else "pass",
                         "规则文本每单位×每类留出量与重算{}".format(
                             "不一致" if problems else "一致"),
                         {"problems": problems} if problems else
                         {"claims_checked": len(claims)})
        # 分层口径登记：配置文本=逐源单位×逐类别；契约 §3“每类内”字面=全局按类。
        global_info = detail.get("global_interpretation") or {}
        if global_info.get("per_unit") and per_unit_sel and \
                global_info["per_unit"] != per_unit_sel:
            self.log.add("task.{}.holdout.{}.stratification_interpretation".format(
                self.task, rid), self.task, "warn",
                "holdout 分层口径有两种可解释：配置 recompute 文本为“逐源单位×逐类别”，"
                "契约 §3“在每类内”字面可读作“全局按类”。两者总行数相同但逐单位分配不同；"
                "本校验以配置文本为准，运行时实现须与之对齐",
                {"per_unit_per_class": per_unit_sel,
                 "global_per_class": global_info.get("per_unit"),
                 "same_total": global_info.get("total") == len(selected)})
        else:
            self.log.add("task.{}.holdout.{}.stratification_interpretation".format(
                self.task, rid), self.task, "pass",
                "holdout 分层口径唯一（逐源单位×逐类别与全局按类得到相同逐单位分配）")

    def _recompute_holdout(self, rid: str, rule: Dict[str, Any]) -> Optional[Tuple[set, Dict[str, Any]]]:
        salt = rule.get("salt")
        fraction = rule.get("fraction")
        if not _expect_string(salt):
            self.log.add("task.{}.holdout.{}.salt".format(self.task, rid), self.task, "fail",
                         "salt 必须非空字符串")
            return None
        if not isinstance(fraction, (int, float)) or not (0.0 < float(fraction) <= 1.0):
            self.log.add("task.{}.holdout.{}.fraction".format(self.task, rid), self.task, "fail",
                         "fraction={!r} 必须在 (0,1]".format(fraction))
            return None
        fraction = float(fraction)
        source_units = rule.get("source_units")
        if not isinstance(source_units, list) or not source_units:
            self.log.add("task.{}.holdout.{}.source_units".format(self.task, rid), self.task,
                         "fail", "source_units 必须是非空数组")
            return None
        resolved: List[str] = []
        bad: List[Any] = []
        for raw in source_units:
            uid = self.resolver.resolve(raw)
            (resolved.append(uid) if uid else bad.append(raw))
        if bad:
            self.log.add("task.{}.holdout.{}.source_units".format(self.task, rid), self.task,
                         "fail", "source_units 无法解析", {"unresolved": bad})
            return None
        stratify = rule.get("stratify_by", "none")
        labels_by_unit: Dict[str, List[str]] = {}
        if self.task == "gas":
            labels_by_unit = self.gas_labels()
        elif stratify not in ("none", None, ""):
            self.log.add("task.{}.holdout.{}.stratify".format(self.task, rid), self.task, "warn",
                         "{} 无逐行官方标签，stratify_by={!r} 退化为 none".format(
                             self.task, stratify))
            stratify = "none"
        strata_rows: Dict[str, List[str]] = {}
        for unit_id in resolved:
            labels = labels_by_unit.get(unit_id, [])
            nrows = len(labels) if self.task == "gas" else self.unit_rows(unit_id)
            if stratify == "label":
                strata_rows[unit_id] = [labels[row_index] for row_index in range(nrows)]
            elif stratify in ("none", None, ""):
                strata_rows[unit_id] = ["__all__"] * nrows
            else:
                strata_rows[unit_id] = [labels[row_index] if labels else "__custom__"
                                        for row_index in range(nrows)]

        def _ceil_count(n: int) -> int:
            return int(-(-(fraction * n) // 1)) if n else 0

        # 主口径（与 gas.json holdout_rules[0].recompute 文本一致）：逐源单位 × 逐类别
        selected: set = set()
        per_stratum: Dict[str, Any] = {}
        per_unit_class_selected: Dict[str, Dict[str, int]] = {}
        per_unit_selected: Dict[str, int] = {}
        for unit_id in resolved:
            for stratum_key in sorted(set(strata_rows[unit_id])):
                items = []
                for row_index, label in enumerate(strata_rows[unit_id]):
                    if label != stratum_key:
                        continue
                    digest = hashlib.sha256(
                        "{}|{}|{}".format(salt, unit_id, row_index).encode("utf-8")).hexdigest()
                    items.append((digest, row_index))
                items.sort()
                take = _ceil_count(len(items))
                chosen = items[:take]
                key = "{}|{}".format(unit_id, stratum_key)
                per_stratum[key] = {"available": len(items), "selected": len(chosen)}
                per_unit_class_selected.setdefault(unit_id, {})[stratum_key] = len(chosen)
                per_unit_selected[unit_id] = per_unit_selected.get(unit_id, 0) + len(chosen)
                for _digest, row_index in chosen:
                    selected.add((unit_id, row_index))
        # 备选口径（契约 §3 “每类内”字面：全局按类分层）——仅用于口径歧义登记
        global_selected: set = set()
        global_per_unit: Dict[str, int] = {}
        strata_global: Dict[str, List[Tuple[str, str, int]]] = {}
        for unit_id in resolved:
            for row_index, label in enumerate(strata_rows[unit_id]):
                digest = hashlib.sha256(
                    "{}|{}|{}".format(salt, unit_id, row_index).encode("utf-8")).hexdigest()
                strata_global.setdefault(str(label), []).append((digest, unit_id, row_index))
        for key in sorted(strata_global):
            items = sorted(strata_global[key])
            for _digest, unit_id, row_index in items[:_ceil_count(len(items))]:
                global_selected.add((unit_id, row_index))
                global_per_unit[unit_id] = global_per_unit.get(unit_id, 0) + 1
        return selected, {
            "source_units": resolved,
            "strata": per_stratum,
            "per_unit_class_selected": {unit: dict(sorted(v.items()))
                                        for unit, v in sorted(per_unit_class_selected.items())},
            "per_unit_selected": dict(sorted(per_unit_selected.items())),
            "global_interpretation": {
                "per_unit": dict(sorted(global_per_unit.items())),
                "total": len(global_selected),
                "note": "全局按类分层（契约字面读法）；仅作口径对照，不作为主口径",
            },
            "selected_total": len(selected),
            "row_index_definition": ("气体：0 起的 .dat 数据行号；轴承：0 起的快照文件序号(file_seq-1)；"
                                     "RUL：0 起的 cycle 偏移(cycle-1)"),
        }

    # -- 角色行数/支持数核账 ---------------------------------------------
    def role_row_account(self, role: str) -> Dict[str, Any]:
        """返回角色行数、per-unit 行数、gas per-class 支持（已应用行级 holdout）。"""
        rc = self.role_cfgs.get(role) or {}
        sel = rc.get("row_selection") if isinstance(rc.get("row_selection"), dict) else {}
        mode = sel.get("mode", "all_rows")
        ids = sel.get("holdout_ids") or []
        holdout_counts: Dict[str, Dict[str, int]] = {}
        if mode in ("all_except_holdouts", "holdout"):
            for rid in ids:
                counts = self.holdout_by_unit.get(rid)
                if not counts:
                    continue
                for unit_id, n in counts.items():
                    holdout_counts.setdefault(unit_id, {})
                    holdout_counts[unit_id][rid] = n
        per_unit: Dict[str, int] = {}
        for unit_id in self.role_units.get(role, []):
            base = self.unit_rows(unit_id)
            subtract = sum(holdout_counts.get(unit_id, {}).values())
            if mode == "all_rows":
                per_unit[unit_id] = base
            elif mode == "all_except_holdouts":
                per_unit[unit_id] = base - subtract
            else:  # holdout
                per_unit[unit_id] = subtract
        result: Dict[str, Any] = {
            "mode": mode,
            "row_selection": sel,
            "unit_count": len(self.role_units.get(role, [])),
            "rows": sum(per_unit.values()),
            "per_unit_rows": per_unit,
        }
        if self.task == "gas":
            counts: Dict[str, int] = {}
            labels = self.gas_labels()
            for unit_id in self.role_units.get(role, []):
                info = self.units_meta.get(unit_id, {})
                unit_counts = info.get("class_counts", {})
                for label, n in unit_counts.items():
                    counts[label] = counts.get(label, 0) + int(n)
            if mode == "all_except_holdouts":
                for rid in ids:
                    selected = self.holdout_selected.get(rid)
                    if not selected:
                        continue
                    for unit_id, row_index in selected:
                        if unit_id in per_unit:  # 只计入角色覆盖的 unit
                            label = labels[unit_id][row_index]
                            counts[label] = counts.get(label, 0) - 1
            elif mode == "holdout":
                counts = {label: 0 for label in self.facts_task["classes"]["values"]}
                for rid in ids:
                    selected = self.holdout_selected.get(rid)
                    if not selected:
                        continue
                    for unit_id, row_index in selected:
                        if unit_id in per_unit:
                            label = labels[unit_id][row_index]
                            counts[label] = counts.get(label, 0) + 1
            result["class_counts"] = {k: v for k, v in sorted(counts.items(), key=lambda kv: int(kv[0]))}
            result["missing_classes"] = [c for c in self.facts_task["classes"]["values"]
                                         if counts.get(c, 0) == 0]
        return result

    def validate_role_expectations(self) -> None:
        expected_rows: Dict[str, Any] = {}
        expected_units: Dict[str, Any] = {}
        expected_files: Dict[str, Any] = {}
        for role in ROLE_NAMES:
            rc = self.role_cfgs.get(role) or {}
            account = self.role_row_account(role)
            expected_rows[role] = account
            if _is_int(rc.get("expected_rows")):
                if rc["expected_rows"] != account["rows"]:
                    self.log.add("task.{}.roles.{}.expected_rows".format(self.task, role),
                                 self.task, "fail",
                                 "角色 {} expected_rows={} 与按 unit/行级 holdout 重算 {} 不一致".format(
                                     role, rc["expected_rows"], account["rows"]),
                                 account)
                else:
                    self.log.add("task.{}.roles.{}.expected_rows".format(self.task, role),
                                 self.task, "pass",
                                 "角色 {} expected_rows={} 与重算一致".format(
                                     role, rc["expected_rows"]),
                                 {"per_unit_rows": account["per_unit_rows"]})
            if _is_int(rc.get("expected_units")):
                if rc["expected_units"] != account["unit_count"]:
                    self.log.add("task.{}.roles.{}.expected_units".format(self.task, role),
                                 self.task, "fail",
                                 "角色 {} expected_units={} != 实际 {}".format(
                                     role, rc["expected_units"], account["unit_count"]))
                else:
                    expected_units[role] = rc["expected_units"]
                    self.log.add("task.{}.roles.{}.expected_units".format(self.task, role),
                                 self.task, "pass",
                                 "角色 {} expected_units={} 与实际一致".format(
                                     role, rc["expected_units"]))
            if _is_int(rc.get("expected_files")):
                files = sum(self.unit_file_count(u) for u in self.role_units.get(role, []))
                expected_files[role] = files
                if rc["expected_files"] != files:
                    self.log.add("task.{}.roles.{}.expected_files".format(self.task, role),
                                 self.task, "fail",
                                 "角色 {} expected_files={} != 实际 {}".format(
                                     role, rc["expected_files"], files))
                else:
                    self.log.add("task.{}.roles.{}.expected_files".format(self.task, role),
                                 self.task, "pass",
                                 "角色 {} expected_files={} 与实际一致".format(
                                     role, rc["expected_files"]))
        # 行级总覆盖：每个 unit 在全部角色里的行数之和 == unit 总行数
        totals: Dict[str, int] = {uid: 0 for uid in self.canonical}
        for role in ROLE_NAMES:
            for unit_id, n in (self.role_row_account(role)["per_unit_rows"] or {}).items():
                totals[unit_id] = totals.get(unit_id, 0) + n
        problems = [{"unit": uid, "assigned_rows": n, "unit_rows": self.unit_rows(uid)}
                    for uid, n in totals.items() if n != self.unit_rows(uid)]
        self.log.add("task.{}.rows.coverage".format(self.task), self.task,
                     "fail" if problems else "pass",
                     "行级覆盖：每 unit 各角色行数之和 == 该 unit 总行数",
                     {"problems": _short_list(problems)} if problems else
                     {"units": len(totals),
                      "total_rows": sum(totals.values())})
        # gas 的角色支持数（含 holdout 后 init_fit）与 class_support_min
        if self.task == "gas":
            support = {role: {"rows": expected_rows[role]["rows"],
                              "unit_count": expected_rows[role]["unit_count"],
                              "class_counts": expected_rows[role]["class_counts"],
                              "missing_classes": expected_rows[role]["missing_classes"]}
                       for role in ROLE_NAMES}
            self.log.add("task.gas.support.roles", "gas", "pass",
                         "各角色（含 holdout 后 init_fit）逐类支持已从真实数据重算",
                         {"role_class_support": support})
            missing_by_role = {role: info["missing_classes"] for role, info in support.items()
                               if info["missing_classes"]}
            self.log.add("task.gas.support.missing_classes", "gas",
                         "warn" if missing_by_role else "pass",
                         "各角色缺类情况（缺类指标须按 missing_class_metric_policy 记不可判）"
                         if missing_by_role else "所有角色六类齐全",
                         {"missing_by_role": missing_by_role} if missing_by_role else None)
            self._validate_class_support_min(expected_rows)

    def _validate_class_support_min(self, accounts: Dict[str, Dict[str, Any]]) -> None:
        checks = self.cfg.get("checks")
        if not isinstance(checks, dict):
            return
        thresholds = checks.get("class_support_min")
        if thresholds is None:
            return
        if not isinstance(thresholds, dict):
            self.log.add("task.gas.support.class_support_min", "gas", "warn",
                         "checks.class_support_min 不是对象，未校验")
            return
        problems: List[str] = []
        notes: List[str] = []
        for key, threshold in thresholds.items():
            role = key
            is_total = False
            if key.endswith("_min_total"):
                role = key[: -len("_min_total")]
                is_total = True
            if role not in ROLE_NAMES or not _is_int(threshold):
                notes.append("未识别阈值项 {}={!r}（当前按 role 或 role_min_total 解释）".format(
                    key, threshold))
                continue
            account = accounts.get(role)
            if account is None:
                problems.append("{}: 无角色账本".format(key))
                continue
            if is_total:
                if account["rows"] < threshold:
                    problems.append("{}: 角色 {} 总行数 {} < 阈值 {}".format(
                        key, role, account["rows"], threshold))
                continue
            counts = account["class_counts"]
            below = {label: n for label, n in counts.items() if n < threshold}
            if below:
                problems.append("{}: 角色 {} 逐类支持低于 {}: {}".format(
                    key, role, threshold, below))
                notes.append("{}: {} 低于阈值的类 {}".format(role, threshold, sorted(below)))
        self.log.add("task.gas.support.class_support_min", "gas",
                     "fail" if problems else "pass",
                     "checks.class_support_min 阈值检查",
                     {"problems": problems, "notes": notes,
                      "role_rows": {role: accounts[role]["rows"] for role in ROLE_NAMES}})
        # 门槛未通过时按“不可判/警告”口径追加一条记录（lead 约定）
        if problems:
            self.log.add("task.gas.support.class_support_unjudgeable", "gas", "warn",
                         "支持数低于预注册阈值：对应类别指标按不可判处理，门控不得据此宣称过门",
                         {"problems": problems})

    # -- §4 streams ------------------------------------------------------
    def _event_units(self, event: Dict[str, Any]) -> Tuple[Optional[List[str]], List[str]]:
        problems: List[str] = []
        units: List[str] = []
        if "unit_id" in event:
            uid = self.resolver.resolve(event.get("unit_id"))
            if uid is None:
                problems.append("event {} unit_id={!r} 无法解析".format(
                    event.get("event_id"), event.get("unit_id")))
            else:
                units.append(uid)
        elif "unit_range" in event:
            expanded, issues = self._expand_rul_range(event.get("unit_range"),
                                                      "event {}".format(event.get("event_id")))
            problems.extend(issues)
            if expanded:
                units.extend(expanded)
        elif "unit_ranges" in event:
            for index, spec in enumerate(event.get("unit_ranges") or []):
                expanded, issues = self._expand_rul_range(
                    spec, "event {} unit_ranges[{}]".format(event.get("event_id"), index))
                problems.extend(issues)
                if expanded:
                    units.extend(expanded)
        else:
            problems.append("event {} 缺少 unit_id/unit_range".format(event.get("event_id")))
        return (units if not problems else None), problems

    def validate_streams(self) -> None:
        streams = self.cfg.get("streams")
        if not isinstance(streams, dict):
            self.log.add("task.{}.streams".format(self.task), self.task, "fail",
                         "streams 缺失或不是对象")
            return
        dev_units = set(self.role_units.get("dev_stream", []))
        final_units = set(self.role_units.get("locked_final", []))
        event_ids: List[str] = []
        for name, expected_simulated, role_units in (
                ("dev", True, dev_units), ("final", False, final_units)):
            stream = streams.get(name)
            if not isinstance(stream, dict):
                self.log.add("task.{}.streams.{}".format(self.task, name), self.task, "fail",
                             "streams.{} 缺失或不是对象".format(name))
                continue
            if stream.get("simulated") is not expected_simulated:
                self.log.add("task.{}.streams.{}.simulated".format(self.task, name), self.task,
                             "fail", "streams.{}.simulated={!r} 期望 {}".format(
                                 name, stream.get("simulated"), expected_simulated))
            else:
                self.log.add("task.{}.streams.{}.simulated".format(self.task, name), self.task,
                             "pass", "streams.{} simulated={} 正确".format(name, expected_simulated))
            events = stream.get("events")
            if not isinstance(events, list) or not events:
                self.log.add("task.{}.streams.{}.events".format(self.task, name), self.task,
                             "fail", "streams.{}.events 必须是非空数组".format(name))
                continue
            problems: List[str] = []
            orders: List[int] = []
            scheduled_units: List[str] = []
            parsed_events: List[Dict[str, Any]] = []
            for event in events:
                if not isinstance(event, dict):
                    problems.append("event 不是对象")
                    continue
                event_id = event.get("event_id")
                if not _expect_string(event_id):
                    problems.append("event_id 缺失")
                else:
                    event_ids.append(event_id)
                order = event.get("order")
                if not _is_int(order):
                    problems.append("event {} order 非整数".format(event_id))
                else:
                    orders.append(order)
                units, issues = self._event_units(event)
                problems.extend(issues)
                if units:
                    scheduled_units.extend(units)
                    if role_units and not set(units) <= role_units:
                        extra = sorted(set(units) - role_units)
                        problems.append("event {} 的 unit 不在 {} 角色集合内: {}".format(
                            event_id, name, _short_list(extra, 5)))
                if event.get("prediction_seal") != "before_label_release":
                    problems.append("event {} prediction_seal 应为 before_label_release".format(
                        event_id))
                expected_release = "after_seal_ack" if name == "dev" else "after_final_scoring_only"
                if event.get("label_release") != expected_release:
                    problems.append("event {} label_release 应为 {}".format(
                        event_id, expected_release))
                if name == "dev":
                    fround = event.get("fit_eligible_from_round")
                    if not _is_int(fround) or fround < 1:
                        problems.append("event {} fit_eligible_from_round 必须 ≥1 整数".format(
                            event_id))
                    gate = event.get("gate_eligible_from_round")
                    if gate is not None and not _is_int(gate):
                        problems.append("event {} gate_eligible_from_round 必须为 null 或整数".format(
                            event_id))
                else:
                    if _is_int(event.get("fit_eligible_from_round")):
                        problems.append("final 事件 {} 不应有非空 fit_eligible_from_round".format(
                            event_id))
                parsed_events.append({"event": event, "units": units or [], "order": order})
            if len(orders) != len(set(orders)):
                problems.append("streams.{} 内 order 有重复".format(name))
            if problems:
                self.log.add("task.{}.streams.{}.events".format(self.task, name), self.task,
                             "fail", "streams.{} 事件字段/释放时点不符".format(name),
                             {"problems": _short_list(problems, 15)})
            else:
                self.log.add("task.{}.streams.{}.events".format(self.task, name), self.task,
                             "pass", "streams.{} 的 {} 个事件字段/释放时点符合契约".format(
                                 name, len(events)))
            scheduled = set(scheduled_units)
            extra = sorted(scheduled - role_units) if role_units else []
            missing = sorted(role_units - scheduled) if role_units else []
            if extra:
                self.log.add("task.{}.streams.{}.coverage".format(self.task, name), self.task,
                             "fail", "{} 流事件包含非 {} 角色 unit".format(name, name),
                             {"extra": _short_list(extra)})
            elif missing:
                self.log.add("task.{}.streams.{}.coverage".format(self.task, name), self.task,
                             "warn", "{} 角色有 {} 个 unit 未出现在 {} 流事件".format(
                                 name, len(missing), name), {"missing": _short_list(missing)})
            else:
                self.log.add("task.{}.streams.{}.coverage".format(self.task, name), self.task,
                             "pass", "{} 角色 unit 全部被 {} 流事件覆盖".format(name, name))
            self._validate_stream_time_order(name, parsed_events)
        if len(event_ids) != len(set(event_ids)):
            self.log.add("task.{}.streams.event_ids".format(self.task), self.task, "fail",
                         "event_id 跨 dev/final 重复")
        else:
            self.log.add("task.{}.streams.event_ids".format(self.task), self.task, "pass",
                         "event_id 全局唯一（{} 个）".format(len(event_ids)))

    def _validate_stream_time_order(self, name: str, parsed_events: List[Dict[str, Any]]) -> None:
        if not parsed_events:
            return
        ordered = sorted([e for e in parsed_events if _is_int(e["order"])],
                         key=lambda e: e["order"])
        problems: List[str] = []
        if self.task == "gas":
            batches = []
            for item in ordered:
                units = item["units"]
                if len(units) != 1:
                    continue
                m = re.fullmatch(r"gas\.batch(\d+)", units[0])
                if m:
                    batches.append(int(m.group(1)))
            if batches != sorted(batches) or len(batches) != len(set(batches)):
                problems.append("order 递增时 batch 编号不单调: {}".format(list(zip(
                    [e["order"] for e in ordered], batches))))
            self.log.add("task.gas.streams.{}.time_order".format(name), "gas",
                         "fail" if problems else "pass",
                         "gas {} 事件 order 与 batch 编号单调一致".format(name),
                         {"order_to_batch": list(zip([e["order"] for e in ordered], batches))}
                         if not problems else {"problems": problems})
        elif self.task == "bearing":
            ranks = {cond: index for index, cond in enumerate(BEARING_CONDITION_ORDER)}
            keys = []
            for item in ordered:
                units = item["units"]
                if len(units) != 1:
                    continue
                m = re.search(r"bearing\.(.+?)\.Bearing(\d+)_(\d+)", units[0])
                if m:
                    cond = m.group(1)
                    keys.append((ranks.get(cond, 99), int(m.group(2)), int(m.group(3))))
            if keys != sorted(keys) or len(keys) != len(set(keys)):
                problems.append("order 递增时 (工况,轴承号) 不单调: {}".format(list(zip(
                    [e["order"] for e in ordered], keys))))
            self.log.add("task.bearing.streams.{}.time_order".format(name), "bearing",
                         "fail" if problems else "pass",
                         "bearing {} 事件 order 与(工况,轴承号)顺序一致".format(name),
                         {"order_to_key": list(zip([e["order"] for e in ordered], keys))}
                         if not problems else {"problems": problems})
        else:  # rul
            groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
            for item in ordered:
                event = item["event"]
                ranges = []
                if "unit_range" in event:
                    ranges = [event["unit_range"]]
                elif "unit_ranges" in event:
                    ranges = event["unit_ranges"]
                for spec in ranges:
                    if isinstance(spec, dict):
                        groups.setdefault((spec.get("subset"), spec.get("split")), []).append(
                            {"start": spec.get("start"), "end": spec.get("end"),
                             "order": item["order"]})
            for key, specs in groups.items():
                specs_sorted = sorted(specs, key=lambda s: s["start"])
                for prev, nxt in zip(specs_sorted, specs_sorted[1:]):
                    if not (_is_int(prev["end"]) and _is_int(nxt["start"])):
                        problems.append("{} 范围缺 start/end".format(key))
                    elif nxt["start"] <= prev["end"]:
                        problems.append("{} range 重叠: {}-{} 与 {}-{}".format(
                            key, prev["start"], prev["end"], nxt["start"], nxt["end"]))
                    elif nxt["start"] != prev["end"] + 1:
                        problems.append("{} range 不连续: {} 后应为 {} 实为 {}".format(
                            key, prev["end"], prev["end"] + 1, nxt["start"]))
            self.log.add("task.rul.streams.{}.time_order".format(name), "rul",
                         "fail" if problems else "pass",
                         "rul {} 事件在同一 (subset,split) 内 unit range 连续、无重叠".format(name),
                         {"problems": _short_list(problems, 10)} if problems else
                         {"groups": {str(k): len(v) for k, v in groups.items()}})
        # 跨 dev/final 的自然顺序（gas 批号、bearing 工况序）
        if name == "final" and self.task in ("gas", "bearing"):
            dev_events = []
            dev = (self.cfg.get("streams") or {}).get("dev") if isinstance(
                self.cfg.get("streams"), dict) else None
            if isinstance(dev, dict) and isinstance(dev.get("events"), list):
                for event in dev["events"]:
                    if isinstance(event, dict):
                        units, _ = self._event_units(event)
                        if units:
                            dev_events.append(units)
            final_units_list = [item["units"] for item in ordered if item["units"]]
            combined = []
            for units in dev_events + final_units_list:
                if len(units) != 1:
                    continue
                if self.task == "gas":
                    m = re.fullmatch(r"gas\.batch(\d+)", units[0])
                    if m:
                        combined.append(int(m.group(1)))
                else:
                    m = re.search(r"bearing\.(.+?)\.Bearing(\d+)_(\d+)", units[0])
                    if m:
                        combined.append((BEARING_CONDITION_ORDER.index(m.group(1))
                                         if m.group(1) in BEARING_CONDITION_ORDER else 99,
                                         int(m.group(2)), int(m.group(3))))
            if combined != sorted(combined):
                self.log.add("task.{}.streams.cross_stream_order".format(self.task), self.task,
                             "warn",
                             "dev→final 的事件顺序在自然时间序上不单调（模拟流说明需覆盖）",
                             {"combined": combined})
            else:
                self.log.add("task.{}.streams.cross_stream_order".format(self.task), self.task,
                             "pass", "dev→final 事件顺序符合自然时间序",
                             {"combined": combined})

    def validate_transitions(self) -> None:
        transitions = self.cfg.get("role_transitions")
        if not isinstance(transitions, list) or not transitions:
            self.log.add("task.{}.transitions".format(self.task), self.task, "warn",
                         "role_transitions 缺失或为空")
            return
        problems: List[str] = []
        for index, transition in enumerate(transitions):
            if not isinstance(transition, dict):
                problems.append("第 {} 项不是对象".format(index))
                continue
            frm = str(transition.get("from", "")).lower()
            to = str(transition.get("to", "")).lower()
            if not frm or not to:
                problems.append("第 {} 项缺少 from/to".format(index))
                continue
            if not _expect_string(transition.get("condition")):
                problems.append("第 {} 项缺少 condition".format(index))
            effects = transition.get("effects")
            if not isinstance(effects, list) or not effects:
                problems.append("第 {} 项 effects 必须是非空数组".format(index))
            if "fit_eligible" in to:
                if "scored" not in frm:
                    problems.append("第 {} 项 to=fit_eligible 但 from 不含已评分(scored)".format(index))
                if "candidate_gate" in frm:
                    problems.append("第 {} 项 candidate_gate 不得作为 fit 来源".format(index))
                if "locked_final" in frm or "old_domain_audit" in frm:
                    problems.append("第 {} 项 locked_final/old_domain_audit 不得进入 fit".format(index))
        self.log.add("task.{}.transitions.rules".format(self.task), self.task,
                     "fail" if problems else "pass",
                     "role_transitions 转换规则自检（fit 来源必须已评分等）",
                     {"problems": _short_list(problems, 15)} if problems else
                     {"transitions": len(transitions)})

    # -- §6 windowing ----------------------------------------------------
    def validate_windowing(self) -> None:
        windowing = self.cfg.get("windowing")
        if self.task == "gas":
            self.log.add("task.gas.windowing", "gas", "pass" if windowing is None else "fail",
                         "gas windowing 必须为 null（实际 {}）".format(
                             "null" if windowing is None else "非 null"))
            return
        if not isinstance(windowing, dict):
            self.log.add("task.{}.windowing".format(self.task), self.task, "fail",
                         "{} windowing 缺失或不是对象".format(self.task))
            return
        problems: List[str] = []
        if windowing.get("no_cross_unit") is not True:
            problems.append("no_cross_unit 必须为 true")
        if windowing.get("causal_only") is not True:
            problems.append("causal_only 必须为 true")
        if windowing.get("unit") != TASK_UNIT_KIND[self.task]:
            problems.append("unit={!r} 期望 {!r}".format(windowing.get("unit"),
                                                         TASK_UNIT_KIND[self.task]))
        window = windowing.get("window")
        details: Dict[str, Any] = {}
        if not isinstance(window, dict):
            problems.append("window 缺失")
        else:
            mode = window.get("mode")
            if mode not in ("native_file", "sliding"):
                problems.append("window.mode={!r} 非法".format(mode))
            if mode == "sliding":
                width = window.get("width_cycles")
                stride = window.get("stride")
                if not _is_int(width) or width <= 0:
                    problems.append("sliding 模式 width_cycles 必须是正整数")
                if not _is_int(stride) or stride <= 0:
                    problems.append("sliding 模式 stride 必须是正整数")
                min_len = min((u["rows"] for u in self.units_meta.values()),
                              default=None)
                short_policy = window.get("short_sequence_policy") or windowing.get(
                    "short_sequence_policy")
                min_prefix = window.get("min_prefix", windowing.get("min_prefix"))
                if _is_int(width) and min_len is not None and width > min_len:
                    if _expect_string(short_policy):
                        self.log.add("task.{}.windowing.short_sequence".format(self.task),
                                     self.task, "pass",
                                     "width_cycles={} 大于最短序列 {}，但配置已给出 "
                                     "short_sequence_policy（min_prefix={}）：短序列用已有前缀构窗、"
                                     "不跳过/不填充未来值/不静默截断".format(
                                         width, min_len, min_prefix),
                                     {"min_sequence_length": min_len, "min_prefix": min_prefix,
                                      "short_sequence_policy": short_policy})
                    else:
                        self.log.add("task.{}.windowing.short_sequence".format(self.task),
                                     self.task, "warn",
                                     "width_cycles={} 大于最短序列 {}，且未声明短序列处理策略；"
                                     "需在运行时显式处理，不能静默截断".format(width, min_len),
                                     {"min_sequence_length": min_len})
                details["width_cycles"] = width
                details["min_sequence_length"] = min_len
            elif mode == "native_file":
                layout = self.facts_task.get("file_layout", {})
                audit_rows = layout.get("rows_per_file")
                columns = layout.get("columns")
                audit_columns = len(columns) if isinstance(columns, list) else columns
                if _is_int(window.get("width_points")) and window["width_points"] != audit_rows:
                    problems.append("width_points={} 与审计每文件行数 {} 不一致".format(
                        window["width_points"], audit_rows))
                if _is_int(window.get("channels")) and window["channels"] != audit_columns:
                    problems.append("channels={} 与审计列数 {} 不一致".format(
                        window["channels"], audit_columns))
                details["width_points"] = window.get("width_points")
                details["rows_per_file"] = audit_rows
                details["channels"] = window.get("channels")
                details["audit_columns"] = audit_columns
        if not _expect_string(windowing.get("feature_side_fit")):
            problems.append("feature_side_fit 缺失")
        if not _expect_string(windowing.get("normalization")):
            problems.append("normalization 缺失")
        self.log.add("task.{}.windowing".format(self.task), self.task,
                     "fail" if problems else "pass",
                     "windowing 声明（no_cross_unit/causal_only/窗口参数）",
                     dict(details, problems=problems) if problems else details)

    # -- §8 checks 期待值 -------------------------------------------------
    def _metric_candidates(self) -> Dict[str, Any]:
        if self.task == "gas":
            return {
                "expected_units": [self.facts_task["batch_count"]],
                "expected_files": [self.facts_task["batch_count"]],
                "expected_rows": [self.facts_task["total_rows"]],
            }
        if self.task == "bearing":
            return {
                "expected_units": [self.facts_task["bearing_count"]],
                "expected_files": [self.facts_task["total_files"]],
                "expected_rows": [self.facts_task["total_data_rows"]],
                "expected_rows_per_file": [self.facts_task["file_layout"]["rows_per_file"]],
            }
        units = self.units_meta
        train_units = [v for v in units.values() if v["split"] == "train"]
        test_units = [v for v in units.values() if v["split"] == "test"]
        return {
            "expected_units": [len(units)],
            "expected_train_rows": [sum(v["rows"] for v in train_units)],
            "expected_test_rows": [sum(v["rows"] for v in test_units)],
            "expected_rul_values": [len(self.facts_task["static_facts_for_validate"]["test_rul"])],
            "expected_files": [len(self.facts_task["subsets"]) * 3],
        }

    def validate_checks(self) -> None:
        checks = self.cfg.get("checks")
        if not isinstance(checks, dict) or not checks:
            self.log.add("task.{}.checks".format(self.task), self.task, "fail",
                         "checks 缺失或为空对象")
            return
        candidates = self._metric_candidates()
        problems: List[str] = []
        verified = 0
        unit_file_problems: List[Dict[str, Any]] = []
        known_flags = {
            "holdout_recompute_required", "role_disjoint_required", "time_order_required",
            "within_unit_time_forward_required", "no_cross_unit_windows_required",
            "label_definition_required_before_supervised_fit", "causal_windows_required",
            "unique_key_fields", "class_support_min", "thin_devices",
        }
        for key, value in checks.items():
            if key in known_flags:
                if key not in ("unique_key_fields", "class_support_min", "thin_devices") \
                        and not isinstance(value, bool):
                    self.log.add("task.{}.checks.{}".format(self.task, key), self.task, "warn",
                                 "checks.{} 声明值不是布尔: {!r}".format(key, value))
                continue
            if key == "expected_files_per_unit":
                if not isinstance(value, dict):
                    problems.append("expected_files_per_unit 不是对象")
                    continue
                for raw_unit, expected_files in value.items():
                    uid = self.resolver.resolve(raw_unit)
                    if uid is None:
                        unit_file_problems.append({"unit": raw_unit, "problem": "无法解析"})
                        continue
                    actual = self.unit_file_count(uid)
                    if actual != expected_files:
                        unit_file_problems.append({"unit": uid, "expected": expected_files,
                                                   "actual": actual})
                continue
            if not key.startswith("expected_"):
                self.log.add("task.{}.checks.{}".format(self.task, key), self.task, "warn",
                             "未识别的 checks 键 {}（本脚本能校验的是 expected_* 与 "
                             "class_support_min 等）".format(key))
                continue
            if key not in candidates:
                self.log.add("task.{}.checks.{}".format(self.task, key), self.task, "warn",
                             "未识别的期待项 {}，未参与校验".format(key))
                continue
            if value in candidates[key]:
                verified += 1
            else:
                problems.append("{}={} 与实测候选 {} 均不符".format(key, value, candidates[key]))
        if unit_file_problems:
            self.log.add("task.{}.checks.expected_files_per_unit".format(self.task), self.task,
                         "fail", "expected_files_per_unit 与审计逐台文件数不一致",
                         {"problems": _short_list(unit_file_problems)})
        else:
            log_status = "pass"
            detail = "expected_files_per_unit 与审计逐台文件数一致"
            if "expected_files_per_unit" not in checks:
                log_status = "not_applicable"
                detail = "配置未提供 expected_files_per_unit"
            self.log.add("task.{}.checks.expected_files_per_unit".format(self.task), self.task,
                         log_status, detail)
        self.log.add("task.{}.checks.expected".format(self.task), self.task,
                     "fail" if problems else "pass",
                     "checks 中 {} 个 expected_* 与审计 facts 一致".format(verified),
                     {"problems": problems} if problems else
                     {"verified_keys": sorted(k for k in checks if k.startswith("expected_"))})
        # checks.thin_devices：声明支持偏薄的设备清单，与审计文件数比对
        thin = checks.get("thin_devices")
        if thin is not None:
            if not isinstance(thin, list):
                self.log.add("task.{}.checks.thin_devices".format(self.task), self.task, "fail",
                             "checks.thin_devices 必须是数组")
            else:
                unresolved = []
                file_counts = {}
                for raw in thin:
                    uid = self.resolver.resolve(raw)
                    if uid is None:
                        unresolved.append(raw)
                    else:
                        file_counts[uid] = self.unit_file_count(uid)
                derived = {uid: self.unit_file_count(uid) for uid in self.canonical
                           if self.unit_file_count(uid) < 120}
                if unresolved:
                    self.log.add("task.{}.checks.thin_devices".format(self.task), self.task,
                                 "fail", "thin_devices 中存在无法解析的 unit",
                                 {"unresolved": unresolved})
                elif set(file_counts) == set(derived):
                    self.log.add("task.{}.checks.thin_devices".format(self.task), self.task,
                                 "pass",
                                 "checks.thin_devices 与审计支持偏薄设备（文件数<120）完全一致",
                                 {"thin_devices": file_counts,
                                  "criterion": "unit_file_count < 120（本脚本审计口径）"})
                else:
                    self.log.add("task.{}.checks.thin_devices".format(self.task), self.task,
                                 "warn",
                                 "checks.thin_devices 与审计口径（文件数<120）不完全一致；"
                                 "请确认阈值口径",
                                 {"declared": file_counts, "audit_derived": derived})

    # -- §8 支持数：bearing/rul 独立设备与支持 ---------------------------
    def validate_device_support(self) -> None:
        if self.task == "gas":
            self.log.add("task.gas.support.devices", "gas", "not_applicable",
                         "gas 以 batch 为评分单元，设备级支持见支持数检查")
            return
        roles = {}
        for role in ROLE_NAMES:
            units = self.role_units.get(role, [])
            if not units:
                continue
            role_info = {
                "unit_count": len(units),
                "rows": sum(self.unit_rows(u) for u in units),
            }
            if self.task == "bearing":
                role_info["file_count"] = sum(self.unit_file_count(u) for u in units)
                role_info["conditions"] = sorted({self.units_meta.get(u, {}).get("condition")
                                                  for u in units if self.units_meta.get(u)})
            else:
                role_info["subsets"] = sorted({self.units_meta.get(u, {}).get("subset")
                                               for u in units if self.units_meta.get(u)})
                role_info["rows_stats"] = summarize_numbers(
                    [self.unit_rows(u) for u in units if self.unit_rows(u) > 0])
            roles[role] = role_info
        if self.task == "bearing":
            thin = [u for u in self.canonical if self.unit_file_count(u) < 120]
            self.log.add("task.bearing.support.devices", "bearing", "pass" if not thin else "warn",
                         "独立设备数/文件支持：{}；支持较薄的台（文件数<120）: {}".format(
                             len(self.canonical), thin),
                         {"roles": roles, "thin_bearings": thin})
        else:
            self.log.add("task.rul.support.engines", "rul", "pass",
                         "独立发动机数/行支持", {"roles": roles})

    # -- 标签释放静态规则 + 运行时不可证明项 -----------------------------
    def validate_label_release_static(self) -> None:
        fit_roles = [role for role, rc in self.role_cfgs.items()
                     if isinstance(rc, dict) and rc.get("fit_eligible") is True]
        prohibited_fit = [role for role in fit_roles
                          if role in ("candidate_gate", "locked_final", "old_domain_audit")]
        if prohibited_fit:
            self.log.add("task.{}.label_release.fit_roles".format(self.task), self.task, "fail",
                         "以下角色 fit_eligible=true 但按契约不得参与训练: {}".format(
                             prohibited_fit))
        else:
            self.log.add("task.{}.label_release.fit_roles".format(self.task), self.task, "pass",
                         "locked_final/old_domain_audit/candidate_gate 均 fit_eligible=false；"
                         "fit 角色: {}".format(fit_roles))
        # dev_stream 的“已评分后才可拟合”是运行时时序，静态只能登记声明
        self.log.add("task.{}.label_release.runtime_order".format(self.task), self.task,
                     "not_applicable",
                     "“先封存预测、后开放标签、评分后才可进入后续 FIT/REPLAY”属运行时时序，"
                     "静态切分配置只能证明角色 flag 与字段声明；需由运行日志/封存哈希验证，"
                     "本脚本不冒充 pass",
                     {"dev_fit_eligibility_note": (self.role_cfgs.get("dev_stream") or {}).get(
                         "fit_eligibility_note")})

    # -- §8 重复文件/重复行 ----------------------------------------------
    def validate_duplicates(self) -> None:
        hashes: Dict[str, List[str]] = {}
        for entry in self.inventory.get("files", []):
            rel = entry.get("rel_path", "")
            if not rel.startswith(TASK_SUBDIR[self.task] + "/"):
                continue
            if entry.get("sha256"):
                hashes.setdefault(entry["sha256"], []).append(rel)
        groups = {h: paths for h, paths in hashes.items() if len(paths) > 1}
        if self.task == "gas":
            dup = self.facts_task.get("duplicate_analysis", {})
            detail = "全量 {} 行精确特征哈希去重：重复组 {}".format(
                dup.get("total_rows"), dup.get("duplicate_groups"))
            self.log.add("task.gas.duplicates.rows", "gas",
                         "pass" if dup.get("duplicate_groups") == 0 else "warn", detail,
                         dup)
        self.log.add("task.{}.duplicates.files".format(self.task), self.task,
                     "warn" if groups else "pass",
                     "同任务清单中内容完全相同的文件组数: {}".format(len(groups)),
                     {"groups": _short_list(list(groups.values()), 5)} if groups else None)

    # -- 备选方案 / provenance ------------------------------------------
    def validate_alternative_plan(self) -> None:
        plan = self.cfg.get("alternative_plan")
        if plan is None:
            self.log.add("task.{}.alternative_plan".format(self.task), self.task,
                         "not_applicable", "未提供备选方案")
            return
        problems: List[str] = []
        if plan.get("status") != "documented_not_active":
            problems.append("status 必须为 documented_not_active")
        if not _expect_string(plan.get("plan_id")):
            problems.append("plan_id 缺失")
        if not isinstance(plan.get("roles"), dict):
            problems.append("roles 缺失")
        self.log.add("task.{}.alternative_plan".format(self.task), self.task,
                     "fail" if problems else "pass",
                     "备选方案仅登记为文档用途（不参与 active 切分）",
                     {"problems": problems} if problems else {"plan_id": plan.get("plan_id")})

    def validate_provenance(self) -> None:
        provenance = self.cfg.get("provenance")
        if not isinstance(provenance, dict):
            self.log.add("task.{}.provenance".format(self.task), self.task, "warn",
                         "provenance 缺失")
            return
        problems: List[str] = []
        for key in ("created_at", "author", "audit_source"):
            if not _expect_string(provenance.get(key)):
                problems.append("{} 缺失".format(key))
        audit_source = provenance.get("audit_source")
        if _expect_string(audit_source) and "dataset_audit.json" not in audit_source:
            problems.append("audit_source 未指向 dataset_audit.json")
        unresolved = self.cfg.get("unresolved")
        if unresolved is not None:
            if not isinstance(unresolved, list):
                problems.append("unresolved 必须是数组")
            else:
                for item in unresolved:
                    if not isinstance(item, dict) or not all(
                            k in item for k in ("id", "item", "handling")):
                        problems.append("unresolved 条目缺 id/item/handling")
                        break
        self.log.add("task.{}.provenance".format(self.task), self.task,
                     "fail" if problems else "pass",
                     "provenance/unresolved 登记", {"problems": problems} if problems else None)

    # -- 汇总执行 --------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        self.validate_schema()
        if not isinstance(self.cfg.get("roles"), dict):
            self.meta = {"path": self.cfg_rel, "task": self.task}
            return self.meta
        self.parse_roles()
        self.validate_source()
        self.validate_unit_model()
        self.validate_label_model()
        self.validate_holdouts()
        self.validate_unit_assignment()
        self.validate_role_expectations()
        self.validate_windowing()
        self.validate_streams()
        self.validate_transitions()
        self.validate_checks()
        self.validate_device_support()
        self.validate_label_release_static()
        self.validate_duplicates()
        self.validate_alternative_plan()
        self.validate_provenance()
        self.meta = {
            "path": self.cfg_rel,
            "task": self.task,
            "schema_version": self.cfg.get("schema_version"),
            "protocol_version": self.cfg.get("protocol_version"),
            "status": self.cfg.get("status"),
            "data_source_subdir": (self.cfg.get("data_source") or {}).get("source_subdir")
            if isinstance(self.cfg.get("data_source"), dict) else None,
            "unit_kind": (self.cfg.get("unit_model") or {}).get("unit_kind")
            if isinstance(self.cfg.get("unit_model"), dict) else None,
            "label_status": (self.cfg.get("label_model") or {}).get("label_status")
            if isinstance(self.cfg.get("label_model"), dict) else None,
            "role_unit_counts": {role: len(units) for role, units in self.role_units.items()},
            "role_files": {role: sum(self.unit_file_count(u) for u in self.role_units.get(role, []))
                           for role in ROLE_NAMES},
            "role_rows": {role: self.role_row_account(role)["rows"] for role in ROLE_NAMES},
        }
        return self.meta


def _load_gas_row_labels(data_root: Path, unit_ids: Iterable[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for unit_id in unit_ids:
        m = re.fullmatch(r"gas\.batch(\d+)", unit_id)
        if not m:
            continue
        path = data_root / GAS_SUBDIR / "batch{}.dat".format(int(m.group(1)))
        labels: List[str] = []
        with path.open("r", encoding="ascii", newline="") as fh:
            for raw in fh:
                line = raw.rstrip("\n").rstrip("\r")
                if not line.strip():
                    continue
                labels.append(line.split(" ", 1)[0])
        out[unit_id] = labels
    return out


# ---- 跨任务 / data_protocol / 清单校验 --------------------------------------


def _validate_hash_and_manifest(dataset_audit: Dict[str, Any], inventory: Dict[str, Any],
                                manifest: Dict[str, Any], audit_digest: Dict[str, Any],
                                data_root: Path, out_dir: Path, rehash: bool,
                                log: CheckLog) -> None:
    facts = dataset_audit["datasets"]
    inv_files = inventory.get("files", [])
    inv_map = {f["rel_path"]: f for f in inv_files}
    summary = inventory.get("summary", {})
    cross = dataset_audit["cross_dataset"]
    problems = []
    if summary.get("file_count") != cross["file_count"]:
        problems.append("inventory 文件数 {} != facts {}".format(
            summary.get("file_count"), cross["file_count"]))
    if summary.get("total_bytes") != cross["total_bytes"]:
        problems.append("inventory 总字节 {} != facts {}".format(
            summary.get("total_bytes"), cross["total_bytes"]))
    log.add("cross.inventory.facts_consistency", "cross_task",
            "fail" if problems else "pass",
            "file_inventory 与 dataset_audit 文件数/总字节一致",
            {"problems": problems} if problems else
            {"file_count": summary.get("file_count"), "total_bytes": summary.get("total_bytes")})
    expected_id = digest_of({k: v for k, v in manifest.items() if k != "manifest_id"})
    log.add("cross.manifest.id", "cross_task",
            "fail" if expected_id != manifest.get("manifest_id") else "pass",
            "manifest_id 用规范化 JSON 重算",
            {"recomputed": expected_id, "stored": manifest.get("manifest_id")})
    missing: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    null_hash = 0
    for unit in manifest.get("units", []):
        for file_entry in unit.get("files", []):
            rel = file_entry.get("rel_path")
            inv = inv_map.get(rel)
            if inv is None:
                missing.append({"unit": unit.get("unit_id"), "rel_path": rel})
                continue
            if file_entry.get("sha256") is None or inv.get("sha256") is None:
                null_hash += 1
                continue
            if (file_entry.get("sha256") != inv.get("sha256")
                    or file_entry.get("size") != inv.get("size")
                    or file_entry.get("mtime_ns") != inv.get("mtime_ns")):
                mismatched.append({"unit": unit.get("unit_id"), "rel_path": rel})
    log.add("cross.manifest.inventory_consistency", "cross_task",
            "fail" if (missing or mismatched) else ("warn" if null_hash else "pass"),
            "manifest unit→文件 与 file_inventory 的 size/mtime/sha256 一致性",
            {"missing": _short_list(missing, 10), "mismatched": _short_list(mismatched, 10),
             "null_hash_entries": null_hash})
    fp_problems: List[Dict[str, Any]] = []
    inv_as_files = [{"rel_path": f["rel_path"], "size": f["size"], "mtime_ns": f["mtime_ns"]}
                    for f in inv_files]
    for fp in manifest.get("directories_metadata_only", []):
        recomputed = metadata_only_fingerprint(fp["rel_path"], inv_as_files, fp.get("label", ""))
        if (recomputed["fingerprint_sha256"] != fp.get("fingerprint_sha256")
                or recomputed["file_count"] != fp.get("file_count")
                or recomputed["total_bytes"] != fp.get("total_bytes")):
            fp_problems.append({"label": fp.get("label"), "problem": "指纹重算不一致"})
        if fp.get("kind") != "metadata_only" or fp.get("is_content_hash") is not False:
            fp_problems.append({"label": fp.get("label"),
                                "problem": "未显式标注 kind=metadata_only/is_content_hash=false"})
    log.add("cross.manifest.metadata_only_fingerprints", "cross_task",
            "fail" if fp_problems else "pass",
            "目录级 metadata_only 指纹存在、可重算且显式标注非内容哈希",
            {"problems": _short_list(fp_problems)} if fp_problems else
            {"directories": len(manifest.get("directories_metadata_only", [])),
             "note": "metadata_only=sha256(sorted rel_path|size|mtime_ns)，不是内容 SHA-256"})
    digest_problems: List[str] = []
    if audit_digest.get("dataset_audit_digest") != digest_of(dataset_audit):
        digest_problems.append("dataset_audit_digest 重算不一致")
    if audit_digest.get("file_inventory_digest") != digest_of(inventory):
        digest_problems.append("file_inventory_digest 重算不一致")
    if audit_digest.get("manifest_id") != manifest.get("manifest_id"):
        digest_problems.append("audit.digest.manifest_id 与 manifest 不一致")
    core = {k: v for k, v in audit_digest.items() if k != "audit_id"}
    if audit_digest.get("audit_id") != digest_of(core):
        digest_problems.append("audit_id 重算不一致")
    log.add("cross.audit_digest.consistent", "cross_task",
            "fail" if digest_problems else "pass",
            "audit.digest.json 与 dataset_audit/file_inventory/manifest 可复现摘要一致",
            {"problems": digest_problems} if digest_problems else
            {"audit_id": audit_digest.get("audit_id")})
    # 磁盘元数据
    on_disk_missing: List[str] = []
    on_disk_changed: List[Dict[str, Any]] = []
    for rel, entry in inv_map.items():
        path = data_root / rel
        if not path.is_file():
            on_disk_missing.append(rel)
            continue
        st = path.stat()
        if st.st_size != entry.get("size") or st.st_mtime_ns != entry.get("mtime_ns"):
            on_disk_changed.append({"rel_path": rel, "size": st.st_size,
                                    "mtime_ns": st.st_mtime_ns})
    log.add("cross.inventory.on_disk_metadata", "cross_task",
            "fail" if (on_disk_missing or on_disk_changed) else "pass",
            "磁盘文件 (size,mtime_ns) 与 file_inventory 一致",
            {"missing": _short_list(on_disk_missing, 10),
             "changed": _short_list(on_disk_changed, 10)}
            if (on_disk_missing or on_disk_changed) else
            {"files": len(inv_map)})
    # 内容哈希：优先用 .hash_cache.json 核验（不重复读 12GB）
    cache_path = out_dir / ".hash_cache.json"
    cache = load_hash_cache(cache_path)
    cache_missing: List[str] = []
    cache_mismatch: List[Dict[str, Any]] = []
    if not cache:
        log.add("cross.inventory.content_hash_via_cache", "cross_task", "warn",
                "未找到 .hash_cache.json，无法在 validate 内用缓存复核内容哈希；"
                "audit 清单本身含 sha256，可用 --rehash 强制重算")
    else:
        for rel, entry in inv_map.items():
            cached = cache.get(rel)
            if not isinstance(cached, dict) or cached.get("size") != entry.get("size") \
                    or cached.get("mtime_ns") != entry.get("mtime_ns"):
                cache_missing.append(rel)
            elif cached.get("sha256") != entry.get("sha256"):
                cache_mismatch.append({"rel_path": rel,
                                       "cache_sha256": cached.get("sha256"),
                                       "inventory_sha256": entry.get("sha256")})
        if cache_mismatch:
            log.add("cross.inventory.content_hash_via_cache", "cross_task", "fail",
                    "缓存中的内容哈希与 file_inventory 不一致", {"problems": cache_mismatch})
        elif cache_missing:
            targets = [{"rel_path": rel, "path": data_root / rel,
                        "size": inv_map[rel]["size"], "mtime_ns": inv_map[rel]["mtime_ns"]}
                       for rel in cache_missing]
            entries2, stats2 = build_inventory(targets, {}, max(1, DEFAULT_HASH_WORKERS), False)
            bad = [rel for rel in entries2 if entries2[rel]["sha256"] != inv_map[rel].get("sha256")]
            log.add("cross.inventory.content_hash_via_cache", "cross_task",
                    "fail" if bad else "warn",
                    "缓存命中 {} 个；{} 个缓存缺失的文件已重新计算并比对".format(
                        len(inv_map) - len(cache_missing), len(cache_missing)),
                    {"mismatched": bad, "rehash_seconds": round(
                        stats2.get("elapsed_seconds") or 0.0, 2)})
        else:
            log.add("cross.inventory.content_hash_via_cache", "cross_task", "pass",
                    "全部 {} 个文件的内容哈希经 .hash_cache.json 核验与 file_inventory 一致"
                    "（复用缓存，未重复读取全部数据）".format(len(inv_map)))
    if rehash:
        targets = [{"rel_path": f["rel_path"], "path": data_root / f["rel_path"],
                    "size": f["size"], "mtime_ns": f["mtime_ns"]} for f in inv_files]
        progress("[validate] --rehash：重新计算 {} 个文件 SHA-256 ...".format(len(targets)))
        entries3, stats3 = build_inventory(targets, {}, max(1, DEFAULT_HASH_WORKERS), False)
        bad = [rel for rel in entries3 if entries3[rel]["sha256"] != inv_map[rel].get("sha256")]
        log.add("cross.inventory.rehash", "cross_task", "fail" if bad else "pass",
                "已重算全部内容 SHA-256 并与清单比对" if not bad else
                "{} 个文件内容哈希不符".format(len(bad)),
                {"mismatched": _short_list(bad, 10),
                 "bytes_hashed": stats3["bytes_hashed"],
                 "elapsed_seconds": round(stats3.get("elapsed_seconds") or 0.0, 2)})
    else:
        log.add("cross.inventory.rehash", "cross_task", "not_applicable",
                "未使用 --rehash；本次未重算全量内容哈希（缓存核验已完成）")


def _validate_protocol(protocol: Any, protocol_rel: str, task_metas: Dict[str, Any],
                       config_hashes: Dict[str, Any], log: CheckLog) -> Dict[str, Any]:
    none_meta: Dict[str, Any] = {"path": protocol_rel}
    if not isinstance(protocol, dict):
        log.add("protocol.shape", "protocol", "fail", "{} 不是 JSON 对象".format(protocol_rel))
        return none_meta
    meta = {
        "path": protocol_rel,
        "schema_version": protocol.get("schema_version"),
        "protocol_version": protocol.get("protocol_version"),
        "status": protocol.get("status"),
        "sha256": config_hashes.get("protocol"),
    }
    required = ["schema_version", "protocol_version", "roles", "label_release",
                "role_transitions", "legal_overlaps", "forbidden",
                "initialization_branches", "evaluation", "task_bindings",
                "data_audit_binding"]
    missing = [k for k in required if k not in protocol]
    log.add("protocol.required_sections", "protocol", "fail" if missing else "pass",
            "data_protocol.json 必需小节", {"missing": missing} if missing else
            {"path": protocol_rel})
    # 角色定义与互斥声明
    roles = protocol.get("roles")
    if isinstance(roles, dict):
        missing_roles = [r for r in ROLE_NAMES if r not in roles]
        problems: List[str] = []
        for role in ROLE_NAMES:
            role_def = roles.get(role)
            if not isinstance(role_def, dict):
                continue
            expected_fit = ROLE_EXPECTED[role]["fit_eligible"]
            actual_fit = role_def.get("fit_eligible")
            if role == "dev_stream":
                if actual_fit not in (True, "delayed"):
                    problems.append("dev_stream fit_eligible={!r} 应为 true/delayed".format(actual_fit))
            elif actual_fit is not expected_fit:
                problems.append("{} fit_eligible={!r} 期望 {!r}".format(role, actual_fit, expected_fit))
            expected_access = ROLE_EXPECTED[role]["label_access"]
            actual_access = role_def.get("label_access")
            if actual_access not in (expected_access, "pending_official"):
                problems.append("{} label_access={!r} 期望 {!r}".format(
                    role, actual_access, expected_access))
            disjoint = role_def.get("must_be_disjoint_from")
            if not isinstance(disjoint, list) or not disjoint:
                problems.append("{} 缺少 must_be_disjoint_from".format(role))
        log.add("protocol.roles.six", "protocol",
                "fail" if (missing_roles or problems) else "pass",
                "协议六个角色定义/fit/label_access/互斥声明",
                {"missing": missing_roles, "problems": problems} if (missing_roles or problems)
                else None)
    else:
        log.add("protocol.roles.six", "protocol", "fail", "协议 roles 缺失或不是对象")
    # role_transitions：结构为 dict（common + 任务级）或 list
    transitions: List[Any] = []
    raw_transitions = protocol.get("role_transitions")
    if isinstance(raw_transitions, dict):
        for key, value in raw_transitions.items():
            if isinstance(value, list):
                transitions.extend(value)
    elif isinstance(raw_transitions, list):
        transitions = raw_transitions
    problems = []
    if not transitions:
        log.add("protocol.transitions", "protocol", "fail", "protocol role_transitions 为空")
    else:
        for index, transition in enumerate(transitions):
            if not isinstance(transition, dict):
                problems.append("第 {} 项不是对象".format(index))
                continue
            frm = str(transition.get("from", "")).lower()
            to = str(transition.get("to", "")).lower()
            if "fit_eligible" in to:
                if "scored" not in frm:
                    problems.append("第 {} 项 fit 来源未包含已评分".format(index))
                if "locked_final" in frm or "old_domain_audit" in frm:
                    problems.append("第 {} 项 locked_final/old_domain_audit 进入 fit".format(index))
                if "candidate_gate" in frm:
                    problems.append("第 {} 项 candidate_gate 作为 fit 来源".format(index))
        log.add("protocol.transitions.rules", "protocol", "fail" if problems else "pass",
                "协议级 role_transitions 规则", {"problems": problems} if problems else
                {"transitions": len(transitions)})
    legal = protocol.get("legal_overlaps")
    if isinstance(legal, list):
        bad = [i for i, item in enumerate(legal) if not isinstance(item, dict)
               or not item.get("overlap") or not item.get("condition")]
        log.add("protocol.legal_overlaps", "protocol",
                "fail" if (bad or not legal) else "pass",
                "legal_overlaps 显式列出允许的运行时重叠",
                {"bad_items": bad} if bad else {"count": len(legal)})
    else:
        log.add("protocol.legal_overlaps", "protocol", "fail", "legal_overlaps 必须是数组")
    branches = protocol.get("initialization_branches")
    if isinstance(branches, dict):
        br = branches.get("branches") if isinstance(branches.get("branches"), dict) else {}
        ids = list(br.keys())
        found = [p for p in ("I01", "I02", "I03")
                 if any(str(i).upper().startswith(p) for i in ids)]
        unresolved = protocol.get("unresolved")
        has_fallback = isinstance(unresolved, list) and len(unresolved) > 0
        problems = []
        if len(found) < 3:
            problems.append("初始化分支缺少 {}".format(
                [p for p in ("I01", "I02", "I03") if p not in found]))
        if "I00" not in " ".join(ids).upper():
            problems.append("缺少 I00 阻塞分支")
        if not has_fallback:
            problems.append("缺少 unresolved 兜底（首批前无合法来源需阻塞）")
        log.add("protocol.init_branches", "protocol", "fail" if problems else "pass",
                "初始化分支 I01/I02/I03 + I00 阻塞 + unresolved 兜底",
                {"problems": problems} if problems else {"branches": ids})
    else:
        log.add("protocol.init_branches", "protocol", "fail",
                "initialization_branches 必须是对象")
    evaluation = protocol.get("evaluation")
    if isinstance(evaluation, dict):
        missing_tasks = [t for t in TASK_NAMES if t not in evaluation]
        log.add("protocol.evaluation.tasks", "protocol", "fail" if missing_tasks else "pass",
                "evaluation 每任务指标与缺类/不可判规则",
                {"missing_tasks": missing_tasks} if missing_tasks else
                {"tasks": [t for t in TASK_NAMES if t in evaluation]})
    else:
        log.add("protocol.evaluation", "protocol", "fail", "evaluation 缺失或不是对象")
    forbidden = protocol.get("forbidden")
    if isinstance(forbidden, list) and forbidden:
        bad = [i for i, item in enumerate(forbidden)
               if not isinstance(item, dict) or not item.get("id") or not item.get("rule")]
        text = " ".join(str(item.get("rule", "")) for item in forbidden
                        if isinstance(item, dict))
        missing_topics = []
        for topic, keywords in (
                ("locked_final 禁止训练", ["locked_final"]),
                ("old_domain 禁止训练", ["old_domain_audit"]),
                ("candidate_gate 禁止 FIT", ["candidate_gate"]),
                ("禁止未来数据拟合", ["未来"]),
                ("缺类不得按 0/1 补齐", ["缺类"]),
                ("禁止 test 截断反推", ["test"]),
        ):
            if not any(k in text for k in keywords):
                missing_topics.append(topic)
        log.add("protocol.forbidden", "protocol",
                "fail" if (bad or missing_topics) else "pass",
                "forbidden 禁止清单（结构+关键主题）",
                {"bad_items": bad, "missing_topics": missing_topics}
                if (bad or missing_topics) else {"count": len(forbidden)})
    else:
        log.add("protocol.forbidden", "protocol", "fail", "forbidden 必须是数组且非空")
    label_release = protocol.get("label_release")
    if isinstance(label_release, dict):
        problems = []
        if not isinstance(label_release.get("default_order"), list) or not label_release.get(
                "default_order"):
            problems.append("default_order 缺失")
        rules = label_release.get("rules")
        if not isinstance(rules, list) or not rules:
            problems.append("rules 缺失")
        else:
            text = " ".join(str(x) for x in rules)
            if "封存" not in text:
                problems.append("rules 未体现预测先封存")
            if "标签" not in text:
                problems.append("rules 未体现标签释放规则")
        log.add("protocol.label_release", "protocol", "fail" if problems else "pass",
                "label_release 时序/规则结构", {"problems": problems} if problems else
                {"order": label_release.get("default_order")})
    else:
        log.add("protocol.label_release", "protocol", "fail", "label_release 缺失或不是对象")
    bindings = protocol.get("task_bindings")
    if isinstance(bindings, dict):
        problems = []
        for task in TASK_NAMES:
            binding = bindings.get(task)
            if not isinstance(binding, dict):
                problems.append("task_bindings.{} 缺失".format(task))
                continue
            expected_path = "configs/data_splits/{}.json".format(task)
            if binding.get("split_config") != expected_path:
                problems.append("{} split_config={!r} 期望 {}".format(
                    task, binding.get("split_config"), expected_path))
            binding_meta = task_metas.get(task) or {}
            if binding.get("unit_kind") and binding_meta.get("unit_kind") and \
                    binding["unit_kind"] != binding_meta["unit_kind"]:
                problems.append("{} unit_kind 与 split 配置不一致".format(task))
            if binding.get("label_status") and binding_meta.get("label_status") and \
                    binding["label_status"] != binding_meta["label_status"]:
                problems.append("{} label_status 与 split 配置不一致".format(task))
        log.add("protocol.task_bindings", "protocol", "fail" if problems else "pass",
                "task_bindings 指向三份 split 配置且 unit_kind/label_status 一致",
                {"problems": problems} if problems else None)
    else:
        log.add("protocol.task_bindings", "protocol", "fail", "task_bindings 缺失或不是对象")
    audit_binding = protocol.get("data_audit_binding")
    if isinstance(audit_binding, dict):
        problems = []
        required_files = audit_binding.get("required_files")
        if not isinstance(required_files, list) or not required_files:
            problems.append("required_files 缺失")
        hash_policy = audit_binding.get("hash_policy")
        if not isinstance(hash_policy, dict):
            problems.append("hash_policy 缺失")
        else:
            for key in ("content_hash", "metadata_fingerprint", "rerun_consistency"):
                if not _expect_string(hash_policy.get(key)):
                    problems.append("hash_policy.{} 缺失".format(key))
            meta_note = str(hash_policy.get("metadata_fingerprint", ""))
            if "metadata_only" not in meta_note:
                problems.append("hash_policy.metadata_fingerprint 未声明 metadata_only")
        log.add("protocol.data_audit_binding", "protocol",
                "fail" if problems else "pass",
                "data_audit_binding 审计产物/哈希策略声明",
                {"problems": problems} if problems else
                {"required_files": required_files})
    else:
        log.add("protocol.data_audit_binding", "protocol", "fail",
                "data_audit_binding 缺失或不是对象")
    return meta


def _cross_task_checks(task_metas: Dict[str, Any], facts: Dict[str, Any],
                       manifest: Dict[str, Any], log: CheckLog) -> None:
    subdirs = {task: (meta or {}).get("data_source_subdir") for task, meta in task_metas.items()}
    log.add("cross.source.unique_subdirs", "cross_task",
            "fail" if len(set(subdirs.values())) != len(subdirs) else "pass",
            "三任务 source_subdir 互不相同", {"subdirs": subdirs})
    missing_tasks = [task for task in TASK_NAMES if task not in task_metas]
    log.add("cross.tasks.present", "cross_task", "fail" if missing_tasks else "pass",
            "gas/bearing/rul 三份配置均已提供并解析",
            {"missing": missing_tasks} if missing_tasks else None)
    prefixes = {"gas": "gas.", "bearing": "bearing.", "rul": "rul."}
    problems: List[str] = []
    counts: Dict[str, int] = {task: 0 for task in TASK_NAMES}
    for unit in manifest.get("units", []):
        task = unit.get("task")
        unit_id = unit.get("unit_id", "")
        if task not in prefixes:
            problems.append("manifest unit task 非法: {!r}".format(task))
            continue
        counts[task] += 1
        if not unit_id.startswith(prefixes[task]):
            problems.append("unit_id={} 与 task={} 命名空间不一致".format(unit_id, task))
    log.add("cross.unit_namespaces", "cross_task", "fail" if problems else "pass",
            "manifest unit 命名空间与 task 一致",
            {"problems": _short_list(problems)} if problems else counts)
    rows_problems: List[Dict[str, Any]] = []
    for unit in manifest.get("units", []):
        task = unit.get("task")
        unit_id = unit.get("unit_id")
        rows = unit.get("rows")
        if task == "gas":
            expected = facts["gas"]["static_facts_for_validate"]["units"].get(unit_id, {}).get("rows")
        elif task == "bearing":
            expected = facts["bearing"]["static_facts_for_validate"]["units"].get(
                unit_id, {}).get("rows_total")
        else:
            expected = facts["cmapss"]["static_facts_for_validate"]["units"].get(
                unit_id, {}).get("rows")
        if expected is not None and rows != expected:
            rows_problems.append({"unit": unit_id, "manifest": rows, "audit": expected})
    log.add("cross.manifest.rows_consistency", "cross_task",
            "fail" if rows_problems else "pass",
            "manifest unit 聚合行数与 dataset_audit 一致",
            {"problems": _short_list(rows_problems, 10)} if rows_problems else
            {"unit_count": len(manifest.get("units", []))})


# ---------------------------------------------------------------------------
# r2 复核意见修订项校验
#   覆盖：版本/revision、轮次语义 >=、arrival_sequence、门控块到达时序与可用性、
#   门控提前访问负向自检、gas 固定六类指标政策、RUL overestimate 口径与 707 终测单位、
#   永久静态留出 vs 系统在线终测、DEV_LOCAL_PUBLIC/OFFICIAL_EVAL 运行模式。
#   注意：门控负向自检使用“参考到达时序检查器”，只依据配置声明；
#   它验证声明规则自洽，不能替代真实 Harness 运行时证据。
# ---------------------------------------------------------------------------

R2_PROTOCOL_VERSION = "zxe-data-protocol/2026-11-11-r2"
R2_SPLIT_VERSION = "zxe-data-split/2026-11-11-r2"
R2_ROUND_RULE = "round >= fit_eligible_from_round"
R2_ARRIVAL_ROLES = ("dev_stream", "candidate_gate", "locked_final")
R2_ROLE_STREAM = {"dev_stream": "dev", "candidate_gate": "gate", "locked_final": "final"}


def _r2_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _r2_stream_events(validator: "TaskValidator", stream_name: str) -> List[Dict[str, Any]]:
    streams = validator.cfg.get("streams")
    if not isinstance(streams, dict):
        return []
    stream = streams.get(stream_name)
    if not isinstance(stream, dict):
        return []
    events = stream.get("events")
    if not isinstance(events, list):
        return []
    return [e for e in events if isinstance(e, dict)]


def _r2_expand_unit_refs(validator: "TaskValidator",
                         spec: Any) -> Tuple[List[str], List[str]]:
    """展开 {unit_id | unit_ids | unit_range(s)} 为规范 unit 列表。"""
    units: List[str] = []
    problems: List[str] = []
    if not isinstance(spec, dict):
        return [], ["引用不是对象"]
    if "unit_id" in spec:
        uid = validator.resolver.resolve(spec.get("unit_id"))
        if uid is None:
            problems.append("unit_id={!r} 无法解析".format(spec.get("unit_id")))
        else:
            units.append(uid)
    if "unit_ids" in spec:
        raw_ids = spec.get("unit_ids")
        if not isinstance(raw_ids, list):
            problems.append("unit_ids 不是数组")
        else:
            for raw in raw_ids:
                uid = validator.resolver.resolve(raw)
                if uid is None:
                    problems.append("unit_ids 中 {!r} 无法解析".format(raw))
                else:
                    units.append(uid)
    for key in ("unit_range", "unit_ranges"):
        if key not in spec:
            continue
        value = spec.get(key)
        specs = value if key == "unit_ranges" else [value]
        if not isinstance(specs, list):
            problems.append("{} 不是对象/数组".format(key))
            continue
        for index, one in enumerate(specs):
            expanded, issues = validator._expand_rul_range(
                one, "{}[{}]".format(key, index))
            problems.extend(issues)
            if expanded:
                units.extend(expanded)
    return units, problems


def _r2_check_version(protocol: Any, task_cfgs: Dict[str, Any], log: CheckLog) -> None:
    if not isinstance(protocol, dict):
        log.add("r2.version.protocol", "protocol", "fail", "data_protocol.json 不可用，无法校验版本")
        return
    proto_version = _r2_text(protocol.get("protocol_version"))
    revision = protocol.get("revision")
    problems: List[str] = []
    supported_versions = {
        R2_PROTOCOL_VERSION: R2_SPLIT_VERSION,
        "zxe-data-protocol/2026-11-11-r3": "zxe-data-split/2026-11-11-r3",
    }
    expected_split_version = supported_versions.get(proto_version)
    if expected_split_version is None:
        problems.append("不支持的protocol_version={!r}；支持版本为 {!r}".format(
            proto_version, list(supported_versions)))
    if not isinstance(revision, dict):
        problems.append("缺少 revision 对象")
    else:
        for key in ("version", "supersedes", "trigger", "summary"):
            if not _r2_text(revision.get(key)):
                problems.append("revision.{} 缺失或为空".format(key))
        if _r2_text(revision.get("version")) != proto_version:
            problems.append("revision.version={!r} 与 protocol_version 不一致".format(
                revision.get("version")))
    log.add("r2.version.protocol", "protocol", "fail" if problems else "pass",
            "协议版本受支持且与revision一致", {"problems": problems} if problems else
            {"protocol_version": proto_version,
             "supersedes": (revision or {}).get("supersedes"),
             "trigger": (revision or {}).get("trigger")})
    split_problems: List[Dict[str, Any]] = []
    revision_problems: List[Dict[str, Any]] = []
    for task in TASK_NAMES:
        cfg = task_cfgs.get(task)
        if not isinstance(cfg, dict):
            continue
        version = _r2_text(cfg.get("protocol_version"))
        if expected_split_version is None or version != expected_split_version:
            split_problems.append({"task": task, "protocol_version": version,
                                   "expected": expected_split_version})
        split_revision = cfg.get("revision")
        if not isinstance(split_revision, dict):
            revision_problems.append({"task": task, "problem": "缺少 revision 对象"})
        else:
            if _r2_text(split_revision.get("version")) != version:
                revision_problems.append({"task": task,
                                          "problem": "revision.version 与 protocol_version 不一致",
                                          "revision_version": split_revision.get("version"),
                                          "protocol_version": version})
            for key in ("supersedes", "summary"):
                if not _r2_text(split_revision.get(key)):
                    revision_problems.append({"task": task, "problem": "revision.{} 缺失".format(key)})
    log.add("r2.version.split_configs", "cross_task",
            "fail" if split_problems else "pass",
            "三份split配置与当前协议版本配对一致",
            {"problems": split_problems} if split_problems else
            {"protocol_version": expected_split_version, "tasks": list(TASK_NAMES)})
    log.add("r2.version.split_revision", "cross_task",
            "fail" if revision_problems else "pass",
            "三份 split 配置 revision 存在且 version 自洽",
            {"problems": revision_problems} if revision_problems else None)
    history_ok = False
    version_history = None
    change_control = protocol.get("change_control")
    if isinstance(change_control, dict):
        version_history = change_control.get("version_history")
        if isinstance(version_history, list):
            history_ok = any(isinstance(item, dict)
                             and _r2_text(item.get("version")) == proto_version
                             for item in version_history)
    log.add("r2.version.history", "protocol", "pass" if history_ok else "fail",
            "change_control.version_history含当前协议条目",
            {"versions": [item.get("version") for item in version_history
                          if isinstance(item, dict)] if isinstance(version_history, list)
             else version_history})


def _r2_check_round_semantics(protocol: Any, task_cfgs: Dict[str, Any], log: CheckLog) -> None:
    if not isinstance(protocol, dict):
        log.add("r2.round.protocol", "protocol", "fail", "data_protocol.json 不可用，无法校验轮次语义")
        return
    round_semantics = protocol.get("round_semantics")
    rule = None
    problems: List[str] = []
    if not isinstance(round_semantics, dict):
        problems.append("round_semantics 缺失")
    else:
        rule = _r2_text(round_semantics.get("fit_eligible_rule"))
        if rule != R2_ROUND_RULE:
            problems.append("fit_eligible_rule={!r} 期望 {!r}".format(rule, R2_ROUND_RULE))
    log.add("r2.round.protocol", "protocol", "fail" if problems else "pass",
            "协议 round_semantics.fit_eligible_rule = >= 语义",
            {"problems": problems} if problems else {"fit_eligible_rule": rule})
    split_problems: List[Dict[str, Any]] = []
    for task in TASK_NAMES:
        cfg = task_cfgs.get(task)
        if not isinstance(cfg, dict):
            continue
        split_round = cfg.get("round_semantics")
        split_rule = _r2_text(split_round.get("fit_eligible_rule")) \
            if isinstance(split_round, dict) else None
        if split_rule != R2_ROUND_RULE:
            split_problems.append({"task": task, "fit_eligible_rule": split_rule,
                                   "expected": R2_ROUND_RULE})
    log.add("r2.round.split_configs", "cross_task",
            "fail" if split_problems else "pass",
            "三份 split 配置 round_semantics.fit_eligible_rule 一致为 >= 语义",
            {"problems": split_problems} if split_problems else
            {"fit_eligible_rule": R2_ROUND_RULE})
    # label_release.round_rule 与 role_transitions 的 scored->fit_eligible 条件
    round_rule = ""
    label_release = protocol.get("label_release")
    if isinstance(label_release, dict):
        round_rule = _r2_text(label_release.get("round_rule"))
    lr_problems: List[str] = []
    if not round_rule:
        lr_problems.append("label_release.round_rule 缺失")
    has_ge = ">=" in round_rule
    has_equivalent_le = bool(re.search(r"fit_eligible_from_round\s*<=\s*k", round_rule))
    if not (has_ge or has_equivalent_le):
        lr_problems.append(
            "label_release.round_rule 未使用 >= 语义（也未使用等价写法 "
            "fit_eligible_from_round <= k）")
    if "round > fit_eligible_from_round" in round_rule:
        lr_problems.append("label_release.round_rule 仍出现旧的 'round > fit_eligible_from_round'")
    log.add("r2.round.label_release", "protocol", "fail" if lr_problems else "pass",
            "protocol.label_release.round_rule 使用 round >= 语义（或等价写法 "
            "fit_eligible_from_round <= k）",
            {"problems": lr_problems} if lr_problems else
            {"round_rule": round_rule[:300],
             "semantic_form": "'>=' 字面" if has_ge else "等价写法 fit_eligible_from_round <= k"})
    transition_problems: List[Dict[str, Any]] = []

    def _check_transitions(source: Dict[str, Any], label: str) -> None:
        transitions = source.get("role_transitions")
        items: List[Any] = []
        if isinstance(transitions, dict):
            for value in transitions.values():
                if isinstance(value, list):
                    items.extend(value)
        elif isinstance(transitions, list):
            items = transitions
        found = False
        for item in items:
            if not isinstance(item, dict):
                continue
            to = _r2_text(item.get("to")).lower()
            frm = _r2_text(item.get("from")).lower()
            if "fit_eligible" not in to or "scored" not in frm:
                continue
            found = True
            condition = _r2_text(item.get("condition"))
            if ">=" not in condition:
                transition_problems.append({"source": label, "id": item.get("id"),
                                            "problem": "条件未使用 >= 语义",
                                            "condition": condition})
            if "round > fit_eligible_from_round" in condition:
                transition_problems.append({"source": label, "id": item.get("id"),
                                            "problem": "仍出现旧的 round > fit_eligible_from_round",
                                            "condition": condition})
        if not found:
            transition_problems.append({"source": label, "problem": "缺少 scored->fit_eligible 转换"})

    _check_transitions(protocol, "protocol")
    for task in TASK_NAMES:
        cfg = task_cfgs.get(task)
        if isinstance(cfg, dict):
            _check_transitions(cfg, "data_splits/{}.json".format(task))
    log.add("r2.round.transitions", "protocol",
            "fail" if transition_problems else "pass",
            "protocol 与三份配置的 scored->fit_eligible 条件均为 round >= 语义",
            {"problems": transition_problems} if transition_problems else None)


def _r2_check_role_conditions(protocol: Any, task_cfgs: Dict[str, Any], log: CheckLog) -> None:
    """r3：显式检查 dev_stream.fit_eligible_condition，并全局扫描旧写法。"""
    problems: List[Dict[str, Any]] = []

    def _check_role(source: Any, label: str) -> None:
        roles = source.get("roles") if isinstance(source, dict) else None
        role = roles.get("dev_stream") if isinstance(roles, dict) else None
        condition = _r2_text(role.get("fit_eligible_condition")) if isinstance(role, dict) else ""
        if not condition:
            problems.append({"source": label,
                             "problem": "roles.dev_stream.fit_eligible_condition 缺失"})
            return
        if ">=" not in condition:
            problems.append({"source": label, "problem": "条件未使用 >= 语义",
                             "condition": condition})
        if "round > fit_eligible_from_round" in condition:
            problems.append({"source": label,
                             "problem": "仍出现旧的 round > fit_eligible_from_round",
                             "condition": condition})

    _check_role(protocol, "data_protocol.json")
    for task in TASK_NAMES:
        cfg = task_cfgs.get(task)
        if isinstance(cfg, dict):
            _check_role(cfg, "data_splits/{}.json".format(task))
    stale: List[Dict[str, Any]] = []

    def _walk(node: Any, path: str, label: str) -> None:
        if isinstance(node, str):
            if "round > fit_eligible_from_round" in node:
                stale.append({"source": label, "path": path, "text": node[:200]})
        elif isinstance(node, dict):
            for key, value in node.items():
                _walk(value, "{}.{}".format(path, key), label)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                _walk(value, "{}[{}]".format(path, index), label)

    if isinstance(protocol, dict):
        _walk(protocol, "$", "data_protocol.json")
    for task in TASK_NAMES:
        cfg = task_cfgs.get(task)
        if isinstance(cfg, dict):
            _walk(cfg, "$", "data_splits/{}.json".format(task))
    dev_condition = ""
    try:
        dev_condition = _r2_text(protocol.get("roles", {}).get("dev_stream", {})
                                 .get("fit_eligible_condition"))
    except AttributeError:
        dev_condition = ""
    log.add("r2.role.dev_stream_condition", "protocol", "fail" if problems else "pass",
            "dev_stream.fit_eligible_condition 使用 round >= 语义（协议与三配置）",
            {"problems": problems} if problems else {"condition": dev_condition})
    log.add("r2.role.stale_gt_scan", "cross_task", "fail" if stale else "pass",
            "协议与三配置不存在旧的 'round > fit_eligible_from_round' 写法",
            {"stale": stale[:10]} if stale else None)


def _r2_check_source_registration(protocol: Any, task_cfgs: Dict[str, Any], log: CheckLog) -> None:
    """r3：登记A包来源（本地实验 A_SIMULATED），不再笼统列身份待确认。"""
    problems: List[Dict[str, Any]] = []
    registration = protocol.get("source_registration") if isinstance(protocol, dict) else None
    if not isinstance(registration, dict):
        problems.append({"source": "data_protocol.json", "problem": "缺少 source_registration 对象"})
    else:
        if _r2_text(registration.get("registration_version")) != "r3":
            problems.append({"source": "data_protocol.json",
                             "problem": "registration_version 应为 r3",
                             "value": registration.get("registration_version")})
        if _r2_text(registration.get("official_package_identity")) != "confirmed_official_A_package":
            problems.append({"source": "data_protocol.json",
                             "problem": "official_package_identity 应为 confirmed_official_A_package",
                             "value": registration.get("official_package_identity")})
        if _r2_text(registration.get("local_experiment_label")) != "A_SIMULATED":
            problems.append({"source": "data_protocol.json",
                             "problem": "local_experiment_label 应为 A_SIMULATED",
                             "value": registration.get("local_experiment_label")})
    for task in TASK_NAMES:
        cfg = task_cfgs.get(task)
        if not isinstance(cfg, dict):
            continue
        data_source = cfg.get("data_source")
        if not isinstance(data_source, dict):
            problems.append({"source": task, "problem": "缺少 data_source 对象"})
            continue
        if _r2_text(data_source.get("source_registration")) != "r3":
            problems.append({"source": task, "problem": "data_source.source_registration 应为 r3",
                             "value": data_source.get("source_registration")})
        if _r2_text(data_source.get("official_package_identity")) != "confirmed_official_A_package":
            problems.append({"source": task,
                             "problem": "data_source.official_package_identity 应为 confirmed_official_A_package",
                             "value": data_source.get("official_package_identity")})
        if _r2_text(data_source.get("local_experiment_label")) != "A_SIMULATED":
            problems.append({"source": task,
                             "problem": "data_source.local_experiment_label 应为 A_SIMULATED",
                             "value": data_source.get("local_experiment_label")})
    log.add("r3.source.registration", "protocol", "fail" if problems else "pass",
            "来源登记r3：A包身份已确认、本地实验标A_SIMULATED（协议与三配置一致）",
            {"problems": problems} if problems else {"registration_version": "r3",
                                                     "official_package_identity": "confirmed_official_A_package",
                                                     "local_experiment_label": "A_SIMULATED"})


def _r2_check_arrival_sequence(validator: "TaskValidator", log: CheckLog) -> None:
    task = validator.task
    seq = validator.cfg.get("arrival_sequence")
    if not isinstance(seq, list) or not seq:
        log.add("task.{}.r2.arrival.sequence".format(task), task, "fail",
                "arrival_sequence 缺失或为空（r2 要求覆盖 dev_stream+candidate_gate+locked_final）")
        return
    expected_units: List[str] = []
    for role in R2_ARRIVAL_ROLES:
        expected_units.extend(validator.role_units.get(role, []))
    expected_set = set(expected_units)
    entries: List[Dict[str, Any]] = []
    parse_problems: List[Dict[str, Any]] = []
    seen_units: Dict[str, int] = {}
    duplicate_units: List[str] = []
    for index, item in enumerate(seq):
        if not isinstance(item, dict):
            parse_problems.append({"index": index, "problem": "条目不是对象"})
            continue
        units, issues = _r2_expand_unit_refs(validator, item)
        parse_problems.extend({"index": index, "problem": p} for p in issues)
        order = item.get("order")
        role = item.get("role")
        event_id = item.get("event_id")
        if not _is_int(order):
            parse_problems.append({"index": index, "problem": "order 非整数"})
        if role not in R2_ARRIVAL_ROLES:
            parse_problems.append({"index": index, "problem": "role={!r} 非法".format(role)})
        if not _expect_string(event_id):
            parse_problems.append({"index": index, "problem": "event_id 缺失"})
        for uid in units:
            if uid in seen_units:
                duplicate_units.append(uid)
            seen_units[uid] = index
        entries.append({"index": index, "order": order, "role": role,
                        "event_id": event_id, "units": units})
    collected = set(seen_units)
    missing = sorted(expected_set - collected)
    extra = sorted(collected - expected_set)
    coverage_problems = list(parse_problems)
    if missing:
        coverage_problems.append({"problem": "未覆盖角色 unit", "units": _short_list(missing)})
    if extra:
        coverage_problems.append({"problem": "出现非 dev/gate/final 角色 unit",
                                  "units": _short_list(extra)})
    if duplicate_units:
        coverage_problems.append({"problem": "unit 在 arrival_sequence 重复",
                                  "units": _short_list(duplicate_units)})
    log.add("task.{}.r2.arrival.coverage".format(task), task,
            "fail" if coverage_problems else "pass",
            "arrival_sequence 恰好覆盖全部非 init 角色 unit 且无重复",
            {"problems": coverage_problems} if coverage_problems else
            {"unit_count": len(collected), "roles": list(R2_ARRIVAL_ROLES)})
    orders = [e["order"] for e in entries if _is_int(e["order"])]
    order_ok = orders == list(range(1, len(entries) + 1)) and len(orders) == len(entries)
    log.add("task.{}.r2.arrival.order".format(task), task, "pass" if order_ok else "fail",
            "arrival_sequence.order 严格递增且连续（1..N）",
            {"order_count": len(orders), "entries": len(entries),
             "orders": orders if not order_ok else "1..{}".format(len(orders))})
    role_problems: List[Dict[str, Any]] = []
    for entry in entries:
        role = entry["role"]
        if role not in R2_ARRIVAL_ROLES:
            continue
        role_units = set(validator.role_units.get(role, []))
        for uid in entry["units"]:
            if uid not in role_units:
                role_problems.append({"index": entry["index"], "event_id": entry["event_id"],
                                      "unit": uid, "role": role})
    log.add("task.{}.r2.arrival.role_match".format(task), task,
            "fail" if role_problems else "pass",
            "arrival_sequence 每条 role 与 roles 角色分配一致",
            {"problems": _short_list(role_problems)} if role_problems else None)
    # event_id 与 streams.dev/final/gate 的一致性
    events_by_id: Dict[str, Dict[str, Any]] = {}
    event_problems: List[Dict[str, Any]] = []
    for role, stream_name in R2_ROLE_STREAM.items():
        for event in _r2_stream_events(validator, stream_name):
            event_id = event.get("event_id")
            units, issues = _r2_expand_unit_refs(validator, event)
            if not _expect_string(event_id):
                event_problems.append({"stream": stream_name, "problem": "事件缺少 event_id"})
                continue
            if event_id in events_by_id:
                event_problems.append({"problem": "event_id 重复", "event_id": event_id})
            events_by_id[event_id] = {"stream": stream_name, "role": role,
                                      "order": event.get("order"), "units": units,
                                      "issues": issues}
    arrival_ids = {e["event_id"] for e in entries if _expect_string(e["event_id"])}
    missing_ids = sorted(set(events_by_id) - arrival_ids)
    extra_ids = sorted(arrival_ids - set(events_by_id))
    if missing_ids:
        event_problems.append({"problem": "streams 事件未出现在 arrival_sequence",
                               "event_ids": _short_list(missing_ids)})
    if extra_ids:
        event_problems.append({"problem": "arrival_sequence 引用了不存在的 stream 事件",
                               "event_ids": _short_list(extra_ids)})
    for entry in entries:
        info = events_by_id.get(entry["event_id"])
        if info is None:
            continue
        if info["order"] != entry["order"]:
            event_problems.append({"problem": "order 不一致", "event_id": entry["event_id"],
                                   "arrival_order": entry["order"],
                                   "stream_order": info["order"]})
        if set(info["units"]) != set(entry["units"]):
            event_problems.append({"problem": "unit 集合不一致", "event_id": entry["event_id"],
                                   "arrival_units": _short_list(sorted(entry["units"]), 5),
                                   "stream_units": _short_list(sorted(info["units"]), 5)})
        expected_role = entry["role"]
        if info["role"] != expected_role or info["stream"] != R2_ROLE_STREAM.get(expected_role):
            event_problems.append({"problem": "角色/流不一致", "event_id": entry["event_id"],
                                   "arrival_role": expected_role,
                                   "stream": info["stream"], "stream_role": info["role"]})
    log.add("task.{}.r2.arrival.event_binding".format(task), task,
            "fail" if event_problems else "pass",
            "arrival_sequence 的 event_id/order/unit 与 streams.dev/final/gate 事件一致（数量/顺序）",
            {"problems": _short_list(event_problems, 15)} if event_problems else
            {"arrival_events": len(entries), "stream_events": len(events_by_id)})


def _r2_gate_blocks(validator: "TaskValidator",
                    log: CheckLog) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """解析 candidate_gate.gate_availability，返回 (blocks, problems)。"""
    task = validator.task
    rc = validator.role_cfgs.get("candidate_gate")
    ga = rc.get("gate_availability") if isinstance(rc, dict) else None
    problems: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []
    if not isinstance(ga, dict):
        problems.append({"problem": "candidate_gate.gate_availability 缺失或不是对象"})
        return blocks, problems
    for key in ("rule", "pending_policy"):
        if not _r2_text(ga.get(key)):
            problems.append({"problem": "gate_availability.{} 缺失或为空".format(key)})
    raw_blocks = ga.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        problems.append({"problem": "gate_availability.blocks 缺失或为空"})
        return blocks, problems
    role_units = set(validator.role_units.get("candidate_gate", []))
    seen: set = set()
    for index, block in enumerate(raw_blocks):
        if not isinstance(block, dict):
            problems.append({"index": index, "problem": "block 不是对象"})
            continue
        block_id = block.get("block_id")
        arrival_order = block.get("arrival_order")
        units, issues = _r2_expand_unit_refs(validator, block)
        problems.extend({"index": index, "problem": issue} for issue in issues)
        if not _expect_string(block_id):
            problems.append({"index": index, "problem": "block_id 缺失"})
        if not _is_int(arrival_order):
            problems.append({"index": index, "problem": "arrival_order 非整数"})
        if not units:
            problems.append({"index": index, "problem": "block 未声明 unit"})
        for uid in units:
            if uid not in role_units:
                problems.append({"index": index, "problem": "block unit 不属于 candidate_gate",
                                 "unit": uid})
            if uid in seen:
                problems.append({"index": index, "problem": "block unit 与其他 block 重复",
                                 "unit": uid})
            seen.add(uid)
        blocks.append({"index": index, "block_id": block_id, "arrival_order": arrival_order,
                       "units": units, "raw": block})
    if blocks:
        if seen != role_units:
            missing = sorted(role_units - seen)
            extra_units = sorted(seen - role_units)
            if missing:
                problems.append({"problem": "blocks 并集未覆盖 candidate_gate 全部单位",
                                 "missing": _short_list(missing)})
            if extra_units:
                problems.append({"problem": "blocks 含 candidate_gate 之外的 unit",
                                 "extra": _short_list(extra_units)})
    return blocks, problems


def _r2_check_gate_availability(validator: "TaskValidator", log: CheckLog) -> None:
    task = validator.task
    blocks, problems = _r2_gate_blocks(validator, log)
    log.add("task.{}.r2.gate.availability".format(task), task,
            "fail" if problems else "pass",
            "candidate_gate.gate_availability 含 rule/blocks/pending_policy，块单位合法且并集=门控角色单位",
            {"problems": _short_list(problems, 15)} if problems else
            {"block_count": len(blocks),
             "blocks": [{"block_id": b["block_id"], "arrival_order": b["arrival_order"],
                         "unit_count": len(b["units"])} for b in blocks]})
    # arrival_order 必须等于其单位在 arrival_sequence 的 order
    seq = validator.cfg.get("arrival_sequence")
    arrivals: List[Dict[str, Any]] = []
    if isinstance(seq, list):
        for item in seq:
            if not isinstance(item, dict):
                continue
            units, _issues = _r2_expand_unit_refs(validator, item)
            arrivals.append({"order": item.get("order"), "event_id": item.get("event_id"),
                             "units": units})
    binding_problems: List[Dict[str, Any]] = []
    for block in blocks:
        matched = [a for a in arrivals if set(a["units"]) == set(block["units"])]
        if not matched:
            binding_problems.append({"block_id": block["block_id"],
                                     "problem": "arrival_sequence 中找不到 unit 集合相同的到达条目"})
            continue
        orders = sorted({a["order"] for a in matched})
        if orders != [block["arrival_order"]]:
            binding_problems.append({"block_id": block["block_id"],
                                     "problem": "block.arrival_order 与到达条目 order 不一致",
                                     "block_arrival_order": block["arrival_order"],
                                     "arrival_orders": orders,
                                     "event_ids": [a["event_id"] for a in matched]})
    log.add("task.{}.r2.gate.arrival_binding".format(task), task,
            "fail" if binding_problems else "pass",
            "每个 gate block 的 arrival_order 等于其单位在 arrival_sequence 的 order",
            {"problems": _short_list(binding_problems, 10)} if binding_problems else
            {"blocks": [{"block_id": b["block_id"], "arrival_order": b["arrival_order"]}
                        for b in blocks]})
    # 门控块不得早于任何 dev 事件到达
    dev_orders = [event.get("order") for event in _r2_stream_events(validator, "dev")
                  if _is_int(event.get("order"))]
    max_dev = max(dev_orders) if dev_orders else None
    after_problems: List[Dict[str, Any]] = []
    if max_dev is None:
        after_problems.append({"problem": "dev 流没有可用的 order，无法校验门控到达晚于开发事件"})
    else:
        for block in blocks:
            if not _is_int(block["arrival_order"]):
                continue
            if block["arrival_order"] <= max_dev:
                after_problems.append({"block_id": block["block_id"],
                                       "block_arrival_order": block["arrival_order"],
                                       "max_dev_order": max_dev,
                                       "problem": "门控块到达不晚于某个 dev 事件"})
    log.add("task.{}.r2.gate.arrival_after_dev".format(task), task,
            "fail" if after_problems else "pass",
            "所有 gate block 的到达 order 大于全部 dev 事件 order",
            {"problems": after_problems} if after_problems else
            {"max_dev_order": max_dev,
             "block_arrival_orders": [b["arrival_order"] for b in blocks]})


def _r2_check_gate_negative_selfcheck(validator: "TaskValidator", log: CheckLog) -> None:
    """参考到达时序检查器：只用 arrival_sequence + gate_availability 的声明规则。

    规则：门控块只能在其 arrival_order 对应事件完成之后使用（request_order >= arrival_order），
    到达前请求门控评估/晋升必须被拒绝。
    """
    task = validator.task
    blocks, block_problems = _r2_gate_blocks(validator, log)
    dev_orders = sorted(event.get("order") for event in _r2_stream_events(validator, "dev")
                        if _is_int(event.get("order")))
    rc = validator.role_cfgs.get("candidate_gate")
    ga = rc.get("gate_availability") if isinstance(rc, dict) else None
    rule_text = _r2_text((ga or {}).get("rule")) if isinstance(ga, dict) else ""
    pending_policy = _r2_text((ga or {}).get("pending_policy")) if isinstance(ga, dict) else ""

    def reference_gate_decision(request_order: int, block: Dict[str, Any]) -> str:
        """参考检查器：request_order 为“当前已完成事件 order”。"""
        arrival = block.get("arrival_order")
        if not _is_int(arrival):
            return "REJECT"
        return "ACCEPT" if request_order >= arrival else "REJECT"

    if not blocks or not dev_orders:
        log.add("task.{}.r2.gate.negative_selfcheck".format(task), task, "warn",
                "无法构造门控提前访问用例（blocks={} dev_events={}）；请检查配置".format(
                    len(blocks), len(dev_orders)),
                {"block_problems": _short_list(block_problems, 5)})
        return
    illegal_cases: List[Dict[str, Any]] = []
    legal_cases: List[Dict[str, Any]] = []
    for block in blocks:
        arrival = block.get("arrival_order")
        if not _is_int(arrival):
            continue
        for dev_order in dev_orders:
            if dev_order >= arrival:
                continue
            decision = reference_gate_decision(dev_order, block)
            illegal_cases.append({
                "block_id": block["block_id"],
                "block_arrival_order": arrival,
                "request_at_dev_event_order": dev_order,
                "request_context": "dev 事件（order={}）时刻请求使用该门控块".format(dev_order),
                "reference_decision": decision,
                "expected_decision": "REJECT",
                "reason": "门控块 arrival_order={} 晚于请求时刻 order={}，到达前不得用于门控评估/晋升".format(
                    arrival, dev_order),
            })
        decision = reference_gate_decision(arrival, block)
        legal_cases.append({
            "block_id": block["block_id"],
            "block_arrival_order": arrival,
            "request_at_order": arrival,
            "request_context": "门控块自身到达时刻（order={}）请求使用".format(arrival),
            "reference_decision": decision,
            "expected_decision": "ACCEPT",
        })
    rejected = [c for c in illegal_cases if c["reference_decision"] == "REJECT"]
    accepted = [c for c in legal_cases if c["reference_decision"] == "ACCEPT"]
    problems: List[Dict[str, Any]] = []
    if not illegal_cases:
        problems.append({"problem": "该任务无法构造“门控块到达前请求”的非法用例"})
    elif len(rejected) != len(illegal_cases):
        problems.append({"problem": "参考检查器错误放行了提前访问用例",
                         "accepted_illegal": [c for c in illegal_cases
                                              if c["reference_decision"] != "REJECT"][:5]})
    if len(accepted) != len(legal_cases):
        problems.append({"problem": "参考检查器错误拒绝了到达后的合法用例",
                         "rejected_legal": [c for c in legal_cases
                                            if c["reference_decision"] != "ACCEPT"][:5]})
    status = "warn" if (not illegal_cases) else ("fail" if problems else "pass")
    log.add("task.{}.r2.gate.negative_selfcheck".format(task), task, status,
            "门控到达时序负向自检（参考检查器）：提前请求必须 REJECT、到达时刻请求必须 ACCEPT；"
            "验证的是声明规则与参考检查器，不能替代真实 Harness 运行时证据",
            {"problems": problems} if problems else {
                "illegal_cases_checked": len(illegal_cases),
                "illegal_all_rejected": len(rejected) == len(illegal_cases),
                "illegal_examples": illegal_cases[:3],
                "legal_cases_checked": len(legal_cases),
                "legal_all_accepted": len(accepted) == len(legal_cases),
                "legal_examples": legal_cases[:3],
                "rule": rule_text[:300],
                "pending_policy": pending_policy[:200],
                "source": "arrival_sequence + gate_availability 声明（静态）",
            })


def _r2_check_gas_metrics(validator: "TaskValidator", protocol: Any, log: CheckLog) -> None:
    task = "gas"
    label_model = validator.cfg.get("label_model") if isinstance(
        validator.cfg.get("label_model"), dict) else {}
    mp = label_model.get("metric_policy")
    audit_classes = validator.facts_task["classes"]["values"]
    problems: List[Dict[str, Any]] = []
    if not isinstance(mp, dict):
        problems.append({"problem": "gas.label_model.metric_policy 缺失或不是对象"})
        primary = auxiliary = None
    else:
        labels = mp.get("labels")
        if not isinstance(labels, list) or len(labels) != 6:
            problems.append({"problem": "labels 长度!=6", "labels": labels})
        elif sorted(str(x) for x in labels) != sorted(str(x) for x in audit_classes):
            problems.append({"problem": "labels 与审计类别集合不一致",
                             "labels": labels, "audit_classes": audit_classes})
        if mp.get("average") != "macro":
            problems.append({"problem": "average!=macro", "average": mp.get("average")})
        if mp.get("zero_division") != 0:
            problems.append({"problem": "zero_division!=0", "zero_division": mp.get("zero_division")})
        primary = mp.get("primary_key") or mp.get("primary_metric")
        auxiliary = mp.get("auxiliary_key") or mp.get("auxiliary_metric")
        if not _expect_string(primary) or not _expect_string(auxiliary):
            problems.append({"problem": "primary/auxiliary 指标键缺失",
                             "primary": primary, "auxiliary": auxiliary})
        else:
            if primary == auxiliary:
                problems.append({"problem": "primary 与 auxiliary 使用了同一个键",
                                 "key": primary})
            if "present_class" in primary.lower():
                problems.append({"problem": "主指标键含 present_classes（混用分母）",
                                 "primary": primary})
            if "present_class" not in auxiliary.lower():
                problems.append({"problem": "辅助指标键未体现 present_classes 口径",
                                 "auxiliary": auxiliary})
        if not _r2_text(mp.get("missing_class_rule")):
            problems.append({"problem": "missing_class_rule 缺失"})
    log.add("task.gas.r2.metrics.class_policy", task, "fail" if problems else "pass",
            "gas 主指标固定六类 labels=1..6 / macro / zero_division=0，"
            "主/辅指标键不同且缺类规则存在",
            {"problems": problems} if problems else
            {"primary": primary, "auxiliary": auxiliary,
             "labels": mp.get("labels") if isinstance(mp, dict) else None,
             "zero_division": mp.get("zero_division") if isinstance(mp, dict) else None})
    # 与 protocol.evaluation.gas.metric_policy 一致性
    consistency_problems: List[Dict[str, Any]] = []
    evaluation = protocol.get("evaluation") if isinstance(protocol, dict) else None
    gas_eval = evaluation.get("gas") if isinstance(evaluation, dict) else None
    proto_mp = gas_eval.get("metric_policy") if isinstance(gas_eval, dict) else None
    if not isinstance(proto_mp, dict):
        consistency_problems.append({"problem": "protocol.evaluation.gas.metric_policy 缺失"})
    else:
        if isinstance(mp, dict):
            if sorted(str(x) for x in mp.get("labels") or []) != sorted(
                    str(x) for x in proto_mp.get("labels") or []):
                consistency_problems.append({"problem": "labels 与协议不一致",
                                             "config": mp.get("labels"),
                                             "protocol": proto_mp.get("labels")})
            if mp.get("zero_division") != proto_mp.get("zero_division"):
                consistency_problems.append({"problem": "zero_division 与协议不一致",
                                             "config": mp.get("zero_division"),
                                             "protocol": proto_mp.get("zero_division")})
        proto_primary = _r2_text(gas_eval.get("primary_metric"))
        proto_aux = _r2_text(proto_mp.get("auxiliary_metric"))
        if "present_class" in proto_primary.lower():
            consistency_problems.append({"problem": "协议主指标键含 present_classes",
                                         "primary_metric": proto_primary})
        if proto_primary and proto_aux and proto_primary == proto_aux:
            consistency_problems.append({"problem": "协议主/辅指标键相同"})
        if not _r2_text(proto_mp.get("missing_class_rule")):
            consistency_problems.append({"problem": "协议 missing_class_rule 缺失"})
    log.add("task.gas.r2.metrics.protocol_consistency", task,
            "fail" if consistency_problems else "pass",
            "gas 配置 metric_policy 与 protocol.evaluation.gas.metric_policy 的 "
            "labels/zero_division/主辅键一致",
            {"problems": consistency_problems} if consistency_problems else
            {"protocol_primary_metric": (gas_eval or {}).get("primary_metric"),
             "protocol_auxiliary": (proto_mp or {}).get("auxiliary_metric")})
    # 兼容性检查：class_set_policy 旧字段是否仍写 present-classes
    class_set_policy = _r2_text(label_model.get("class_set_policy")).lower()
    if "present" in class_set_policy:
        log.add("task.gas.r2.metrics.class_set_policy_consistency", task, "warn",
                "gas.label_model.class_set_policy 仍写 present-classes 口径，"
                "与主指标固定六类（metric_policy）不一致；建议配置修订为固定六类表述"
                "（本检查不改配置，仅提示）",
                {"class_set_policy": label_model.get("class_set_policy"),
                 "metric_policy_primary": primary,
                 "protocol_class_set_policy": (gas_eval or {}).get("class_set_policy")})
    else:
        log.add("task.gas.r2.metrics.class_set_policy_consistency", task, "pass",
                "class_set_policy 与固定六类主指标口径一致")


def _r2_check_rul_metrics(validator: "TaskValidator", protocol: Any,
                          dataset_audit: Dict[str, Any], log: CheckLog) -> None:
    task = "rul"
    label_model = validator.cfg.get("label_model") if isinstance(
        validator.cfg.get("label_model"), dict) else {}
    mp = label_model.get("metric_policy")
    problems: List[Dict[str, Any]] = []
    audit_rul = dataset_audit.get("datasets", {}).get("cmapss", {}).get(
        "static_facts_for_validate", {}).get("test_rul", {})
    audit_rul_count = len(audit_rul)
    keys: List[str] = []
    if not isinstance(mp, dict):
        problems.append({"problem": "rul.label_model.metric_policy 缺失或不是对象"})
    else:
        if mp.get("final_scoring_unit") != "test_engine_end_cycle":
            problems.append({"problem": "final_scoring_unit!=test_engine_end_cycle",
                             "value": mp.get("final_scoring_unit")})
        count = mp.get("final_label_count")
        if not _is_int(count):
            problems.append({"problem": "final_label_count 非整数", "value": count})
        elif count != 707:
            problems.append({"problem": "final_label_count!=707", "value": count})
        if audit_rul_count != 707:
            problems.append({"problem": "审计 RUL 真值数!=707", "audit_count": audit_rul_count})
        if _is_int(count) and count != audit_rul_count:
            problems.append({"problem": "final_label_count 与审计 RUL 真值数不一致",
                             "config": count, "audit": audit_rul_count})
        keys = mp.get("keys") if isinstance(mp.get("keys"), list) else []
        for required_key in ("eval/current/overestimate_rate", "eval/current/overestimate_p95"):
            if required_key not in keys:
                problems.append({"problem": "keys 缺少 {}".format(required_key)})
        if not _r2_text(mp.get("overestimate_definition")):
            problems.append({"problem": "overestimate_definition 缺失"})
        rows_note = _r2_text(mp.get("final_rows_not_denominator"))
        if not rows_note:
            problems.append({"problem": "final_rows_not_denominator 缺失"})
        else:
            if "104897" not in rows_note:
                problems.append({"problem": "final_rows_not_denominator 未写明 104897 行"})
            if "707" not in rows_note:
                problems.append({"problem": "final_rows_not_denominator 未写明 707 条标签"})
    log.add("task.rul.r2.metrics.final_unit", task, "fail" if problems else "pass",
            "RUL 终测评分单位为 test_engine_end_cycle、707 条末周期真值，"
            "含 overestimate_rate/p95 与 104897 行不作分母的说明",
            {"problems": problems} if problems else
            {"final_scoring_unit": mp.get("final_scoring_unit"),
             "final_label_count": mp.get("final_label_count"),
             "audit_rul_count": audit_rul_count,
             "keys": keys})
    consistency_problems: List[Dict[str, Any]] = []
    evaluation = protocol.get("evaluation") if isinstance(protocol, dict) else None
    rul_eval = evaluation.get("rul") if isinstance(evaluation, dict) else None
    proto_mp = rul_eval.get("metric_policy") if isinstance(rul_eval, dict) else None
    if not isinstance(proto_mp, dict):
        consistency_problems.append({"problem": "protocol.evaluation.rul.metric_policy 缺失"})
    else:
        if isinstance(mp, dict):
            if mp.get("final_scoring_unit") != proto_mp.get("final_scoring_unit"):
                consistency_problems.append({"problem": "final_scoring_unit 与协议不一致",
                                             "config": mp.get("final_scoring_unit"),
                                             "protocol": proto_mp.get("final_scoring_unit")})
            if mp.get("final_label_count") != proto_mp.get("final_label_count"):
                consistency_problems.append({"problem": "final_label_count 与协议不一致",
                                             "config": mp.get("final_label_count"),
                                             "protocol": proto_mp.get("final_label_count")})
        proto_keys = proto_mp.get("keys") if isinstance(proto_mp.get("keys"), list) else []
        for required_key in ("eval/current/overestimate_rate", "eval/current/overestimate_p95"):
            if required_key not in proto_keys:
                consistency_problems.append({"problem": "协议 keys 缺少 {}".format(required_key)})
        if not _r2_text(proto_mp.get("final_rows_not_denominator")):
            consistency_problems.append({"problem": "协议 final_rows_not_denominator 缺失"})
        secondary = rul_eval.get("secondary") if isinstance(rul_eval, dict) else None
        if isinstance(secondary, list):
            if "underestimate_tail" in secondary:
                consistency_problems.append({"problem": "协议 secondary 仍使用 underestimate_tail"})
            for required_key in ("eval/current/overestimate_rate", "eval/current/overestimate_p95"):
                if required_key not in secondary:
                    consistency_problems.append(
                        {"problem": "协议 secondary 缺少 {}".format(required_key)})
    log.add("task.rul.r2.metrics.protocol_consistency", task,
            "fail" if consistency_problems else "pass",
            "RUL 配置 metric_policy 与 protocol.evaluation.rul 的终测单位/标签数/风险方向一致",
            {"problems": consistency_problems} if consistency_problems else
            {"final_scoring_unit": (proto_mp or {}).get("final_scoring_unit"),
             "final_label_count": (proto_mp or {}).get("final_label_count")})


def _r2_check_final_evaluation(protocol: Any, validators: Dict[str, "TaskValidator"],
                               log: CheckLog) -> None:
    if not isinstance(protocol, dict):
        log.add("r2.final_evaluation.modes", "protocol", "fail",
                "data_protocol.json 不可用，无法校验终测模式")
        return
    final_eval = protocol.get("final_evaluation")
    modes = final_eval.get("modes") if isinstance(final_eval, dict) else None
    problems: List[Dict[str, Any]] = []
    if not isinstance(modes, dict):
        problems.append({"problem": "final_evaluation.modes 缺失或不是对象"})
        modes = {}
    required_status = {"PERMANENT_HOLDOUT_STATIC": False, "SYSTEM_ONLINE_FINAL": True}
    details: Dict[str, Any] = {}
    for mode_name, expected_updates in required_status.items():
        mode = modes.get(mode_name)
        if not isinstance(mode, dict):
            problems.append({"problem": "缺少终测模式 {}".format(mode_name)})
            continue
        if mode.get("updates_during_stream") is not expected_updates:
            problems.append({"problem": "{} updates_during_stream={!r} 期望 {!r}".format(
                mode_name, mode.get("updates_during_stream"), expected_updates)})
        for key in ("answers", "score_label", "current_status"):
            if not _r2_text(mode.get(key)):
                problems.append({"problem": "{}.{} 缺失".format(mode_name, key)})
        details[mode_name] = {
            "updates_during_stream": mode.get("updates_during_stream"),
            "answers": mode.get("answers"),
            "score_label": mode.get("score_label"),
            "current_status": mode.get("current_status"),
        }
    system_status = _r2_text((modes.get("SYSTEM_ONLINE_FINAL") or {}).get("current_status"))
    if system_status:
        if "未执行" not in system_status:
            problems.append({"problem": "SYSTEM_ONLINE_FINAL.current_status 未明示“未执行”"})
        if "冒充" not in system_status:
            problems.append({"problem": "SYSTEM_ONLINE_FINAL.current_status 未明示“不得用永久留出冒充”"})
    log.add("r2.final_evaluation.modes", "protocol", "fail" if problems else "pass",
            "协议区分 PERMANENT_HOLDOUT_STATIC（不更新）与 SYSTEM_ONLINE_FINAL（在线更新），"
            "并明示本地未执行/不得冒充",
            {"problems": problems} if problems else details)
    split_problems: List[Dict[str, Any]] = []
    for task in TASK_NAMES:
        validator = validators.get(task)
        if validator is None:
            continue
        locked = validator.role_cfgs.get("locked_final")
        mode = locked.get("evaluation_mode") if isinstance(locked, dict) else None
        if mode != "PERMANENT_HOLDOUT_STATIC":
            split_problems.append({"task": task, "evaluation_mode": mode,
                                   "expected": "PERMANENT_HOLDOUT_STATIC"})
    log.add("r2.final_evaluation.split_modes", "cross_task",
            "fail" if split_problems else "pass",
            "三份 split 配置 locked_final.evaluation_mode 均为 PERMANENT_HOLDOUT_STATIC",
            {"problems": split_problems} if split_problems else
            {"evaluation_mode": "PERMANENT_HOLDOUT_STATIC"})


def _r2_check_run_modes(protocol: Any, log: CheckLog) -> None:
    if not isinstance(protocol, dict):
        log.add("r2.run_modes.definitions", "protocol", "fail",
                "data_protocol.json 不可用，无法校验运行模式")
        return
    run_modes = protocol.get("run_modes")
    problems: List[Dict[str, Any]] = []
    if not isinstance(run_modes, dict):
        problems.append({"problem": "run_modes 缺失或不是对象"})
        run_modes = {}
    expected_block = {"DEV_LOCAL_PUBLIC": False, "OFFICIAL_EVAL": True}
    for mode_name, expected_blocked in expected_block.items():
        mode = run_modes.get(mode_name)
        if not isinstance(mode, dict):
            problems.append({"problem": "缺少运行模式 {}".format(mode_name)})
            continue
        if mode.get("blocked_when_initialization_unresolved") is not expected_blocked:
            problems.append({
                "problem": "{} blocked_when_initialization_unresolved={!r} 期望 {!r}".format(
                    mode_name, mode.get("blocked_when_initialization_unresolved"),
                    expected_blocked)})
    dev_mode = run_modes.get("DEV_LOCAL_PUBLIC") if isinstance(run_modes, dict) else None
    dev_text = ""
    if isinstance(dev_mode, dict):
        dev_text = " ".join(_r2_text(dev_mode.get(key)) for key in
                            ("definition", "initialization", "notes"))
        if "不要求官方书面许可" not in dev_text:
            problems.append({"problem": "DEV_LOCAL_PUBLIC 未写明“不要求官方书面许可”"})
        if not any(phrase in dev_text for phrase in (
                "不因正式初始化未确认而停工", "不得因正式初始化未确认而停工")):
            problems.append({"problem": "DEV_LOCAL_PUBLIC 未写明“不因正式初始化未确认而停工”"})
    init_branches = protocol.get("initialization_branches")
    applies = init_branches.get("applies_to_run_modes") if isinstance(
        init_branches, dict) else None
    if not isinstance(applies, dict):
        problems.append({"problem": "initialization_branches.applies_to_run_modes 缺失"})
    else:
        for mode_name in expected_block:
            if mode_name not in applies:
                problems.append({"problem": "applies_to_run_modes 缺少 {}".format(mode_name)})
    log.add("r2.run_modes.definitions", "protocol", "fail" if problems else "pass",
            "协议 run_modes 区分 DEV_LOCAL_PUBLIC（不阻塞）与 OFFICIAL_EVAL（初始化未决则阻塞），"
            "并登记 applies_to_run_modes",
            {"problems": problems} if problems else
            {"modes": {name: {"blocked_when_initialization_unresolved":
                              (run_modes.get(name) or {}).get(
                                  "blocked_when_initialization_unresolved")}
                       for name in expected_block}})
    branch_problems: List[Dict[str, Any]] = []
    branches = init_branches.get("branches") if isinstance(init_branches, dict) else None
    if not isinstance(branches, dict):
        branch_problems.append({"problem": "initialization_branches.branches 缺失"})
    else:
        for branch_id in ("I00_blocked", "I01_env_approved_A_data",
                          "I02_official_initial_model", "I03_packaged_A_weights"):
            branch = branches.get(branch_id)
            if not isinstance(branch, dict):
                branch_problems.append({"problem": "缺少分支 {}".format(branch_id)})
                continue
            run_modes_field = branch.get("run_modes")
            if not isinstance(run_modes_field, list) or not run_modes_field:
                branch_problems.append({"problem": "分支 {} 缺少 run_modes".format(branch_id)})
                continue
            unknown = [m for m in run_modes_field if m not in expected_block]
            if unknown:
                branch_problems.append({"problem": "分支 {} run_modes 含未知模式".format(branch_id),
                                        "unknown": unknown})
    log.add("r2.run_modes.init_branches", "protocol",
            "fail" if branch_problems else "pass",
            "I00–I03 四个初始化分支均含 run_modes 字段",
            {"problems": branch_problems} if branch_problems else
            {"branches": {bid: branches.get(bid, {}).get("run_modes")
                          for bid in ("I00_blocked", "I01_env_approved_A_data",
                                      "I02_official_initial_model", "I03_packaged_A_weights")}
             if isinstance(branches, dict) else None})


def _validate_r2_checks(protocol: Any, validators: Dict[str, "TaskValidator"],
                        task_cfgs: Dict[str, Any], dataset_audit: Dict[str, Any],
                        log: CheckLog) -> None:
    """r2 修订项统一入口。"""
    _r2_check_version(protocol, task_cfgs, log)
    _r2_check_round_semantics(protocol, task_cfgs, log)
    _r2_check_role_conditions(protocol, task_cfgs, log)
    _r2_check_source_registration(protocol, task_cfgs, log)
    for task in TASK_NAMES:
        validator = validators.get(task)
        if validator is None:
            continue
        _r2_check_arrival_sequence(validator, log)
        _r2_check_gate_availability(validator, log)
        _r2_check_gate_negative_selfcheck(validator, log)
    gas_validator = validators.get("gas")
    if gas_validator is not None:
        _r2_check_gas_metrics(gas_validator, protocol, log)
    rul_validator = validators.get("rul")
    if rul_validator is not None:
        _r2_check_rul_metrics(rul_validator, protocol, dataset_audit, log)
    _r2_check_final_evaluation(protocol, validators, log)
    _r2_check_run_modes(protocol, log)


def _config_sha256(path: Path) -> Optional[str]:
    try:
        return sha256_file(path)
    except OSError:
        return None


def run_validate(args: argparse.Namespace) -> int:
    """按 _work/split_config_schema.md 契约 + Lead 最新约定校验切分配置与协议。"""
    started = time.perf_counter()
    data_root, root_source = resolve_data_root(args.data_root)
    out_dir = resolve_out_dir(args.out_dir)
    configs_dir = Path(args.configs_dir).expanduser().resolve() if args.configs_dir \
        else (repo_root() / "configs")
    log = CheckLog()

    required_outputs = ["dataset_audit.json", "file_inventory.json", "manifest.json",
                        "audit.digest.json"]
    missing_outputs = [name for name in required_outputs if not (out_dir / name).is_file()]
    if missing_outputs:
        raise ConfigError(
            "输出目录缺少审计产物 {}（请先运行 audit，或用 --out-dir 指向已有产物目录）".format(
                missing_outputs))
    dataset_audit = read_json(out_dir / "dataset_audit.json")
    inventory = read_json(out_dir / "file_inventory.json")
    manifest = read_json(out_dir / "manifest.json")
    audit_digest = read_json(out_dir / "audit.digest.json")
    facts = dataset_audit["datasets"]
    manifest_units = {task: {} for task in TASK_NAMES}
    for unit in manifest.get("units", []):
        manifest_units.setdefault(unit.get("task"), {})[unit.get("unit_id")] = unit

    progress("[validate] 数据根: {} (来源: {})".format(data_root, root_source))
    progress("[validate] 配置目录: {}".format(configs_dir))
    progress("[validate] 审计产物: {} (audit_id={}...)".format(
        out_dir, str(audit_digest.get("audit_id"))[:16]))

    previous_digest: Optional[Dict[str, Any]] = None
    previous_path = out_dir / "validation.digest.json"
    if previous_path.is_file():
        try:
            previous_digest = read_json(previous_path)
        except (OSError, ValueError):
            previous_digest = None

    task_metas: Dict[str, Any] = {}
    task_cfgs: Dict[str, Any] = {}
    validators: Dict[str, "TaskValidator"] = {}
    config_hashes: Dict[str, Optional[str]] = {}
    split_dir = configs_dir / "data_splits"
    for task in TASK_NAMES:
        cfg_path = split_dir / "{}.json".format(task)
        rel = "data_splits/{}.json".format(task)
        config_hashes[task] = _config_sha256(cfg_path)
        if not cfg_path.is_file():
            log.add("task.{}.config.present".format(task), task, "fail",
                    "缺少配置文件 {}".format(rel))
            continue
        try:
            cfg = read_json(cfg_path)
        except ValueError as exc:
            log.add("task.{}.config.json".format(task), task, "fail",
                    "{} 不是合法 JSON: {}".format(rel, exc))
            continue
        task_cfgs[task] = cfg
        validator = TaskValidator(task, cfg, rel, facts, data_root,
                                  manifest_units.get(task, {}), inventory, log)
        meta = validator.run()
        meta["sha256"] = config_hashes[task]
        task_metas[task] = meta
        validators[task] = validator

    protocol_path = configs_dir / "data_protocol.json"
    protocol_rel = "data_protocol.json"
    protocol: Any = None
    config_hashes["protocol"] = _config_sha256(protocol_path)
    protocol_meta: Dict[str, Any] = {}
    if not protocol_path.is_file():
        log.add("protocol.present", "protocol", "fail", "缺少配置文件 {}".format(protocol_rel))
    else:
        try:
            protocol = read_json(protocol_path)
        except ValueError as exc:
            protocol = None
            log.add("protocol.json", "protocol", "fail",
                    "{} 不是合法 JSON: {}".format(protocol_rel, exc))
        if protocol is not None:
            protocol_meta = _validate_protocol(protocol, protocol_rel, task_metas,
                                               config_hashes, log)

    _validate_hash_and_manifest(dataset_audit, inventory, manifest, audit_digest, data_root,
                                out_dir, bool(getattr(args, "rehash", False)), log)
    _cross_task_checks(task_metas, facts, manifest, log)
    # r2 修订项：版本/轮次/到达时序/门控可用性与负向自检/指标口径/终测模式/运行模式
    _validate_r2_checks(protocol, validators, task_cfgs, dataset_audit, log)

    # 重跑一致性项与运行方式相关项（--rehash）不进入可复现摘要：
    # 否则“首次 not_applicable / 第二次 pass”或“带/不带 --rehash”会改变摘要，掩盖真正的可复现性。
    digest_excluded_ids = {"validate.rerun.digest_stable", "cross.inventory.rehash"}
    rerun_check_id = "validate.rerun.digest_stable"
    checks_for_digest = [{"id": c["id"], "task": c["task"], "status": c["status"],
                          "detail": c.get("detail", "")}
                         for c in log.checks if c["id"] not in digest_excluded_ids]
    summary_for_digest = {status: sum(1 for c in checks_for_digest if c["status"] == status)
                          for status in VALID_CHECK_STATUS}
    digest_payload = {
        "validation_schema": "zxe-validation-digest/1.0.0",
        "audit_id": audit_digest.get("audit_id"),
        "manifest_id": manifest.get("manifest_id"),
        "config_hashes": config_hashes,
        "checks": checks_for_digest,
        "summary": summary_for_digest,
    }
    validation_digest = {
        "schema_version": "zxe-validation-digest/1.0.0",
        "digest_method": "sha256(canonical JSON: sort_keys, separators=(',',':'), ensure_ascii=False, UTF-8)",
        "generated_at_excluded": True,
        "audit_id": audit_digest.get("audit_id"),
        "manifest_id": manifest.get("manifest_id"),
        "config_hashes": config_hashes,
        "summary": summary_for_digest,
        "checks_digest": digest_of(checks_for_digest),
        "validation_id": digest_of(digest_payload),
    }
    validation_digest["config_status"] = {task: (meta or {}).get("status")
                                          for task, meta in task_metas.items()}
    if previous_digest is None:
        log.add(rerun_check_id, "cross_task", "not_applicable",
                "未发现上一次 validation.digest.json，本次为首次校验")
    elif previous_digest.get("validation_id") == validation_digest["validation_id"]:
        log.add(rerun_check_id, "cross_task", "pass",
                "与上一次 validation.digest.json 的 validation_id 相同（重跑字节一致）",
                {"validation_id": validation_digest["validation_id"]})
    else:
        log.add(rerun_check_id, "cross_task", "warn",
                "validation_id 与上一次不同（配置或审计产物有变动，属预期；"
                "未改动配置连跑两次时 validation.digest.json 应字节一致）",
                {"previous": previous_digest.get("validation_id"),
                 "current": validation_digest["validation_id"]})

    summary = {status: log.count(status) for status in VALID_CHECK_STATUS}
    fails = [c for c in log.checks if c["status"] == "fail"]
    elapsed = time.perf_counter() - started
    report = {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "validation_schema": "zxe-validation/1.0.0",
        "contract": "配套材料/项目工作资料/数据审计与切分/_work/split_config_schema.md (2026-11-11 v1) + Lead 2026-11-11 最新约定",
        "generated_at_utc": now_utc_iso(),
        "run": {
            "argv": sys.argv,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "data_root_source": root_source,
            "rehash": bool(getattr(args, "rehash", False)),
            "elapsed_seconds": round(elapsed, 3),
            "exit_code": 1 if fails else 0,
        },
        "data_root": {"resolved": str(data_root), "source": root_source},
        "out_dir": str(out_dir),
        "configs_dir": str(configs_dir),
        "audit_inputs": {
            "audit_id": audit_digest.get("audit_id"),
            "manifest_id": manifest.get("manifest_id"),
            "dataset_audit_digest": audit_digest.get("dataset_audit_digest"),
            "file_inventory_digest": audit_digest.get("file_inventory_digest"),
        },
        "configs": task_metas,
        "protocol": protocol_meta,
        "checks": log.checks,
        "task_checks": [c for c in log.checks if c["task"] in TASK_NAMES],
        "cross_task_checks": [c for c in log.checks if c["task"] in ("cross_task", "protocol")],
        "summary": dict(summary, total=len(log.checks), failed=summary["fail"]),
        "validation_id": validation_digest["validation_id"],
    }
    write_json(out_dir / "validation_report.json", report)
    write_json(out_dir / "validation.digest.json", validation_digest)

    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    print("")
    print("校验配置目录: {}".format(configs_dir))
    print("报告: {}".format(out_dir / "validation_report.json"))
    print("摘要: {}".format(out_dir / "validation.digest.json"))
    if fails:
        print("")
        print("FAIL 明细（{} 项）:".format(len(fails)))
        for check in fails[:40]:
            print("  [{}] {}: {}".format(check["task"], check["id"], check["detail"]))
        if len(fails) > 40:
            print("  ... 其余 {} 项见 validation_report.json".format(len(fails) - 40))
    print("")
    print("耗时 {:.2f}s，退出码 {}".format(elapsed, 1 if fails else 0))
    return 1 if fails else 0


def cmd_validate(args: argparse.Namespace) -> int:
    return run_validate(args)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_data_and_validate_splits.py",
        description="智训引擎数据审计与切分配置校验（只用标准库；原始数据只读）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "数据根优先级: --data-root > 环境变量 {env} > 平台默认候选；Linux 必须显式提供。\n"
            "输出目录优先级: --out-dir > 环境变量 {audit_env} > <repo>/outputs/data_audit。\n"
            "示例: python scripts/audit_data_and_validate_splits.py audit --hash-workers 8"
        ).format(env=DATA_ROOT_ENV, audit_env=AUDIT_DIR_ENV),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", default=None,
                        help="数据根目录（含三个数据集子目录）；缺省读 {} 或平台默认候选".format(DATA_ROOT_ENV))
    common.add_argument("--out-dir", default=None,
                        help="输出目录；缺省读 {} 或 <repo>/outputs/data_audit".format(AUDIT_DIR_ENV))

    audit_parser = subparsers.add_parser(
        "audit", parents=[common], help="核对三数据集事实并写 dataset_audit/file_inventory/manifest/digest")
    audit_parser.add_argument("--hash-workers", type=int, default=DEFAULT_HASH_WORKERS,
                              help="SHA-256 并发线程数（默认 {}）".format(DEFAULT_HASH_WORKERS))
    audit_parser.add_argument("--skip-hash", action="store_true",
                              help="只统计事实不计算内容哈希（调试用；正式清单不要用）")
    audit_parser.set_defaults(func=cmd_audit)

    validate_parser = subparsers.add_parser(
        "validate", parents=[common], help="按契约校验 configs/data_splits/*.json 与 data_protocol.json")
    validate_parser.add_argument("--configs-dir", default=None,
                                 help="配置目录；缺省 <repo>/configs")
    validate_parser.add_argument("--rehash", action="store_true",
                                 help="额外重算磁盘文件 SHA-256 与 file_inventory 比对（较慢）")
    validate_parser.set_defaults(func=cmd_validate)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        sys.stderr.write("[配置错误] {}\n".format(exc))
        return 2
    except KeyboardInterrupt:
        sys.stderr.write("[中断] 用户取消\n")
        return 130


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    sys.exit(main())
