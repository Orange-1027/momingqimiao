"""气体 E0 数据加载：严格按 configs/data_splits/gas.json 的角色与留出规则。

设计约束（来自协议 r3）：
- 原始数据只读，路径相对 ZHIXUN_DATA_ROOT 或 --data-root；
- 特征固定 128 维、顺序为 token 索引 1..128，排除标签、行号、批次 ID 等身份字段；
- init_fit = batch1+batch2 扣除 holdout_rules 规定的旧域留出（逐源单位×逐类别、sha256 排序）；
- init_valid = batch3 全部；dev_stream = streams.dev 事件（batch4/5/6）；
- candidate_gate / locked_final / old_domain_audit 不进入本轮训练或调参。

本模块只读取与切分，不做任何拟合。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

FEATURE_COUNT = 128
LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)


class GasDataError(RuntimeError):
    """数据/配置不符合协议时抛出，禁止静默降级。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")


# ---------------------------------------------------------------------------
# 单行解析与单位加载
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    sample_id: str
    unit_id: str
    row_index: int
    features: Tuple[float, ...]
    label: int


@dataclass
class UnitRows:
    unit_id: str
    path: Path
    file_sha256: str
    features: List[Tuple[float, ...]]
    labels: List[int]
    row_ids: List[int]

    @property
    def n_rows(self) -> int:
        return len(self.labels)

    def sample(self, row_index: int) -> Sample:
        return Sample(
            sample_id="{}#row{:05d}".format(self.unit_id, row_index),
            unit_id=self.unit_id,
            row_index=row_index,
            features=self.features[row_index],
            label=self.labels[row_index],
        )


def parse_dat_line(line: str, line_no: int, source: str) -> Tuple[Tuple[float, ...], int]:
    tokens = line.split()
    if not tokens:
        raise GasDataError("{}:{} 空行".format(source, line_no))
    if len(tokens) != FEATURE_COUNT + 1:
        raise GasDataError("{}:{} token数={} 期望{}".format(
            source, line_no, len(tokens), FEATURE_COUNT + 1))
    label = parse_label_token(tokens[0], line_no, source)
    return parse_feature_tokens(tokens[1:], line_no, source), label


def parse_label_token(token: str, line_no: int, source: str) -> int:
    try:
        label = int(token)
    except ValueError as exc:
        raise GasDataError("{}:{} 标签非法 {!r}".format(source, line_no, token)) from exc
    if label not in LABELS:
        raise GasDataError("{}:{} 标签超出1..6: {}".format(source, line_no, label))
    return label


def parse_feature_tokens(tokens: Sequence[str], line_no: int, source: str) -> Tuple[float, ...]:
    if len(tokens) != FEATURE_COUNT:
        raise GasDataError("{}:{} 特征数={} 期望{}".format(
            source, line_no, len(tokens), FEATURE_COUNT))
    features: List[float] = []
    for offset, token in enumerate(tokens):
        if ":" not in token:
            raise GasDataError("{}:{} 特征token缺少冒号 {!r}".format(source, line_no, token))
        index_text, value_text = token.split(":", 1)
        if int(index_text) != offset + 1:
            raise GasDataError("{}:{} 特征索引乱序：位置{}得到{}".format(
                source, line_no, offset + 1, index_text))
        features.append(float(value_text))
    return tuple(features)


def load_unit(data_root: Path, source_subdir: str, unit_id: str) -> UnitRows:
    """unit_id 形如 gas.batchN；文件为 <data_root>/<source_subdir>/batchN.dat。"""
    if not unit_id.startswith("gas.batch"):
        raise GasDataError("非法气体 unit_id: {!r}".format(unit_id))
    try:
        batch_no = int(unit_id[len("gas.batch"):])
    except ValueError as exc:
        raise GasDataError("非法气体 unit_id: {!r}".format(unit_id)) from exc
    path = data_root / source_subdir / "batch{}.dat".format(batch_no)
    if not path.is_file():
        raise GasDataError("缺少气体数据文件: {}".format(path))
    features: List[Tuple[float, ...]] = []
    labels: List[int] = []
    with path.open("r", encoding="ascii") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row_features, label = parse_dat_line(line, line_no, str(path))
            features.append(row_features)
            labels.append(label)
    return UnitRows(
        unit_id=unit_id,
        path=path,
        file_sha256=sha256_file(path),
        features=features,
        labels=labels,
        row_ids=list(range(len(labels))),
    )


# ---------------------------------------------------------------------------
# 复算旧域留出（必须与 gas.json holdout_rules 完全一致）
# ---------------------------------------------------------------------------


def compute_holdout(units: Sequence[UnitRows], rule: Dict[str, Any]) -> Dict[str, List[int]]:
    salt = str(rule.get("salt") or "")
    fraction = float(rule.get("fraction"))
    if not salt:
        raise GasDataError("holdout_rules.salt 缺失，无法复算留出")
    if not (0.0 < fraction <= 1.0):
        raise GasDataError("holdout fraction 非法: {}".format(fraction))
    holdout: Dict[str, List[int]] = {}
    for unit in units:
        selected: List[int] = []
        for label in LABELS:
            indices = [i for i, value in enumerate(unit.labels) if value == label]
            if not indices:
                continue
            ranked = sorted(
                indices,
                key=lambda i: hashlib.sha256(
                    "{}|{}|{}".format(salt, unit.unit_id, i).encode("utf-8")
                ).hexdigest(),
            )
            take = int(math.ceil(fraction * len(indices)))
            selected.extend(ranked[:take])
        holdout[unit.unit_id] = sorted(selected)
    return holdout


# ---------------------------------------------------------------------------
# 切分装载
# ---------------------------------------------------------------------------


@dataclass
class DevEvent:
    event_id: str
    unit_id: str
    order: int
    samples: List[Sample] = field(default_factory=list)


@dataclass
class GasSplitBundle:
    split_config_path: Path
    split_config_sha256: str
    split_config: Dict[str, Any]
    data_root: Path
    source_subdir: str
    init_fit: List[Sample]
    init_valid: List[Sample]
    dev_events: List[DevEvent]
    old_domain_audit: List[Sample]
    holdout_by_unit: Dict[str, int]
    holdout_labels_by_unit: Dict[str, Dict[str, int]]
    unit_rows: Dict[str, UnitRows]
    data_identity: Dict[str, Any]

    def role_counts(self) -> Dict[str, int]:
        return {
            "init_fit": len(self.init_fit),
            "init_valid": len(self.init_valid),
            "dev_stream": sum(len(e.samples) for e in self.dev_events),
            "old_domain_audit": len(self.old_domain_audit),
        }


def resolve_data_root(cli_value: Optional[str]) -> Path:
    import os

    raw = cli_value or os.environ.get("ZHIXUN_DATA_ROOT")
    if not raw:
        raise GasDataError("未提供数据根：请传 --data-root 或设置 ZHIXUN_DATA_ROOT")
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise GasDataError("数据根不存在: {}".format(root))
    return root


def load_gas_split(split_config_path: Path, data_root: Path) -> GasSplitBundle:
    config_path = split_config_path.resolve()
    if not config_path.is_file():
        raise GasDataError("缺少切分配置: {}".format(config_path))
    config = read_json(config_path)
    if config.get("task") != "gas":
        raise GasDataError("切分配置 task={!r} 不是 gas".format(config.get("task")))

    data_source = config.get("data_source") or {}
    source_subdir = str(data_source.get("source_subdir") or "")
    if not source_subdir:
        raise GasDataError("data_source.source_subdir 缺失")
    roles = config.get("roles") or {}
    for role in ("init_fit", "init_valid", "dev_stream", "candidate_gate",
                 "locked_final", "old_domain_audit"):
        if role not in roles:
            raise GasDataError("缺少角色: {}".format(role))

    init_units = list(roles["init_fit"].get("unit_ids") or [])
    valid_units = list(roles["init_valid"].get("unit_ids") or [])
    dev_configs = list(roles["dev_stream"].get("unit_ids") or [])
    holdout_role_units = list(roles["old_domain_audit"].get("unit_ids") or [])
    if not init_units or not valid_units or not dev_configs:
        raise GasDataError("init_fit/init_valid/dev_stream 的 unit_ids 不能为空")

    all_units = sorted(set(init_units) | set(valid_units) | set(dev_configs) | set(holdout_role_units))
    unit_rows = {unit: load_unit(data_root, source_subdir, unit) for unit in all_units}

    holdout_rules = config.get("holdout_rules") or []
    if len(holdout_rules) != 1:
        raise GasDataError("gas 期望恰好1条 holdout_rules，实际{}".format(len(holdout_rules)))
    rule = holdout_rules[0]
    source_units = list(rule.get("source_units") or [])
    if not set(source_units).issubset(set(unit_rows)):
        raise GasDataError("holdout source_units 未全部装载: {}".format(source_units))
    holdout_sets = compute_holdout([unit_rows[u] for u in source_units], rule)

    holdout_index: Dict[str, set] = {}
    for unit, rows in holdout_sets.items():
        holdout_index[unit] = set(rows)

    init_fit: List[Sample] = []
    for unit in init_units:
        rows = unit_rows[unit]
        excluded = holdout_index.get(unit, set())
        for row_index in range(rows.n_rows):
            if row_index in excluded:
                continue
            init_fit.append(rows.sample(row_index))

    init_valid: List[Sample] = []
    for unit in valid_units:
        rows = unit_rows[unit]
        for row_index in range(rows.n_rows):
            init_valid.append(rows.sample(row_index))

    streams = config.get("streams") or {}
    dev_stream = streams.get("dev") or {}
    events: List[DevEvent] = []
    for event in dev_stream.get("events") or []:
        unit_id = str(event.get("unit_id"))
        if unit_id not in dev_configs:
            raise GasDataError("dev 事件 unit_id={!r} 不在 dev_stream 角色单位内".format(unit_id))
        rows = unit_rows[unit_id]
        samples = [rows.sample(i) for i in range(rows.n_rows)]
        events.append(DevEvent(event_id=str(event.get("event_id")), unit_id=unit_id,
                               order=int(event.get("order")), samples=samples))
    if not events:
        raise GasDataError("streams.dev.events 为空")
    events.sort(key=lambda e: e.order)

    old_domain_audit: List[Sample] = []
    for unit in holdout_role_units:
        for row_index in holdout_sets.get(unit, []):
            old_domain_audit.append(unit_rows[unit].sample(row_index))
    old_domain_audit.sort(key=lambda s: s.sample_id)

    holdout_by_unit = {unit: len(rows) for unit, rows in holdout_sets.items()}
    holdout_labels_by_unit: Dict[str, Dict[str, int]] = {}
    for unit, rows in holdout_sets.items():
        counts: Dict[str, int] = {}
        for row_index in rows:
            label = unit_rows[unit].labels[row_index]
            counts[str(label)] = counts.get(str(label), 0) + 1
        holdout_labels_by_unit[unit] = counts

    bundle = GasSplitBundle(
        split_config_path=config_path,
        split_config_sha256=sha256_file(config_path),
        split_config=config,
        data_root=data_root,
        source_subdir=source_subdir,
        init_fit=init_fit,
        init_valid=init_valid,
        dev_events=events,
        old_domain_audit=old_domain_audit,
        holdout_by_unit=holdout_by_unit,
        holdout_labels_by_unit=holdout_labels_by_unit,
        unit_rows=unit_rows,
        data_identity={},
    )
    bundle.data_identity = build_data_identity(bundle)
    return bundle


def build_data_identity(bundle: GasSplitBundle) -> Dict[str, Any]:
    units = {}
    for unit_id, rows in sorted(bundle.unit_rows.items()):
        units[unit_id] = {
            "file": str(rows.path),
            "relative_path": str(rows.path.relative_to(bundle.data_root)),
            "sha256": rows.file_sha256,
            "rows": rows.n_rows,
        }
    return {
        "dataset_key": (bundle.split_config.get("data_source") or {}).get("dataset_key"),
        "source_registration": (bundle.split_config.get("data_source") or {}).get("source_registration"),
        "official_package_identity": (bundle.split_config.get("data_source") or {}).get(
            "official_package_identity"),
        "data_root": str(bundle.data_root),
        "source_subdir": bundle.source_subdir,
        "split_config_sha256": bundle.split_config_sha256,
        "units": units,
        "feature_count": FEATURE_COUNT,
        "feature_order": ["f{:03d}".format(i) for i in range(1, FEATURE_COUNT + 1)],
        "feature_source_note": "原始 .dat 每行 129 token：token[0]=标签，token[1..128]=特征 f001..f128；"
                               "不含行号/批次/时间等身份字段进入特征。",
    }


def verify_bundle_against_config(bundle: GasSplitBundle) -> Dict[str, Any]:
    """校验实际装载与配置 expected_* 一致，且角色隔离。"""
    config = bundle.split_config
    roles = config["roles"]
    problems: List[str] = []
    expected = {
        "init_fit": int(roles["init_fit"].get("expected_rows")) if roles["init_fit"].get("expected_rows") else None,
        "init_valid": int(roles["init_valid"].get("expected_rows")) if roles["init_valid"].get("expected_rows") else None,
        "old_domain_audit": int(roles["old_domain_audit"].get("expected_rows")) if roles["old_domain_audit"].get("expected_rows") else None,
    }
    actual = {
        "init_fit": len(bundle.init_fit),
        "init_valid": len(bundle.init_valid),
        "old_domain_audit": len(bundle.old_domain_audit),
    }
    for role, expected_rows in expected.items():
        if expected_rows is not None and actual[role] != expected_rows:
            problems.append("role {}: 实际{}行 != expected_rows {}".format(role, actual[role], expected_rows))
    if sum(bundle.holdout_by_unit.values()) != actual["old_domain_audit"]:
        problems.append("holdout 行数与 old_domain_audit 行数不一致")
    # 隔离：init_fit 不得包含 holdout 行、不得包含非 init 单位
    init_units = set(roles["init_fit"]["unit_ids"])
    holdout_pairs = set()
    for unit, rows in bundle.holdout_by_unit.items():
        count = len(bundle.unit_rows[unit].labels)
        selected = set()
        # 用与留出规则相同的方法重建行集合（避免依赖排序后的样本列表）
        for sample in bundle.old_domain_audit:
            if sample.unit_id == unit:
                selected.add(sample.row_index)
        holdout_pairs.update((unit, row) for row in selected)
    fit_pairs = {(s.unit_id, s.row_index) for s in bundle.init_fit}
    if fit_pairs & holdout_pairs:
        problems.append("init_fit 与旧域留出存在重叠 {} 行".format(len(fit_pairs & holdout_pairs)))
    for unit, _row in fit_pairs:
        if unit not in init_units:
            problems.append("init_fit 含非 init_fit 单位: {}".format(unit))
            break
    # init_valid / dev 不得与 init_fit 重叠
    valid_pairs = {(s.unit_id, s.row_index) for s in bundle.init_valid}
    dev_pairs = {(s.unit_id, s.row_index) for e in bundle.dev_events for s in e.samples}
    if fit_pairs & valid_pairs:
        problems.append("init_fit 与 init_valid 重叠")
    if fit_pairs & dev_pairs:
        problems.append("init_fit 与 dev_stream 重叠")
    if valid_pairs & dev_pairs:
        problems.append("init_valid 与 dev_stream 重叠")
    # 需要本轮不可见的角色单位（门控/终测）从未被装载进训练/验证/流
    reserved_units = set(roles["candidate_gate"].get("unit_ids") or []) | set(
        roles["locked_final"].get("unit_ids") or [])
    touched_units = {s.unit_id for s in bundle.init_fit + bundle.init_valid}
    touched_units |= {s.unit_id for e in bundle.dev_events for s in e.samples}
    if touched_units & reserved_units:
        problems.append("门控/锁定终测单位进入了本轮数据: {}".format(sorted(touched_units & reserved_units)))
    labels_seen = set()
    for sample in bundle.init_fit:
        labels_seen.add(sample.label)
    missing = [label for label in LABELS if label not in labels_seen]
    if missing:
        problems.append("init_fit 缺少类别标签: {}".format(missing))
    for sample in bundle.init_fit:
        if len(sample.features) != FEATURE_COUNT:
            problems.append("特征维数不等于128: {}".format(sample.sample_id))
            break
    return {
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "expected_rows": expected,
        "actual_rows": actual,
        "role_counts": bundle.role_counts(),
        "holdout_by_unit": bundle.holdout_by_unit,
        "holdout_labels_by_unit": bundle.holdout_labels_by_unit,
        "holedout_total": sum(bundle.holdout_by_unit.values()),
        "init_fit_units": sorted(init_units),
        "init_valid_units": sorted(roles["init_valid"]["unit_ids"]),
        "dev_units": sorted(roles["dev_stream"]["unit_ids"]),
        "reserved_units_not_touched": sorted(reserved_units),
        "init_fit_class_counts": _class_counts(bundle.init_fit),
        "label_set_init_fit": sorted({s.label for s in bundle.init_fit}),
    }


def _class_counts(samples: Iterable[Sample]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for sample in samples:
        key = str(sample.label)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: int(kv[0])))


def summarize_dataset(bundle: GasSplitBundle) -> Dict[str, Any]:
    return {
        "role_counts": bundle.role_counts(),
        "dev_events": [
            {"event_id": e.event_id, "unit_id": e.unit_id, "order": e.order,
             "rows": len(e.samples), "class_counts": _class_counts(e.samples)}
            for e in bundle.dev_events
        ],
        "init_fit_class_counts": _class_counts(bundle.init_fit),
        "init_valid_class_counts": _class_counts(bundle.init_valid),
        "old_domain_class_counts": _class_counts(bundle.old_domain_audit),
        "dev_class_counts": _class_counts([s for e in bundle.dev_events for s in e.samples]),
        "holdout_by_unit": bundle.holdout_by_unit,
        "holdout_labels_by_unit": bundle.holdout_labels_by_unit,
    }
