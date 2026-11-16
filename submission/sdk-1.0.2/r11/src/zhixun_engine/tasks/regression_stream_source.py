"""轴承（B）/ 发动机（C）两阶段 live 事件源。

实现 ``zhixun_engine.harness.data_source`` 的 ``EventSource`` 语义：

    list_events()            启动只读事件清单，不打开任何数据文件内容（startup=0）
    begin_event(event_id)    只解析当前事件特征（parsed_label=False）
    read_feedback(...)       封存核验通过后才解析/释放标签（parsed_label=True）
    enter_recovery()         恢复模式，此后读取记 recovery 阶段
    load_init_fit()          只装载授权 init_fit（标签可用于拟合，审计留痕）
    audit()/close()          三阶段文件访问审计

数据角色（冻结）：
- 轴承：dev=2_1/2_2/2_3；gate=2_4（官方 public validation）/2_5（原始重建，等价已验收）；
  init_fit=1_1/1_2；init_valid=1_3；审计=1_5；锁定=3_5（只 stat，不打开内容）。
- 发动机：dev=FD002/FD004 各 6 个整机批（rul.json 12 事件）；gate=FD003 86-100；
  审计=FD001 86-100；init_fit=FD001 1-60；init_valid=FD001 61-80；
  test_/RUL_ 文件锁定（只登记存在性，不打开内容）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.core.task_contract import sha256_bytes, sha256_json
from zhixun_engine.harness import data_source as ds_mod
from zhixun_engine.harness.data_source import (
    EventSourceError,
    FeedbackAccessDenied,
    FileAccessAudit,
)

BEARING_PACKAGE_ID = "cpu-b-rul-20261110-v1"
ENGINE_PACKAGE_ID = "cpu-c-guide-20261110-v1"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def flatten_feature_paths(inputs: Mapping[str, Any],
                          feature_paths: Sequence[str]) -> List[float]:
    """按官方 feature_paths（JSON 路径字符串）展开 inputs 为特征向量。"""

    vector: List[float] = []
    for spec in feature_paths:
        path = json.loads(spec)
        node: Any = inputs
        for key, value in path:
            if key == "key":
                node = node[value]
            elif key == "index":
                node = node[int(value)]
            else:
                raise ValueError("未知官方路径段: {}={}".format(key, value))
        vector.append(float(node))
    return vector


class _BaseLiveSource:
    kind = "base_live"
    hidden_units: Tuple[str, ...] = ()

    def __init__(self, *, baseline_root: Any, data_root: Any) -> None:
        self.baseline_root = Path(baseline_root) if baseline_root else Path(
            os.environ.get("BASELINE_ROOT", ""))
        self.data_root = Path(data_root) if data_root else Path(
            os.environ.get("ZHIXUN_DATA_ROOT", ""))
        if not str(self.baseline_root):
            raise ValueError("{} 需要 --baseline-root / BASELINE_ROOT".format(
                type(self).__name__))
        if not str(self.data_root):
            raise ValueError("{} 需要 --data-root / ZHIXUN_DATA_ROOT".format(
                type(self).__name__))
        self.audit_log = FileAccessAudit()
        self._recovery_mode = False
        self._payloads: Dict[str, Dict[str, Any]] = {}

    # -- 审计 ----------------------------------------------------------
    def enter_recovery(self) -> None:
        self._recovery_mode = True

    def _phase(self) -> str:
        return "recovery" if self._recovery_mode else "load"

    def audit(self) -> Dict[str, Any]:
        return self.audit_log.to_json(extra={
            "source_kind": self.kind,
            "recovery_mode": self._recovery_mode,
            "locked_units": list(self.locked_units()),
        })

    def close(self) -> Dict[str, Any]:
        return {"audit": self.audit()}

    def feedback_availability(self, event_id: str,
                              dev_arrivals: int = 0) -> str:
        return "AVAILABLE"

    # -- 公共工具 ------------------------------------------------------
    def _mark(self, *, unit_id: str, operation: str, opened: bool,
              parsed_label: bool = False, file_sha256: Optional[str] = None,
              path: Optional[str] = None) -> None:
        self.audit_log.mark(unit_id=unit_id, operation=operation,
                            opened=opened, parsed_label=parsed_label,
                            file_sha256=file_sha256, path=path)

    def _read_text_with_sha(self, path: Path) -> Tuple[str, str]:
        raw = Path(path).read_bytes()
        return raw.decode("utf-8", errors="replace"), sha256_bytes(raw)


# ---------------------------------------------------------------------------
# 轴承
# ---------------------------------------------------------------------------

BEARING_DEV = (
    ("bearing-dev-01", "Bearing2_1", 1, "bearing.37.5Hz11kN.Bearing2_1"),
    ("bearing-dev-02", "Bearing2_2", 2, "bearing.37.5Hz11kN.Bearing2_2"),
    ("bearing-dev-03", "Bearing2_3", 3, "bearing.37.5Hz11kN.Bearing2_3"),
)
BEARING_GATE = (
    ("bearing-gate-01", "Bearing2_4", 4, "bearing.37.5Hz11kN.Bearing2_4",
     "validation_jsonl"),
    ("bearing-gate-02", "Bearing2_5", 5, "bearing.37.5Hz11kN.Bearing2_5",
     "raw_gate"),
)
BEARING_INIT_FIT = ("Bearing1_1", "Bearing1_2")
BEARING_INIT_VALID = ("Bearing1_3",)
BEARING_AUDIT = ("Bearing1_5",)
BEARING_LOCKED = ("Bearing3_5",)


class BearingLiveSource(_BaseLiveSource):
    kind = "bearing_two_phase"

    def __init__(self, *, baseline_root: Any, data_root: Any) -> None:
        super().__init__(baseline_root=baseline_root, data_root=data_root)
        pkg = self.baseline_root / BEARING_PACKAGE_ID
        self.package_dir = pkg if pkg.is_dir() else self.baseline_root
        self._facts: Optional[Dict[str, Any]] = None
        self._root_key = BEARING_PACKAGE_ID

    # -- 官方事实（懒加载） --------------------------------------------
    def facts(self) -> Dict[str, Any]:
        if self._facts is None:
            from zhixun_engine.tasks.bearing import training as bt

            bundle = bt.verify_bearing_package(
                zip_dir=self.baseline_root, baseline_root=self.package_dir)
            self._facts = bundle["facts"]
        return self._facts

    def _jsonl_path(self, split: str) -> Path:
        return Path(self.facts()[split]["path"])

    def _flatten(self, inputs: Mapping[str, Any]) -> List[float]:
        return flatten_feature_paths(inputs, self.facts()["feature_paths"])

    def locked_units(self) -> Tuple[str, ...]:
        return BEARING_LOCKED

    # -- 清单/事件 -----------------------------------------------------
    def list_events(self) -> List[Dict[str, Any]]:
        with self.audit_log.use_phase("startup"):
            self._mark(unit_id="__manifest__", operation="list_events",
                       opened=False)
        events: List[Dict[str, Any]] = []
        for event_id, bearing, order, unit_id in BEARING_DEV:
            events.append({"event_id": event_id, "unit_id": unit_id,
                           "arrival_order": order, "role": "dev_stream",
                           "meta": {"bearing": bearing}})
        for event_id, bearing, order, unit_id, source in BEARING_GATE:
            events.append({"event_id": event_id, "unit_id": unit_id,
                           "arrival_order": order, "role": "candidate_gate",
                           "meta": {"bearing": bearing, "source": source}})
        return events

    def _event_spec(self, event_id: str) -> Mapping[str, Any]:
        for event in self.list_events_unmarked():
            if event["event_id"] == event_id:
                return event
        raise EventSourceError("UNKNOWN_EVENT", "未知事件 {}".format(event_id))

    def list_events_unmarked(self) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        for event_id, bearing, order, unit_id in BEARING_DEV:
            events.append({"event_id": event_id, "unit_id": unit_id,
                           "arrival_order": order, "role": "dev_stream",
                           "meta": {"bearing": bearing,
                                    "split": "train"}})
        for event_id, bearing, order, unit_id, source in BEARING_GATE:
            events.append({"event_id": event_id, "unit_id": unit_id,
                           "arrival_order": order, "role": "candidate_gate",
                           "meta": {"bearing": bearing, "source": source}})
        return events

    def _read_public_unit(self, split: str, bearing: str,
                          with_labels: bool) -> Dict[str, Any]:
        path = self._jsonl_path(split)
        text, file_sha = self._read_text_with_sha(path)
        sample_ids: List[str] = []
        features: List[List[float]] = []
        labels: List[float] = []
        snapshots: List[int] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("meta") or {}
            if str(meta.get("bearing")) != bearing:
                continue
            sample_ids.append(str(row["id"]))
            features.append(self._flatten(row["inputs"]))
            snapshots.append(int(meta["snapshot"]))
            if with_labels:
                labels.append(float(row["answer"]))
        if not sample_ids:
            raise EventSourceError(
                "UNIT_NOT_FOUND",
                "{} 中找不到轴承 {}".format(path.name, bearing))
        return {"sample_ids": sample_ids, "features": features,
                "labels": labels, "snapshots": snapshots,
                "file_sha256": file_sha, "path": str(path)}

    def _read_raw_gate(self, bearing: str) -> Dict[str, Any]:
        from zhixun_engine.tasks.bearing import training as bt

        role_spec = bt.RAW_DEVICE_ROLES[bearing]
        built = bt.build_raw_device_records(
            data_root=self.data_root, bearing=bearing, role_spec=role_spec)
        records = built["records"]
        snapshot_count = int(built["snapshots"])
        sample_ids = [str(row["id"]) for row in records]
        features = [self._flatten(row["inputs"]) for row in records]
        snapshots = [int(row["meta"]["snapshot"]) for row in records]
        # 原始目录合同摘要（避免逐文件重复读 300MB；设备级身份 = 文件名+大小+采样参数）
        condition = str(built.get("condition") or "")
        digest_payload = {
            "bearing": bearing, "condition": condition,
            "snapshots": snapshot_count,
            "label_definition": built.get("label_definition"),
            "source": "raw_csv_reconstructed",
        }
        file_sha = sha256_json(digest_payload)
        return {"sample_ids": sample_ids, "features": features,
                "snapshots": snapshots, "snapshot_count": snapshot_count,
                "file_sha256": file_sha,
                "path": str(self.data_root / "XJTU-SY_Bearing_Datasets"
                            / condition / bearing)}

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        event = self._event_spec(event_id)
        bearing = str(event["meta"]["bearing"])
        if bearing in self.locked_units():
            raise EventSourceError("LOCKED_UNIT_FORBIDDEN",
                                   "锁定轴承禁止读取: {}".format(bearing))
        phase = self._phase()
        with self.audit_log.use_phase(phase):
            if event["role"] == "candidate_gate" and \
                    event["meta"].get("source") == "raw_gate":
                data = self._read_raw_gate(bearing)
                self._mark(unit_id=event["unit_id"],
                           operation="open_raw_features_only", opened=True,
                           parsed_label=False, file_sha256=data["file_sha256"],
                           path=data["path"])
            else:
                split = "validation" if event["role"] == "candidate_gate" \
                    else "train"
                data = self._read_public_unit(split, bearing, with_labels=False)
                self._mark(unit_id=event["unit_id"],
                           operation="open_features_only", opened=True,
                           parsed_label=False, file_sha256=data["file_sha256"],
                           path=data["path"])
            payload = {
                "event_id": event_id,
                "unit_id": event["unit_id"],
                "arrival_order": int(event["arrival_order"]),
                "role": event["role"],
                "bearing": bearing,
                "sample_ids": tuple(data["sample_ids"]),
                "features": tuple(tuple(row) for row in data["features"]),
                "snapshots": tuple(data["snapshots"]),
                "snapshot_count": data.get("snapshot_count"),
                "file_sha256": data["file_sha256"],
                "path": data["path"],
                "phase": "features_only",
                "parsed_label": False,
                "recovery": self._recovery_mode,
                "n_samples": len(data["sample_ids"]),
                "fit_eligible_from_round": int(event["arrival_order"]),
            }
        self._payloads[event_id] = payload
        return dict(payload)

    def read_feedback(self, event_id: str,
                      seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._payloads.get(event_id)
        if payload is None:
            payload = self.begin_event(event_id)
        verify_payload = {"sample_ids": list(payload["sample_ids"]),
                          "features": [list(row) for row in
                                       payload["features"]]}
        verified = ds_mod._verify_seal(event_id, verify_payload, seal_record)
        bearing = str(payload["bearing"])
        phase = self._phase()
        if payload.get("snapshot_count"):
            # 原始重建门控设备：标签=总快照数-当前快照序（封存后派生，不读 answer）
            labels = [float(int(payload["snapshot_count"]) - int(snapshot))
                      for snapshot in payload["snapshots"]]
            file_sha = payload["file_sha256"]
            with self.audit_log.use_phase(phase):
                self._mark(unit_id=payload["unit_id"],
                           operation="derive_labels_after_seal",
                           opened=False, parsed_label=True,
                           file_sha256=file_sha, path=payload.get("path"))
        else:
            split = "validation" if payload["role"] == "candidate_gate" \
                else "train"
            data = self._read_public_unit(split, bearing, with_labels=True)
            if data["file_sha256"] != payload["file_sha256"]:
                raise FeedbackAccessDenied(
                    "SEAL_VERIFICATION_FAILED",
                    "标签读取时的文件摘要与特征读取不一致（文件在运行中被修改）")
            if list(data["sample_ids"]) != list(payload["sample_ids"]):
                raise FeedbackAccessDenied(
                    "LABEL_SAMPLE_MISMATCH", "标签样本集合与封存样本集合不一致")
            labels = [float(value) for value in data["labels"]]
            file_sha = data["file_sha256"]
            with self.audit_log.use_phase(phase):
                self._mark(unit_id=payload["unit_id"],
                           operation="open_labels_after_seal", opened=True,
                           parsed_label=True, file_sha256=file_sha,
                           path=data["path"])
        if len(labels) != len(payload["sample_ids"]):
            raise FeedbackAccessDenied(
                "LABEL_SAMPLE_MISMATCH", "标签样本数与封存样本数不一致")
        return {"kind": "LABELS", "labels": tuple(labels),
                "label_sha256": sha256_json(labels),
                "released_after_seal": True,
                "training_use": "allowed_after_round_rule",
                "feedback_mode": "normal", "seal": verified,
                "file_sha256": file_sha,
                "evidence_class": "A_SIMULATED",
                "label_provenance": "draft"}

    def load_init_fit(self) -> Dict[str, Any]:
        with self.audit_log.use_phase("load"):
            init_rows: List[Dict[str, Any]] = []
            unit_sha: Dict[str, str] = {}
            units: List[str] = []
            for bearing in BEARING_INIT_FIT:
                data = self._read_public_unit("train", bearing, with_labels=True)
                unit_sha[bearing] = data["file_sha256"]
                units.append("bearing.{}".format(bearing))
                for sample_id, features, label in zip(
                        data["sample_ids"], data["features"], data["labels"]):
                    init_rows.append({
                        "sample_id": sample_id,
                        "features": list(features),
                        "label": float(label),
                        "unit_id": "bearing.{}".format(bearing),
                        "group": bearing})
                self._mark(unit_id="bearing.{}".format(bearing),
                           operation="open_init_fit", opened=True,
                           parsed_label=True, file_sha256=data["file_sha256"],
                           path=data["path"])
            validation_rows: List[Dict[str, Any]] = []
            for bearing in BEARING_INIT_VALID:
                data = self._read_public_unit("train", bearing, with_labels=True)
                unit_sha[bearing] = data["file_sha256"]
                for sample_id, features, label in zip(
                        data["sample_ids"], data["features"], data["labels"]):
                    validation_rows.append({
                        "sample_id": sample_id,
                        "features": list(features),
                        "label": float(label),
                        "unit_id": "bearing.{}".format(bearing),
                        "group": bearing})
                self._mark(unit_id="bearing.{}".format(bearing),
                           operation="open_init_valid", opened=True,
                           parsed_label=True, file_sha256=data["file_sha256"],
                           path=data["path"])
            audit_rows: List[Dict[str, Any]] = []
            for bearing in BEARING_AUDIT:
                from zhixun_engine.tasks.bearing import training as bt

                built = bt.build_raw_device_records(
                    data_root=self.data_root, bearing=bearing,
                    role_spec=bt.RAW_DEVICE_ROLES[bearing])
                digest = sha256_json({"bearing": bearing,
                                      "snapshots": built["snapshots"]})
                for row in built["records"]:
                    audit_rows.append({
                        "sample_id": str(row["id"]),
                        "features": list(self._flatten(row["inputs"])),
                        "group": bearing})
                self._mark(unit_id="bearing.{}".format(bearing),
                           operation="open_old_domain_audit_features",
                           opened=True, parsed_label=False,
                           file_sha256=digest,
                           path=str(self.data_root / "XJTU-SY_Bearing_Datasets"
                                    / str(built.get("condition") or "")
                                    / bearing))
        return {"init_fit": init_rows, "validation": validation_rows,
                "old_domain_audit": audit_rows, "units": units,
                "unit_file_sha256": unit_sha,
                "n_samples": len(init_rows),
                "label_provenance": "draft",
                "note": "RUL_minutes = (last_snapshot_index - snapshot) * 1"}


# ---------------------------------------------------------------------------
# 发动机
# ---------------------------------------------------------------------------

ENGINE_DEV = (
    ("rul-dev-01", "FD002", 1, 43),
    ("rul-dev-02", "FD002", 44, 86),
    ("rul-dev-03", "FD002", 87, 129),
    ("rul-dev-04", "FD002", 130, 172),
    ("rul-dev-05", "FD002", 173, 215),
    ("rul-dev-06", "FD002", 216, 260),
    ("rul-dev-07", "FD004", 1, 42),
    ("rul-dev-08", "FD004", 43, 84),
    ("rul-dev-09", "FD004", 85, 126),
    ("rul-dev-10", "FD004", 127, 167),
    ("rul-dev-11", "FD004", 168, 208),
    ("rul-dev-12", "FD004", 209, 249),
)
ENGINE_GATE = ("rul-gate-01", "FD003", 86, 100, 13)
ENGINE_AUDIT = ("FD001", 86, 100)
ENGINE_INIT_FIT = ("FD001", 1, 60)
ENGINE_INIT_VALID = ("FD001", 61, 80)
ENGINE_LOCKED = ("test_FD001.txt", "test_FD002.txt", "test_FD003.txt",
                 "test_FD004.txt", "RUL_FD001.txt", "RUL_FD002.txt",
                 "RUL_FD003.txt", "RUL_FD004.txt")


class EngineLiveSource(_BaseLiveSource):
    kind = "engine_two_phase"

    def __init__(self, *, baseline_root: Any, data_root: Any) -> None:
        super().__init__(baseline_root=baseline_root, data_root=data_root)
        pkg = self.baseline_root / ENGINE_PACKAGE_ID
        self.package_dir = pkg if pkg.is_dir() else self.baseline_root
        self._facts: Optional[Dict[str, Any]] = None
        self._root_key = ENGINE_PACKAGE_ID

    def facts(self) -> Dict[str, Any]:
        if self._facts is None:
            from zhixun_engine.tasks.engine_rul import training as et

            bundle = et.verify_engine_package(
                zip_dir=self.baseline_root, baseline_root=self.package_dir)
            self._facts = bundle["facts"]
        return self._facts

    def _flatten(self, inputs: Mapping[str, Any]) -> List[float]:
        return flatten_feature_paths(inputs, self.facts()["feature_paths"])

    def locked_units(self) -> Tuple[str, ...]:
        return ENGINE_LOCKED

    def list_events_unmarked(self) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        for event_id, subset, first, last in ENGINE_DEV:
            events.append({
                "event_id": event_id,
                "unit_id": "{}:{}-{}".format(subset, first, last),
                "arrival_order": int(event_id.split("-")[-1]),
                "role": "dev_stream",
                "meta": {"subset": subset, "first_unit": first,
                         "last_unit": last}})
        event_id, subset, first, last, order = ENGINE_GATE
        events.append({"event_id": event_id,
                       "unit_id": "{}:{}-{}".format(subset, first, last),
                       "arrival_order": order, "role": "candidate_gate",
                       "meta": {"subset": subset, "first_unit": first,
                                "last_unit": last}})
        return events

    def list_events(self) -> List[Dict[str, Any]]:
        with self.audit_log.use_phase("startup"):
            self._mark(unit_id="__manifest__", operation="list_events",
                       opened=False)
        return self.list_events_unmarked()

    def _event_spec(self, event_id: str) -> Mapping[str, Any]:
        for event in self.list_events_unmarked():
            if event["event_id"] == event_id:
                return event
        raise EventSourceError("UNKNOWN_EVENT", "未知事件 {}".format(event_id))

    def _raw_train_path(self, subset: str) -> Path:
        path = self.data_root / "CMAPSSData" / "train_{}.txt".format(subset)
        if not path.is_file():
            raise EventSourceError("RAW_MISSING", "缺少 {}".format(path))
        return path

    def _canonical_order(self) -> List[int]:
        """官方 feature_paths 顺序对应的原始列索引（原始列=settings0..2+sensors0..20）。"""

        if getattr(self, "_canonical_index", None) is not None:
            return self._canonical_index
        order: List[int] = []
        for spec in self.facts()["feature_paths"]:
            path = json.loads(spec)
            first = path[0]
            if first[0] != "key":
                raise ValueError("官方路径首段必须是 key: {}".format(spec))
            index = int(path[1][1])
            if first[1] == "settings":
                order.append(index)
            elif first[1] == "sensors":
                order.append(3 + index)
            else:
                raise ValueError("未知官方输入键: {}".format(first[1]))
        self._canonical_index = order
        return order

    def _parse_units(self, subset: str,
                     units: Iterable[int]) -> Dict[str, Any]:
        """流式解析原始 train 文件：只保留目标整机的行；返回 (cycle, 规范序特征)。"""

        wanted = set(int(unit) for unit in units)
        order = self._canonical_order()
        path = self._raw_train_path(subset)
        raw = path.read_bytes()
        file_sha = sha256_bytes(raw)
        table: Dict[int, List[Tuple[int, List[float]]]] = {}
        for line in raw.decode("ascii", errors="replace").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 26:
                continue
            unit = int(parts[0])
            if unit not in wanted:
                continue
            cycle = int(parts[1])
            raw_features = [float(value) for value in parts[2:26]]
            features = [raw_features[index] for index in order]
            table.setdefault(unit, []).append((cycle, features))
        for unit in wanted:
            if unit not in table:
                raise EventSourceError(
                    "UNIT_NOT_FOUND", "{} 缺少整机 {}".format(subset, unit))
            table[unit].sort()
        return {"table": table, "file_sha256": file_sha, "path": str(path)}

    def _make_samples(self, subset: str, parsed: Mapping[str, Any],
                      with_labels: bool) -> Dict[str, Any]:
        sample_ids: List[str] = []
        features: List[List[float]] = []
        labels: List[float] = []
        groups: List[str] = []
        cycles: List[int] = []
        for unit in sorted(parsed["table"]):
            rows = parsed["table"][unit]
            last_cycle = len(rows)
            for cycle, vector in rows:
                sample_ids.append("{}_{}_u{:04d}_c{:05d}".format(
                    subset.lower(), "train", int(unit), int(cycle)))
                features.append(list(vector))
                cycles.append(int(cycle))
                groups.append("{}_u{}".format(subset, int(unit)))
                if with_labels:
                    labels.append(float(last_cycle - int(cycle)))
        return {"sample_ids": sample_ids, "features": features,
                "labels": labels, "groups": groups, "cycles": cycles,
                "file_sha256": parsed["file_sha256"], "path": parsed["path"]}

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        event = self._event_spec(event_id)
        subset = str(event["meta"]["subset"])
        first = int(event["meta"]["first_unit"])
        last = int(event["meta"]["last_unit"])
        phase = self._phase()
        with self.audit_log.use_phase(phase):
            parsed = self._parse_units(subset, range(first, last + 1))
            data = self._make_samples(subset, parsed, with_labels=False)
            self._mark(unit_id=event["unit_id"],
                       operation="open_features_only", opened=True,
                       parsed_label=False, file_sha256=data["file_sha256"],
                       path=data["path"])
        payload = {
            "event_id": event_id,
            "unit_id": event["unit_id"],
            "arrival_order": int(event["arrival_order"]),
            "role": event["role"],
            "subset": subset,
            "sample_ids": tuple(data["sample_ids"]),
            "features": tuple(tuple(row) for row in data["features"]),
            "groups": tuple(data["groups"]),
            "cycles": tuple(data["cycles"]),
            "file_sha256": data["file_sha256"],
            "path": data["path"],
            "phase": "features_only", "parsed_label": False,
            "recovery": self._recovery_mode,
            "n_samples": len(data["sample_ids"]),
            "fit_eligible_from_round": int(event["arrival_order"]),
        }
        self._payloads[event_id] = payload
        return dict(payload)

    def read_feedback(self, event_id: str,
                      seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._payloads.get(event_id)
        if payload is None:
            payload = self.begin_event(event_id)
        verify_payload = {"sample_ids": list(payload["sample_ids"]),
                          "features": [list(row) for row in
                                       payload["features"]]}
        verified = ds_mod._verify_seal(event_id, verify_payload, seal_record)
        # 标签 = 该整机轨迹末周期 - 当前周期；封存核验后才派生/释放
        labels: List[float] = []
        unit_last: Dict[str, int] = {}
        for group in payload["groups"]:
            unit_last[group] = unit_last.get(group, 0) + 1
        for group, cycle in zip(payload["groups"], payload["cycles"]):
            labels.append(float(unit_last[group] - int(cycle)))
        with self.audit_log.use_phase(self._phase()):
            self._mark(unit_id=payload["unit_id"],
                       operation="derive_labels_after_seal", opened=False,
                       parsed_label=True,
                       file_sha256=payload["file_sha256"],
                       path=payload.get("path"))
        return {"kind": "LABELS", "labels": tuple(labels),
                "label_sha256": sha256_json(labels),
                "released_after_seal": True,
                "training_use": "allowed_after_round_rule",
                "feedback_mode": "normal", "seal": verified,
                "file_sha256": payload["file_sha256"],
                "evidence_class": "A_SIMULATED"}

    def load_init_fit(self) -> Dict[str, Any]:
        with self.audit_log.use_phase("load"):
            subset, first, last = ENGINE_INIT_FIT
            parsed = self._parse_units(subset, range(first, last + 1))
            data = self._make_samples(subset, parsed, with_labels=True)
            init_rows = [{"sample_id": sample_id,
                          "features": list(features),
                          "label": float(label),
                          "unit_id": sample_id.split("_c")[0],
                          "group": group}
                         for sample_id, features, label, group in zip(
                             data["sample_ids"], data["features"],
                             data["labels"], data["groups"])]
            self._mark(unit_id="{}:{}-{}".format(subset, first, last),
                       operation="open_init_fit", opened=True,
                       parsed_label=True, file_sha256=data["file_sha256"],
                       path=data["path"])
            v_subset, v_first, v_last = ENGINE_INIT_VALID
            v_parsed = self._parse_units(v_subset, range(v_first, v_last + 1))
            v_data = self._make_samples(v_subset, v_parsed, with_labels=True)
            validation_rows = [{"sample_id": sample_id,
                                "features": list(features),
                                "label": float(label),
                                "unit_id": sample_id.split("_c")[0],
                                "group": group}
                               for sample_id, features, label, group in zip(
                                   v_data["sample_ids"], v_data["features"],
                                   v_data["labels"], v_data["groups"])]
            self._mark(unit_id="{}:{}-{}".format(v_subset, v_first, v_last),
                       operation="open_init_valid", opened=True,
                       parsed_label=True, file_sha256=v_data["file_sha256"],
                       path=v_data["path"])
            a_subset, a_first, a_last = ENGINE_AUDIT
            a_parsed = self._parse_units(a_subset, range(a_first, a_last + 1))
            a_data = self._make_samples(a_subset, a_parsed, with_labels=False)
            audit_rows = [{"sample_id": sample_id,
                           "features": list(features),
                           "group": group}
                          for sample_id, features, group in zip(
                              a_data["sample_ids"], a_data["features"],
                              a_data["groups"])]
            self._mark(unit_id="{}:{}-{}".format(a_subset, a_first, a_last),
                       operation="open_old_domain_audit_features",
                       opened=True, parsed_label=False,
                       file_sha256=a_data["file_sha256"],
                       path=a_data["path"])
        return {"init_fit": init_rows, "validation": validation_rows,
                "old_domain_audit": audit_rows,
                "units": ["{}:{}-{}".format(subset, first, last)],
                "unit_file_sha256": {subset: data["file_sha256"]},
                "n_samples": len(init_rows),
                "note": "RUL_cycles = last_cycle - cycle（完整 train 轨迹）"}
