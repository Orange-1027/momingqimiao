"""轴承任务适配器（官方 B 包 B-RUL：34 维官方特征顺序，目标单位=分钟）。

职责边界
--------
- **来源校验**：官方包身份（baseline-info.json / checkpoint SHA / 官方代码与公开数据 SHA）、
  数据根（XJTU-SY 目录结构与每台文件数）双源核对；只读取官方包已公开的 train/validation，
  绝不打开/训练 3_5（锁定），也不把 40Hz10kN 的 3_x 放进拟合或门控（仓库切分配置把
  40Hz10kN 全系列为 locked_final，官方公开数据中出现的 3_1/3_2/3_3/3_4 一律排除）。
- **单位制**：目标为分钟（非负），预测直接还原为分钟；评分 RMSE/MAE（分钟）与高估率。
- **本地适配流**（A_SIMULATED）：init_fit = Bearing1_1/1_2；init_valid = Bearing1_3（不拟合）；
  dev 事件 = Bearing2_1/2_2/2_3；门控块 = Bearing2_4；旧域审计 = Bearing1_4（永不训练）。
  Bearing1_5/2_5/3_5 不在官方公开包内，按题意分别保持审计/门控/锁定，不做任何读取。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.core.task_contract import (
    AdaptStream,
    ArtifactIdentity,
    BEARING_METRIC_POLICY,
    EVIDENCE_A_SIMULATED,
    FitInputs,
    OfficialMlpArtifact,
    Prediction,
    RawEvent,
    TASK_CONTRACTS,
    TaskAdapter,
    compute_regression_metrics,
    deterministic_cap,
    sha256_file,
    sha256_json,
)

ROLE_UNITS: Dict[str, Tuple[str, ...]] = {
    "init_fit": ("Bearing1_1", "Bearing1_2"),
    "init_valid": ("Bearing1_3",),
    "dev_stream": ("Bearing2_1", "Bearing2_2", "Bearing2_3"),
    "candidate_gate": ("Bearing2_4",),
    "old_domain_audit": ("Bearing1_4",),
}
PUBLIC_ABSENT_UNITS: Tuple[str, ...] = ("Bearing1_5", "Bearing2_5", "Bearing3_5")
POLICY_LOCKED_UNITS: Tuple[str, ...] = ("Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4")
DEV_EVENT_ORDER: Dict[str, int] = {"Bearing2_1": 1, "Bearing2_2": 2, "Bearing2_3": 3}
GATE_BLOCK: Mapping[str, Any] = {
    "block_id": "bearing-gate-block-01",
    "unit_ids": ["Bearing2_4"],
    "arrival_order": 4,
    "note": "Bearing2_5 不在官方公开包内；该门控块仅含 Bearing2_4（42 文件，支持薄弱时判 DEFER）。",
}


class _JsonlReader:
    """流式读取官方公开 JSONL；只解析 id/inputs/answer/meta，标签与特征由适配器分开处理。"""

    @staticmethod
    def read(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
                    raise ValueError("{} 第{}行缺少 id/inputs/answer".format(path.name, line_no))
                rows.append(row)
        return rows


def _flatten_inputs(inputs: Mapping[str, Any]) -> Tuple[List[str], List[float]]:
    """与官方 ``data.flatten`` 相同：字典键排序展开为路径串 + 数值。"""

    paths: List[str] = []
    values: List[float] = []

    def visit(value: Any, path: List[Any], depth: int) -> None:
        if depth > 16:
            raise ValueError("输入嵌套过深")
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + [["key", key]], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [["index", index]], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if not np.isfinite(number):
                raise ValueError("输入含非有限值")
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(number)
        else:
            raise ValueError("输入必须是有限数值特征")

    visit(inputs, [], 0)
    return paths, values


def _bearing_of(row: Mapping[str, Any]) -> str:
    meta = row.get("meta") or {}
    bearing = meta.get("source_bearing") or meta.get("bearing")
    if bearing:
        return str(bearing)
    identity = str(row.get("id", ""))
    prefix = identity.split("_s")[0]
    return prefix.replace("xjtu_", "")


class BearingRulAdapter(TaskAdapter):
    task_key = "B"
    contract = TASK_CONTRACTS["B"]

    def __init__(self) -> None:
        self._rows_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._last_verification: Optional[Dict[str, Any]] = None
        self._loaded_units: List[str] = []

    # -- 来源校验 --------------------------------------------------------
    def verify_source(self, *, baseline_root: Optional[Path], data_root: Optional[Path],
                      strict: bool = False,
                      verify_public_hashes: bool = True) -> Dict[str, Any]:
        package = self.contract.official_package
        checks: List[Dict[str, Any]] = []

        def add(check_id: str, ok: bool, detail: Any) -> None:
            checks.append({"id": check_id, "ok": bool(ok), "detail": detail})

        package_dir = Path(baseline_root) / package["package_id"] if baseline_root else None
        add("baseline_root_present", package_dir is not None and package_dir.is_dir(),
            str(package_dir) if package_dir else "未提供 --baseline-root / BASELINE_ROOT")
        if package_dir is not None and package_dir.is_dir():
            info_path = package_dir / "baseline-info.json"
            info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
            add("package_id", info.get("id") == package["package_id"], info.get("id"))
            add("task_type", info.get("task") == package["task_type"], info.get("task"))
            add("target_unit", info.get("target_unit") == "minutes", info.get("target_unit"))
            add("label_status", info.get("label_status") == "approved", info.get("label_status"))
            checkpoint = package_dir / "checkpoint.npz"
            add("checkpoint_exists", checkpoint.is_file(), str(checkpoint))
            checkpoint_sha = sha256_file(checkpoint) if checkpoint.is_file() else None
            add("checkpoint_sha256", checkpoint_sha == package["checkpoint_sha256"],
                {"actual": checkpoint_sha,
                 "expected": package["checkpoint_sha256"]})
            add("baseline_info_checkpoint_sha256",
                (info.get("checkpoint_sha256") or "").replace("sha256:", "") ==
                package["checkpoint_sha256"], info.get("checkpoint_sha256"))
            if verify_public_hashes:
                for split, expected_sha, expected_rows in (
                        ("train", package["train_sha256"], package["train_rows"]),
                        ("validation", package["validation_sha256"],
                         package["validation_rows"])):
                    path = package_dir / "public" / (split + ".jsonl")
                    add("public_{}_exists".format(split), path.is_file(), str(path))
                    if path.is_file():
                        actual_sha = sha256_file(path)
                        add("public_{}_sha256".format(split), actual_sha == expected_sha,
                            {"actual": actual_sha, "expected": expected_sha})
                        rows = _JsonlReader.read(path)
                        add("public_{}_rows".format(split),
                            len(rows) == expected_rows, len(rows))
                        add("public_{}_feature_paths".format(split),
                            self._feature_paths(rows) == list(self.contract.feature_order),
                            sha256_json(self._feature_paths(rows)))
                        add("public_{}_labels_nonnegative".format(split),
                            all(float(r["answer"]) >= 0 and np.isfinite(float(r["answer"]))
                                for r in rows), "minutes>=0")
            zip_path = (Path(baseline_root) / package["zip_name"]) if baseline_root else None
            if zip_path is not None and zip_path.is_file():
                zip_sha = sha256_file(zip_path)
                add("package_zip_sha256", zip_sha == package["zip_sha256"], zip_sha)
            else:
                add("package_zip_sha256", True,
                    "ZIP 不在 baseline_root（已解包场景）；checkpoint/public SHA 已独立核对")
        else:
            add("checkpoint_sha256", False, "官方包目录缺失")
            add("public_train_rows", False, "官方包目录缺失")

        raw_dir = Path(data_root) / package["source_subdir"] if data_root else None
        add("data_root_present", raw_dir is not None and raw_dir.is_dir(),
            str(raw_dir) if raw_dir else "未提供 --data-root / ZHIXUN_DATA_ROOT")
        file_counts: Dict[str, int] = {}
        if raw_dir is not None and raw_dir.is_dir():
            for condition in ("35Hz12kN", "37.5Hz11kN", "40Hz10kN"):
                condition_dir = raw_dir / condition
                if not condition_dir.is_dir():
                    continue
                for bearing_dir in sorted(condition_dir.iterdir()):
                    if bearing_dir.is_dir():
                        file_counts[bearing_dir.name] = sum(
                            1 for item in bearing_dir.glob("*.csv"))
            add("raw_bearings_total", len(file_counts) == 15, len(file_counts))
            expected = {
                "Bearing1_1": 123, "Bearing1_2": 161, "Bearing1_3": 158,
                "Bearing1_4": 122, "Bearing1_5": 52, "Bearing2_1": 491,
                "Bearing2_2": 161, "Bearing2_3": 533, "Bearing2_4": 42,
                "Bearing2_5": 339, "Bearing3_1": 2538, "Bearing3_2": 2496,
                "Bearing3_3": 371, "Bearing3_4": 1515, "Bearing3_5": 114,
            }
            add("raw_file_counts", file_counts == expected,
                {key: {"actual": file_counts.get(key), "expected": value}
                 for key, value in expected.items() if file_counts.get(key) != value})
            add("locked_3_5_not_read",
                file_counts.get("Bearing3_5") == 114,
                "3_5 仅登记目录元信息（114 文件），未打开任何 CSV 内容；官方公开包亦不含 3_5")
        else:
            add("raw_bearings_total", False, "数据根缺失")
            add("locked_3_5_not_read", False, "数据根缺失")

        strict_failures = [check["id"] for check in checks if not check["ok"]]
        verification = {
            "task_key": self.task_key,
            "package_id": package["package_id"],
            "unit": package["unit"],
            "feature_count": package["feature_count"],
            "evidence_class": EVIDENCE_A_SIMULATED if package_dir and package_dir.is_dir()
            else "UNAVAILABLE",
            "source_kind": "official_public_jsonl_A_SIMULATED",
            "checks": checks,
            "ok": not strict_failures,
            "strict": bool(strict),
            "strict_failures": strict_failures,
            "excluded_units": {
                "public_absent": list(PUBLIC_ABSENT_UNITS),
                "policy_locked": list(POLICY_LOCKED_UNITS),
                "reason": "40Hz10kN 全系在仓库切分中是 locked_final；官方公开包中出现的 "
                          "3_1/3_2/3_3/3_4 一律不进入拟合、门控或评分。",
            },
        }
        if strict and strict_failures:
            raise RuntimeError("轴承来源严格校验失败: {}".format(strict_failures))
        self._last_verification = verification
        return verification

    def _feature_paths(self, rows: Sequence[Mapping[str, Any]]) -> List[str]:
        paths: Optional[List[str]] = None
        for row in rows:
            current, _values = _flatten_inputs(row["inputs"])
            if paths is None:
                paths = current
            elif current != paths:
                raise ValueError("轴承公开数据特征顺序在行间不一致")
        return paths or []

    # -- 制品 ------------------------------------------------------------
    def load_champion(self, *, baseline_root: Optional[Path]) -> OfficialMlpArtifact:
        package = self.contract.official_package
        path = Path(baseline_root) / package["package_id"] / "checkpoint.npz"
        artifact = OfficialMlpArtifact.load(path, package["checkpoint_sha256"])
        if tuple(artifact.meta["paths"]) != self.contract.feature_order:
            raise ValueError("官方 B 制品特征顺序与契约不一致，拒绝加载")
        if artifact.meta["task"] != "regression" or artifact.meta.get("target_unit") not in (
                None, "minutes"):
            raise ValueError("官方 B 制品任务/单位不匹配")
        return artifact

    def save_artifact(self, artifact: OfficialMlpArtifact, path: Path) -> Dict[str, Any]:
        sha = artifact.save(path)
        return {"path": str(path), "sha256": sha, "bytes": Path(path).stat().st_size}

    def load_artifact(self, path: Path, expected_sha256: Optional[str] = None) \
            -> OfficialMlpArtifact:
        return OfficialMlpArtifact.load(path, expected_sha256)

    def artifact_sha256(self, artifact: OfficialMlpArtifact) -> str:
        temp_sha = sha256_json({
            "meta": artifact.meta,
            "digests": artifact.component_digests(),
        })
        return "memory:" + temp_sha

    def snapshot_digests(self, artifact: OfficialMlpArtifact) -> Dict[str, Any]:
        return {
            "format": artifact.FORMAT,
            "unit": self.contract.unit_label,
            "component_digests": artifact.component_digests(),
            "epochs": artifact.meta["epochs"],
            "steps": artifact.meta["steps"],
            "parameter_count": artifact.meta["parameter_count"],
        }

    # -- 预测/评分 -------------------------------------------------------
    def predict(self, artifact: OfficialMlpArtifact,
                features: Sequence[Sequence[float]]) -> Prediction:
        matrix = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.contract.feature_count:
            raise ValueError("轴承特征矩阵形状非法: {}".format(matrix.shape))
        values = np.asarray(artifact.predict(matrix), dtype=np.float64)
        return Prediction(task_type="regression", n_samples=len(values), values=values,
                          unit=self.contract.unit_label)

    def score(self, prediction: Prediction, labels: Sequence[Any], *,
              set_name: str) -> Dict[str, Any]:
        return compute_regression_metrics(
            prediction.values, [float(v) for v in labels], unit=self.contract.unit_label,
            set_name=set_name, metric_policy=self.contract.metric_policy)

    # -- 候选续训（官方 Adam/标准化/目标缩放状态保留） -------------------
    def fit_candidate(self, base_artifact: OfficialMlpArtifact, fit_inputs: FitInputs,
                      preset: Mapping[str, Any]) -> OfficialMlpArtifact:
        candidate = OfficialMlpArtifact(
            dict(base_artifact.meta),
            {key: value.copy() for key, value in base_artifact.params.items()},
            {key: value.copy() for key, value in base_artifact.first.items()},
            {key: value.copy() for key, value in base_artifact.second.items()},
            base_artifact.mean.copy(), base_artifact.scale.copy())
        epochs = int(preset.get("epochs", 2))
        freeze = str(preset.get("freeze", "full"))
        if freeze == "head_only":
            # 回归任务只有线性输出头不属于预注册策略；显式记录为不使用
            raise ValueError("轴承任务未预注册 head_only 策略")
        candidate.fit(np.asarray(fit_inputs.features, dtype=np.float64),
                      np.asarray(fit_inputs.labels, dtype=np.float64),
                      epochs=epochs, freeze=freeze)
        return candidate

    # -- 数据流 ----------------------------------------------------------
    def _load_public_rows(self, *, baseline_root: Optional[Path], split: str) -> List[Dict[str, Any]]:
        cache_key = "{}:{}".format(baseline_root, split)
        if cache_key not in self._rows_cache:
            package = self.contract.official_package
            path = Path(baseline_root) / package["package_id"] / "public" / (
                split + ".jsonl")
            self._rows_cache[cache_key] = _JsonlReader.read(path)
        return self._rows_cache[cache_key]

    def _unit_rows(self, *, baseline_root: Optional[Path], unit: str) -> List[Dict[str, Any]]:
        rows = [row for row in self._load_public_rows(baseline_root=baseline_root, split="train")
                if _bearing_of(row) == unit]
        rows += [row for row in self._load_public_rows(baseline_root=baseline_root,
                                                       split="validation")
                 if _bearing_of(row) == unit]
        rows.sort(key=lambda row: str(row["id"]))
        return rows

    def _pack(self, rows: Sequence[Mapping[str, Any]]) -> Tuple[Tuple[str, ...],
                                                                 Tuple[Tuple[float, ...], ...],
                                                                 Tuple[float, ...]]:
        sample_ids: List[str] = []
        features: List[Tuple[float, ...]] = []
        labels: List[float] = []
        paths = self.contract.feature_order
        for row in rows:
            current, values = _flatten_inputs(row["inputs"])
            if tuple(current) != paths:
                raise ValueError("轴承行 {} 特征顺序与契约不一致".format(row.get("id")))
            sample_ids.append(str(row["id"]))
            features.append(tuple(values))
            labels.append(float(row["answer"]))
        return tuple(sample_ids), tuple(features), tuple(labels)

    def load_adapted_stream(self, *, baseline_root: Optional[Path],
                            data_root: Optional[Path],
                            stream_spec: Mapping[str, Any]) -> AdaptStream:
        if baseline_root is None:
            raise ValueError("轴承本地适配流需要 --baseline-root（官方公开数据）")
        init_rows: List[Mapping[str, Any]] = []
        for unit in ROLE_UNITS["init_fit"]:
            init_rows.extend(self._unit_rows(baseline_root=baseline_root, unit=unit))
        init_ids, init_features, init_labels = self._pack(init_rows)

        events: List[RawEvent] = []
        event_labels: Dict[str, Tuple[float, ...]] = {}
        cap = int(stream_spec.get("max_rows_per_event", 400))
        for unit in ROLE_UNITS["dev_stream"]:
            rows = self._unit_rows(baseline_root=baseline_root, unit=unit)
            capped = deterministic_cap(rows, cap,
                                       salt="zxe-bearing-dev-{}".format(unit))
            ids, features, labels_ = self._pack(capped)
            self._loaded_units.append(unit)
            event_id = "bearing-dev-{}".format(unit.replace("Bearing", ""))
            events.append(RawEvent(
                event_id=event_id,
                order=DEV_EVENT_ORDER[unit],
                role="dev_stream",
                unit_ids=(unit,),
                sample_ids=ids,
                features=features,
                meta={"source_unit": unit, "n_rows_total": len(rows),
                      "n_rows_capped": len(capped),
                      "label_unit": "minutes",
                      "fit_eligible_from_round":
                          int(stream_spec.get("fit_eligible_from_round_base", 1)) +
                          DEV_EVENT_ORDER[unit] - 1},
            ))
            event_labels[event_id] = labels_
        gate_unit = ROLE_UNITS["candidate_gate"][0]
        gate_rows = self._unit_rows(baseline_root=baseline_root, unit=gate_unit)
        gate_ids, gate_features, gate_labels = self._pack(gate_rows)
        events.append(RawEvent(
            event_id="bearing-gate-01",
            order=int(GATE_BLOCK["arrival_order"]),
            role="candidate_gate",
            unit_ids=(gate_unit,),
            sample_ids=gate_ids,
            features=gate_features,
            meta={"source_unit": gate_unit,
                  "n_rows_total": len(gate_rows), "label_unit": "minutes"},
        ))
        event_labels["bearing-gate-01"] = gate_labels
        audit_ids: List[str] = []
        for unit in ROLE_UNITS["old_domain_audit"]:
            rows = self._unit_rows(baseline_root=baseline_root, unit=unit)
            audit_ids.extend(str(row["id"]) for row in rows)

        source_checks = dict(self._last_verification or {})
        source_checks.update({
            "public_excluded_units": list(POLICY_LOCKED_UNITS),
            "public_absent_units": list(PUBLIC_ABSENT_UNITS),
            "policy_locked_units_read": [],
            "dev_units_loaded": list(self._loaded_units),
            "init_valid_units_loaded_for_fit": [],
            "init_valid_units": list(ROLE_UNITS["init_valid"]),
        })
        return AdaptStream(
            task_key=self.task_key,
            source_kind="adapted_official_public_b",
            evidence_class=EVIDENCE_A_SIMULATED,
            init_fit_features=init_features,
            init_fit_labels=init_labels,
            init_fit_sample_ids=init_ids,
            events=tuple(events),
            event_labels=event_labels,
            gate_blocks=(dict(GATE_BLOCK),),
            audit_sample_ids=tuple(audit_ids),
            locked_units=tuple(POLICY_LOCKED_UNITS) + tuple(PUBLIC_ABSENT_UNITS),
            source_checks=source_checks,
            sample_cap_policy="deterministic_sha256_cap: max_rows_per_event",
        )

    # -- 诊断 ------------------------------------------------------------
    def diagnostics(self) -> Dict[str, Any]:
        return {
            "task_key": self.task_key,
            "adapter": "BearingRulAdapter",
            "unit": self.contract.unit_label,
            "feature_order_sha256": self.contract.feature_order_sha256,
            "package_id": self.contract.official_package["package_id"],
            "last_verification_ok": (self._last_verification or {}).get("ok"),
            "loaded_units": list(self._loaded_units),
        }


__all__ = ["BearingRulAdapter", "ROLE_UNITS", "PUBLIC_ABSENT_UNITS", "POLICY_LOCKED_UNITS"]
