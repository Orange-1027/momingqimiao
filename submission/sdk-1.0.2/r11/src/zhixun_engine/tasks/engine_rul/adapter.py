"""发动机任务适配器（官方 C 包：24 维官方特征顺序，目标单位=循环/cycles）。

职责边界
--------
- **来源校验**：官方包身份（baseline-info.json / checkpoint SHA / 官方代码与公开数据 SHA）与
  数据根（CMAPSSData/train_FD00x.txt 行数/整机数）双源核对；``test_FD00x.txt`` 与
  ``RUL_FD00x.txt`` 只做存在性/大小登记，绝不打开（锁定终测）。
- **特征顺序**：严格采用官方 ``flatten()`` 顺序——先 ``sensors[0..20]``（21 维）再
  ``settings[0..2]``（3 维），与官方 checkpoint metadata 的 ``paths`` 逐项比对；不做静默重排。
- **单位制**：训练轨迹标签 ``RUL_cycles = T - t``（末周期为 0），预测为非负循环数；
  评分 RMSE/MAE（cycles）、高估率与高估尾部，不移植 NASA 公开评分公式冒充官方规则。
- **模拟事件**：8 个按整机分组的批次事件（FD002 222–260 四批、FD004 212–249 四批，沿用
  D0-4 冻结模拟流的整机分组），门控块 = FD003 train 86–100，旧域审计 = FD001 train 81–100。
  单周期输入天然因果；本适配流不使用窗口化，窗口参数只登记不启用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.core.task_contract import (
    AdaptStream,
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

# 8 个按整机分组的模拟事件（沿用 D0-4 冻结模拟流 C 的整机分组）
SIMULATED_EVENTS: Tuple[Dict[str, Any], ...] = (
    {"event": "D1", "subset": "FD002", "split": "train", "first_unit": 222, "last_unit": 231},
    {"event": "D2", "subset": "FD002", "split": "train", "first_unit": 232, "last_unit": 241},
    {"event": "D3", "subset": "FD002", "split": "train", "first_unit": 242, "last_unit": 251},
    {"event": "D4", "subset": "FD002", "split": "train", "first_unit": 252, "last_unit": 260},
    {"event": "D5", "subset": "FD004", "split": "train", "first_unit": 212, "last_unit": 221},
    {"event": "D6", "subset": "FD004", "split": "train", "first_unit": 222, "last_unit": 231},
    {"event": "D7", "subset": "FD004", "split": "train", "first_unit": 232, "last_unit": 240},
    {"event": "D8", "subset": "FD004", "split": "train", "first_unit": 241, "last_unit": 249},
)
INIT_FIT_RANGE: Tuple[str, int, int] = ("FD001", 1, 60)
INIT_VALID_RANGE: Tuple[str, int, int] = ("FD001", 61, 80)
AUDIT_RANGE: Tuple[str, int, int] = ("FD001", 81, 100)
GATE_BLOCK: Mapping[str, Any] = {
    "block_id": "engine-gate-block-01",
    "subset": "FD003", "split": "train", "first_unit": 86, "last_unit": 100,
    "arrival_order": 5,
    "note": "FD003 train 86–100（D0-4 冻结模拟流的门控整机）；门控只比较、不拟合。",
}
EXPECTED_TRAIN_ROW_TOTALS = {"FD001": 20631, "FD002": 53759, "FD003": 24720, "FD004": 61249}
EXPECTED_TOTAL_TRAIN_ROWS = 160359


class CmapssReader:
    """读取 C-MAPSS 训练轨迹；单周期行输入，标签 RUL=T-t（因果、无未来周期）。"""

    COLUMNS = 26

    @classmethod
    def read_train_file(cls, path: Path) -> Dict[int, List[Tuple[int, List[float]]]]:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError("缺少 C-MAPSS 训练文件: {}".format(path))
        units: Dict[int, List[Tuple[int, List[float]]]] = {}
        with path.open("r", encoding="utf-8", errors="strict") as handle:
            for line_no, line in enumerate(handle, 1):
                text = line.strip()
                if not text:
                    continue
                tokens = text.split()
                if len(tokens) != cls.COLUMNS:
                    raise ValueError("{} 第{}行列数 {} != {}".format(
                        path.name, line_no, len(tokens), cls.COLUMNS))
                unit = int(tokens[0])
                cycle = int(tokens[1])
                settings = [float(v) for v in tokens[2:5]]
                sensors = [float(v) for v in tokens[5:26]]
                # 官方 flatten 顺序：sensors(21) + settings(3)
                features = sensors + settings
                if not np.all(np.isfinite(np.asarray(features))):
                    raise ValueError("{} 第{}行含非有限值".format(path.name, line_no))
                units.setdefault(unit, []).append((cycle, features))
        for unit, rows in units.items():
            rows.sort(key=lambda item: item[0])
        return units

    @classmethod
    def count_rows(cls, path: Path) -> int:
        count = 0
        with Path(path).open("r", encoding="utf-8", errors="strict") as handle:
            for line in handle:
                if line.strip():
                    count += 1
        return count


class EngineRulAdapter(TaskAdapter):
    task_key = "C"
    contract = TASK_CONTRACTS["C"]

    def __init__(self) -> None:
        self._train_cache: Dict[str, Dict[int, List[Tuple[int, List[float]]]]] = {}
        self._last_verification: Optional[Dict[str, Any]] = None
        self._loaded_subsets: List[str] = []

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
            checkpoint = package_dir / "checkpoint.npz"
            checkpoint_sha = sha256_file(checkpoint) if checkpoint.is_file() else None
            add("checkpoint_sha256", checkpoint_sha == package["checkpoint_sha256"],
                {"actual": checkpoint_sha, "expected": package["checkpoint_sha256"]})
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
                        rows = sum(1 for line in path.open("r", encoding="utf-8")
                                   if line.strip())
                        add("public_{}_rows".format(split), rows == expected_rows, rows)
                        first = path.open("r", encoding="utf-8").readline()
                        row = json.loads(first)
                        add("public_{}_feature_order_official".format(split),
                            self._public_paths(row) == list(self.contract.feature_order),
                            sha256_json(self._public_paths(row)))
            zip_path = (Path(baseline_root) / package["zip_name"]) if baseline_root else None
            if zip_path is not None and zip_path.is_file():
                add("package_zip_sha256", sha256_file(zip_path) == package["zip_sha256"],
                    sha256_file(zip_path))
            else:
                add("package_zip_sha256", True,
                    "ZIP 不在 baseline_root（已解包场景）；checkpoint/public SHA 已独立核对")
        else:
            add("checkpoint_sha256", False, "官方包目录缺失")

        cmapss_dir = Path(data_root) / package["source_subdir"] if data_root else None
        add("data_root_present", cmapss_dir is not None and cmapss_dir.is_dir(),
            str(cmapss_dir) if cmapss_dir else "未提供 --data-root / ZHIXUN_DATA_ROOT")
        if cmapss_dir is not None and cmapss_dir.is_dir():
            row_counts: Dict[str, int] = {}
            train_sha: Dict[str, str] = {}
            for subset in ("FD001", "FD002", "FD003", "FD004"):
                path = cmapss_dir / "train_{}.txt".format(subset)
                if not path.is_file():
                    add("train_{}_exists".format(subset), False, str(path))
                    continue
                row_counts[subset] = CmapssReader.count_rows(path)
                train_sha[subset] = sha256_file(path)
            add("train_row_totals", row_counts == EXPECTED_TRAIN_ROW_TOTALS,
                {key: {"actual": row_counts.get(key), "expected": value}
                 for key, value in EXPECTED_TRAIN_ROW_TOTALS.items()
                 if row_counts.get(key) != value})
            add("train_total_rows",
                sum(row_counts.values()) == EXPECTED_TOTAL_TRAIN_ROWS,
                sum(row_counts.values()))
            test_files = ["test_FD001.txt", "test_FD002.txt", "test_FD003.txt",
                          "test_FD004.txt", "RUL_FD001.txt", "RUL_FD002.txt",
                          "RUL_FD003.txt", "RUL_FD004.txt"]
            existing = [name for name in test_files if (cmapss_dir / name).is_file()]
            add("locked_final_files_present_not_opened", len(existing) == len(test_files),
                {"present": existing, "opened": [],
                 "note": "只 stat 存在性；内容从未打开（由运行期 FileAccessRecorder 另行核验）"})
            add("train_subsets_materialized", self._loaded_subsets == [],
                "明细在 load_adapted_stream 中记录实际装载子集")
            checks[-1]["detail"] = {"loaded_subsets_before_stream": list(self._loaded_subsets)}
        else:
            add("train_row_totals", False, "数据根缺失")
            add("locked_final_files_present_not_opened", False, "数据根缺失")

        strict_failures = [check["id"] for check in checks if not check["ok"]]
        verification = {
            "task_key": self.task_key,
            "package_id": package["package_id"],
            "unit": package["unit"],
            "feature_count": package["feature_count"],
            "feature_order": "sensors[0..20] then settings[0..2]（官方 flatten 顺序）",
            "evidence_class": EVIDENCE_A_SIMULATED if package_dir and package_dir.is_dir()
            else "UNAVAILABLE",
            "source_kind": "raw_cmapss_train_A_SIMULATED",
            "checks": checks,
            "ok": not strict_failures,
            "strict": bool(strict),
            "strict_failures": strict_failures,
            "windowing": {
                "mode": "official_single_cycle",
                "causal": True,
                "note": "官方 C 基线按单周期行训练/预测；本适配流不使用 30 周期滑窗，"
                        "短序列与窗口参数仅登记在 configs/data_splits/rul.json，不启用。",
            },
        }
        if strict and strict_failures:
            raise RuntimeError("发动机来源严格校验失败: {}".format(strict_failures))
        self._last_verification = verification
        return verification

    @staticmethod
    def _public_paths(row: Mapping[str, Any]) -> List[str]:
        paths: List[str] = []

        def visit(value: Any, path: List[Any], depth: int) -> None:
            if depth > 16:
                raise ValueError("输入嵌套过深")
            if isinstance(value, dict):
                for key in sorted(value):
                    visit(value[key], path + [["key", key]], depth + 1)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    visit(child, path + [["index", index]], depth + 1)
            else:
                paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))

        visit(row["inputs"], [], 0)
        return paths

    # -- 制品 ------------------------------------------------------------
    def load_champion(self, *, baseline_root: Optional[Path]) -> OfficialMlpArtifact:
        package = self.contract.official_package
        path = Path(baseline_root) / package["package_id"] / "checkpoint.npz"
        artifact = OfficialMlpArtifact.load(path, package["checkpoint_sha256"])
        if tuple(artifact.meta["paths"]) != self.contract.feature_order:
            raise ValueError("官方 C 制品特征顺序与契约不一致，拒绝加载")
        if artifact.meta["task"] != "regression":
            raise ValueError("官方 C 制品任务不匹配")
        return artifact

    def save_artifact(self, artifact: OfficialMlpArtifact, path: Path) -> Dict[str, Any]:
        sha = artifact.save(path)
        return {"path": str(path), "sha256": sha, "bytes": Path(path).stat().st_size}

    def load_artifact(self, path: Path, expected_sha256: Optional[str] = None) \
            -> OfficialMlpArtifact:
        return OfficialMlpArtifact.load(path, expected_sha256)

    def artifact_sha256(self, artifact: OfficialMlpArtifact) -> str:
        return "memory:" + sha256_json({
            "meta": artifact.meta, "digests": artifact.component_digests()})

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
            raise ValueError("发动机特征矩阵形状非法: {}".format(matrix.shape))
        values = np.asarray(artifact.predict(matrix), dtype=np.float64)
        return Prediction(task_type="regression", n_samples=len(values), values=values,
                          unit=self.contract.unit_label)

    def score(self, prediction: Prediction, labels: Sequence[Any], *,
              set_name: str) -> Dict[str, Any]:
        return compute_regression_metrics(
            prediction.values, [float(v) for v in labels], unit=self.contract.unit_label,
            set_name=set_name, metric_policy=self.contract.metric_policy)

    # -- 候选续训 --------------------------------------------------------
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
        candidate.fit(np.asarray(fit_inputs.features, dtype=np.float64),
                      np.asarray(fit_inputs.labels, dtype=np.float64),
                      epochs=epochs, freeze=freeze)
        return candidate

    # -- 数据流 ----------------------------------------------------------
    def _cmapss_dir(self, data_root: Path) -> Path:
        return Path(data_root) / self.contract.official_package["source_subdir"]

    def _train_units(self, data_root: Path, subset: str) \
            -> Dict[int, List[Tuple[int, List[float]]]]:
        if subset not in self._train_cache:
            path = self._cmapss_dir(data_root) / "train_{}.txt".format(subset)
            self._train_cache[subset] = CmapssReader.read_train_file(path)
            if subset not in self._loaded_subsets:
                self._loaded_subsets.append(subset)
        return self._train_cache[subset]

    @staticmethod
    def _pack_rows(units: Mapping[int, Sequence[Tuple[int, List[float]]]],
                   *, row_cap: Optional[int], salt: str,
                   unit_id_prefix: str) -> Tuple[Tuple[str, ...],
                                                 Tuple[Tuple[float, ...], ...],
                                                 Tuple[float, ...]]:
        rows: List[Tuple[str, Tuple[float, ...], float]] = []
        for unit, sequence in units.items():
            if not sequence:
                continue
            last_cycle = max(cycle for cycle, _ in sequence)
            for cycle, features in sequence:
                sample_id = "{}.unit{}.cycle{}".format(unit_id_prefix, unit, cycle)
                rows.append((sample_id, tuple(features), float(last_cycle - cycle)))
        rows.sort(key=lambda item: item[0])
        if row_cap is not None and len(rows) > row_cap:
            digest_order = sorted(range(len(rows)),
                                  key=lambda index: sha256_json([salt, rows[index][0]]))
            rows = [rows[index] for index in digest_order[:row_cap]]
        return (tuple(item[0] for item in rows),
                tuple(item[1] for item in rows),
                tuple(item[2] for item in rows))

    def _range_units(self, data_root: Path, subset: str, first: int, last: int) \
            -> Dict[int, List[Tuple[int, List[float]]]]:
        units = self._train_units(data_root, subset)
        return {unit: units[unit] for unit in range(first, last + 1) if unit in units}

    def load_adapted_stream(self, *, baseline_root: Optional[Path],
                            data_root: Optional[Path],
                            stream_spec: Mapping[str, Any]) -> AdaptStream:
        if data_root is None:
            raise ValueError("发动机本地适配流需要 --data-root")
        row_cap = int(stream_spec.get("max_rows_per_event", 400))
        init_subset, init_first, init_last = INIT_FIT_RANGE
        init_units = self._range_units(data_root, init_subset, init_first, init_last)
        init_ids, init_features, init_labels = self._pack_rows(
            init_units, row_cap=int(stream_spec.get("max_init_fit_rows", 800)),
            salt="zxe-engine-init-fit", unit_id_prefix="rul.FD001.train")
        events: List[RawEvent] = []
        event_labels: Dict[str, Tuple[float, ...]] = {}
        for index, spec in enumerate(SIMULATED_EVENTS):
            units = self._range_units(data_root, spec["subset"], spec["first_unit"],
                                      spec["last_unit"])
            event_id = "rul-dev-{:02d}".format(index + 1)
            ids, features, labels = self._pack_rows(
                units, row_cap=row_cap, salt="zxe-engine-dev-{}".format(event_id),
                unit_id_prefix="rul.{}.train".format(spec["subset"]))
            events.append(RawEvent(
                event_id=event_id,
                order=index + 1,
                role="dev_stream",
                unit_ids=tuple("rul.{}.train.unit{}".format(spec["subset"], unit)
                               for unit in sorted(units)),
                sample_ids=ids,
                features=features,
                meta={
                    "subset": spec["subset"], "split": "train",
                    "unit_range": [spec["first_unit"], spec["last_unit"]],
                    "n_units": len(units), "n_rows_total": sum(len(v) for v in units.values()),
                    "n_rows_capped": len(ids), "label_unit": "cycles",
                    "fit_eligible_from_round": index + 1,
                    "d0_event": spec["event"],
                },
            ))
            event_labels[event_id] = labels
        # 门控块：FD003 train 86–100（只比较、不拟合）
        gate_units = self._range_units(data_root, GATE_BLOCK["subset"],
                                       GATE_BLOCK["first_unit"], GATE_BLOCK["last_unit"])
        gate_ids, gate_features, gate_labels = self._pack_rows(
            gate_units, row_cap=row_cap, salt="zxe-engine-gate-01",
            unit_id_prefix="rul.{}.train".format(GATE_BLOCK["subset"]))
        events.append(RawEvent(
            event_id="rul-gate-01",
            order=int(GATE_BLOCK["arrival_order"]),
            role="candidate_gate",
            unit_ids=tuple("rul.{}.train.unit{}".format(GATE_BLOCK["subset"], unit)
                           for unit in sorted(gate_units)),
            sample_ids=gate_ids,
            features=gate_features,
            meta={"subset": GATE_BLOCK["subset"], "split": "train",
                  "unit_range": [GATE_BLOCK["first_unit"], GATE_BLOCK["last_unit"]],
                  "n_units": len(gate_units), "n_rows_total": sum(
                      len(v) for v in gate_units.values()),
                  "n_rows_capped": len(gate_ids), "label_unit": "cycles"},
        ))
        event_labels["rul-gate-01"] = gate_labels
        audit_subset, audit_first, audit_last = AUDIT_RANGE
        audit_units = self._range_units(data_root, audit_subset, audit_first, audit_last)
        audit_ids = tuple(
            "rul.{}.train.unit{}.cycle{}".format(audit_subset, unit, cycle)
            for unit in sorted(audit_units)
            for cycle, _features in audit_units[unit])
        source_checks = dict(self._last_verification or {})
        source_checks.update({
            "loaded_train_subsets": list(self._loaded_subsets),
            "simulated_events": [dict(spec) for spec in SIMULATED_EVENTS],
            "gate_block": dict(GATE_BLOCK),
            "audit_range": {"subset": AUDIT_RANGE[0], "split": "train",
                            "first_unit": AUDIT_RANGE[1], "last_unit": AUDIT_RANGE[2]},
            "init_valid_range": {"subset": INIT_VALID_RANGE[0], "split": "train",
                                 "first_unit": INIT_VALID_RANGE[1],
                                 "last_unit": INIT_VALID_RANGE[2],
                                 "use": "not_fit；本适配流不装载其标签"},
            "locked_final": {"files": ["test_FD001.txt", "test_FD002.txt",
                                       "test_FD003.txt", "test_FD004.txt"],
                             "rul_truth_files": ["RUL_FD001.txt", "RUL_FD002.txt",
                                                 "RUL_FD003.txt", "RUL_FD004.txt"],
                             "opened": []},
            "windowing": "official_single_cycle（不使用30周期滑窗）",
        })
        return AdaptStream(
            task_key=self.task_key,
            source_kind="adapted_raw_cmapss_c",
            evidence_class=EVIDENCE_A_SIMULATED,
            init_fit_features=init_features,
            init_fit_labels=init_labels,
            init_fit_sample_ids=init_ids,
            events=tuple(events),
            event_labels=event_labels,
            gate_blocks=(dict(GATE_BLOCK),),
            audit_sample_ids=audit_ids,
            locked_units=("FD001.test", "FD002.test", "FD003.test", "FD004.test"),
            source_checks=source_checks,
            sample_cap_policy="deterministic_sha256_cap: max_rows_per_event",
        )

    # -- 诊断 ------------------------------------------------------------
    def diagnostics(self) -> Dict[str, Any]:
        return {
            "task_key": self.task_key,
            "adapter": "EngineRulAdapter",
            "unit": self.contract.unit_label,
            "feature_order_sha256": self.contract.feature_order_sha256,
            "package_id": self.contract.official_package["package_id"],
            "last_verification_ok": (self._last_verification or {}).get("ok"),
            "loaded_train_subsets": list(self._loaded_subsets),
            "windowing": "official_single_cycle",
        }


__all__ = ["EngineRulAdapter", "CmapssReader", "SIMULATED_EVENTS", "GATE_BLOCK"]
