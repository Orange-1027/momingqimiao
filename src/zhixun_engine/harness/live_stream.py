"""统一 live drift-stream 执行器：真实逐批两阶段数据源 + E0/E2 双臂闭环。

本模块是「统一入口」的真实漂移数据流执行核心。它与 ``harness/unified.py`` 的合成
状态机互补：

- ``unified.py``：SYNTHETIC_ONLY 全故障语义（重复回执/候选超时/末轮/回滚）验证；
- ``live_stream.py``（本模块）：在冻结数据角色上用两阶段数据源跑真实事件流，
  每事件只给预测侧当前事件特征；现役与当批合格候选的预测全部封存后，评分侧才
  读取获准反馈；训练进程只接收经授权历史样本；门控批与未来批次隔离。

设计要点
--------
1. 事件源实现 ``zhixun_engine.harness.data_source.EventSource`` 协议（两阶段 +
   文件访问审计 startup/load/recovery 三阶段）。启动只 ``list_events``，不打开
   任何数据文件内容（``startup_opens_total == 0``）。
2. 每次只 ``begin_event`` 当前事件：返回特征与 ``sample_ids``，不含标签。
3. E0（静态）与 E2（自适应）各自维护独立初始制品与状态；同事件顺序、同样本、
   同反馈时点、同评分口径。
4. 封存核验通过后才 ``read_feedback``；反馈、提案、训练许可、门控、发布回执、
   实际生效批次写入同一 SQLite 账本 + JSONL 轨迹。
5. 状态按阶段提交（``resumable.StateStore``）：恢复后游标/现役版本/预算一致，
   重复事件与重复回执幂等。
6. 晋升只从下一事件生效；晋升后监测按指标独立判断支持数；回滚恢复上一稳定
   版本并记录从下一事件生效。

本模块只定义执行器与 TaskDriver 契约；三个任务的模型操作在
``zhixun_engine.tasks.<task>.stream_driver`` 中实现。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from zhixun_engine.harness.data_source import EventSource

SCHEMA = "zxe-live-stream/1.0"
EVIDENCE_CLASS = "A_SIMULATED"

TASK_DRIVER_REGISTRY = {
    "A": ("zhixun_engine.tasks.gas.stream_driver", "GasStreamDriver"),
    "B": ("zhixun_engine.tasks.regression_stream_driver", "BearingStreamDriver"),
    "C": ("zhixun_engine.tasks.regression_stream_driver", "EngineStreamDriver"),
}


# ---------------------------------------------------------------------------
# 基础数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamEvent:
    """事件清单项（启动只读清单，不含特征/标签）。"""

    event_id: str
    unit_id: str
    arrival_order: int
    role: str  # dev_stream / candidate_gate / locked_final
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {"event_id": self.event_id, "unit_id": self.unit_id,
                "arrival_order": int(self.arrival_order), "role": self.role,
                "meta": dict(self.meta)}


@dataclass
class ArmModel:
    """一个臂当前现役制品的引用（不可变标识 + 可加载路径）。"""

    arm_id: str
    artifact_path: str
    sha256: str
    digests: Mapping[str, Any]
    meta: Mapping[str, Any] = field(default_factory=dict)
    handle: Any = None

    def record(self) -> Dict[str, Any]:
        return {"arm_id": self.arm_id, "artifact_path": self.artifact_path,
                "sha256": self.sha256, "digests": dict(self.digests),
                "meta": dict(self.meta)}


@dataclass
class ArmPrediction:
    """预测输出：分类给 probabilities，回归给 values。"""

    task_type: str  # classification / regression
    values: List[Any]
    probabilities: Optional[List[List[float]]] = None
    unit: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class FitSample:
    """一条被授权进入训练的历史拟合样本。"""

    sample_id: str
    features: Sequence[float]
    label: float
    source_event_id: str  # "init_fit" 或已评分事件 ID

    def to_json(self) -> Dict[str, Any]:
        return {"sample_id": self.sample_id,
                "features": [float(v) for v in self.features],
                "label": float(self.label),
                "source_event_id": self.source_event_id}


@dataclass
class CandidateArtifact:
    """候选训练产物（不可变摘要 + 落盘路径）。"""

    candidate_id: str
    artifact_path: str
    sha256: str
    steps: int
    digests: Mapping[str, Any]
    fit_summary: Mapping[str, Any]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def record(self) -> Dict[str, Any]:
        return {"candidate_id": self.candidate_id,
                "artifact_path": self.artifact_path, "sha256": self.sha256,
                "steps": int(self.steps), "digests": dict(self.digests),
                "fit_summary": dict(self.fit_summary), "meta": dict(self.meta)}


@dataclass
class GateVerdict:
    decision: str  # PASS / REJECT / DEFER
    reason_code: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def record(self) -> Dict[str, Any]:
        return {"decision": self.decision, "reason_code": self.reason_code,
                "detail": dict(self.detail)}


@dataclass
class DecisionRecord:
    """规则/Qwen 决策记录（提案→许可→执行）。"""

    decision: str  # TRAIN / KEEP
    source: str  # RULE / MOCK_PROVIDER / PYTRIO
    reason: str
    preset_id: Optional[str] = None
    proposal: Optional[Mapping[str, Any]] = None
    validation: Optional[Mapping[str, Any]] = None
    reason_code: str = "OK"

    def record(self) -> Dict[str, Any]:
        return {"decision": self.decision, "source": self.source,
                "reason": self.reason, "preset_id": self.preset_id,
                "proposal": dict(self.proposal) if self.proposal else None,
                "validation": dict(self.validation) if self.validation else None,
                "reason_code": self.reason_code}


# ---------------------------------------------------------------------------
# TaskDriver 契约
# ---------------------------------------------------------------------------


@runtime_checkable
class TaskDriver(Protocol):
    """任务驱动契约：执行器负责流程/权限/账本，驱动负责本任务模型与指标。

    所有方法必须是确定性的（同输入同输出）；训练用固定 seed；不得读取未授权数据。
    """

    task_key: str
    task_type: str  # classification / regression
    unit_label: str  # batch / minutes / cycles
    metric_primary: str  # macro_f1_fixed6 / rmse
    support_unit: str  # 支持数的独立单位说明（batch / bearing / engine）

    # -- 数据源 ----------------------------------------------------------
    def build_source(self, *, config: Mapping[str, Any], data_root: Any,
                     baseline_root: Any) -> EventSource:
        """构建两阶段事件源（startup 不打开数据文件）。"""
        ...

    # -- 模型 ------------------------------------------------------------
    def initial_arms(self, *, config: Mapping[str, Any], baseline_root: Any,
                     out_dir: Any) -> Dict[str, ArmModel]:
        """返回 {"E0": ArmModel, "E2": ArmModel}；两臂初始制品字节相同。"""
        ...

    def load_model(self, model: ArmModel) -> Any:
        """按 ArmModel 加载可预测句柄（可带缓存）。"""
        ...

    def predict(self, *, model: ArmModel, features: Sequence[Sequence[float]],
                sample_ids: Sequence[str], scratch_dir: Any) -> ArmPrediction:
        """只对当前事件特征做预测。"""
        ...

    def train_candidate(self, *, base: ArmModel, fit_samples: Sequence[FitSample],
                        preset: Mapping[str, Any], out_dir: Any,
                        candidate_id: str, round_index: int) -> CandidateArtifact:
        """只接收获准拟合样本；同起点/同步数/同 seed 由 preset 固定。"""
        ...

    def artifact_from_candidate(self, candidate: CandidateArtifact) -> ArmModel:
        """把候选产物包装成可替换现役的 ArmModel。"""
        ...

    # -- 评分与门控 ------------------------------------------------------
    def score(self, *, prediction: ArmPrediction, labels: Sequence[float],
              set_name: str) -> Dict[str, Any]:
        """固定口径评分；返回扁平指标字典（含 metric keys 与支持数）。"""
        ...

    def support(self, *, metrics: Mapping[str, Any]) -> Dict[str, Any]:
        """返回 {"n": ...(主支持数), "units": ..., "unit_kind": ...}。"""
        ...

    def gate(self, *, candidate: Mapping[str, Any], incumbent: Mapping[str, Any],
             static: Mapping[str, Any], support: Mapping[str, Any],
             gate_rule: Mapping[str, Any]) -> GateVerdict:
        """前向门控：同批候选影子 vs 当批现役 vs 静态 E0。"""
        ...

    # -- 监测 ------------------------------------------------------------
    def monitor(self, *, arm: Mapping[str, Any], event_metrics: Mapping[str, Any],
                reference: Optional[Mapping[str, Any]],
                monitoring_rule: Mapping[str, Any]) -> Dict[str, Any]:
        """晋升后逐事件监测：按指标独立判断支持数，返回 ALERT/OK/DEFER/UNJUDGEABLE。"""
        ...

    def rollback_reference(self, *, event_metrics: Mapping[str, Any],
                           static_metrics: Mapping[str, Any],
                           previous_stable: Optional[Mapping[str, Any]]
                           ) -> Dict[str, Any]:
        """回滚优先用同批封存静态对照或上一稳定版本分数。"""
        ...

    # -- 拟合样本 --------------------------------------------------------
    # -- 评估汇总 --------------------------------------------------------
    def trigger(self, *, event: StreamEvent, arm_metrics: Mapping[str, Any],
                static_metrics: Mapping[str, Any],
                history: Sequence[Mapping[str, Any]],
                trigger_rule: Mapping[str, Any]) -> DecisionRecord:
        """规则触发：是否训练候选。运行前预注册，运行期间不变。"""
        ...

    def aggregate(self, *, per_event: Sequence[Mapping[str, Any]],
                  baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        """汇总各臂指标（任务口径），用于判定维持/提升。"""
        ...

    def verdict(self, *, per_event: Sequence[Mapping[str, Any]],
                aggregation: Mapping[str, Any],
                baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        """返回 {status: IMPROVE|MAINTAIN|REGRESS|INSUFFICIENT, detail: {...}}。"""
        ...

    def build_fit_samples(self, *, init_fit: Mapping[str, Any],
                          released: Mapping[str, Mapping[str, Any]],
                          fit_rule: Mapping[str, Any]) -> List[FitSample]:
        """只从 init_fit 与已评分获准历史事件构造拟合样本。"""
        ...

    # -- 诊断（决策输入证据） --------------------------------------------
    def diagnose(self, *, event: StreamEvent, metrics: Mapping[str, Any],
                 history: Sequence[Mapping[str, Any]],
                 features_digest: Mapping[str, Any],
                 features: Optional[Sequence[Sequence[float]]] = None
                 ) -> Dict[str, Any]:
        """生成只含聚合证据的诊断（Qwen 只能读取它，不含标签/逐样本特征）。

        ``features`` 仅用于计算输入漂移等聚合统计量，不得写入诊断输出。
        """
        ...


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------


def load_task_driver(task_key: str, *, config: Mapping[str, Any],
                     baseline_root: Any = None) -> TaskDriver:
    """按任务键加载驱动（延迟导入，三个任务互不污染）。"""

    import importlib

    key = task_key.upper()
    if key not in TASK_DRIVER_REGISTRY:
        raise ValueError("未知任务键 {}，可用: {}".format(
            task_key, sorted(TASK_DRIVER_REGISTRY)))
    module_name, class_name = TASK_DRIVER_REGISTRY[key]
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(config=config, baseline_root=baseline_root)


def write_json(path: Any, payload: Any) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
                    + "\n", encoding="utf-8")
    temp.replace(path)

# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def _sha256_file(path: Any) -> str:
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _digest_json(payload: Any) -> str:
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id(task_key: str) -> str:
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    import uuid

    return "d4-{}-stream-{}-{}".format(task_key.lower(), stamp, uuid.uuid4().hex[:8])


def _round_values(values: Sequence[Any], digits: int = 9) -> List[Any]:
    rounded: List[Any] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            rounded.append(value)
            continue
        if number != number or number in (float("inf"), float("-inf")):
            rounded.append(None)
            continue
        rounded.append(round(number, digits))
    return rounded


def _peak_rss_mib() -> Optional[float]:
    try:
        import psutil  # type: ignore

        process = psutil.Process()
        return round(process.memory_info().rss / (1024 * 1024), 3)
    except Exception:  # noqa: BLE001
        return None


@dataclass
class PredictionSeal:
    """一次封存的落盘结果（文件身份 + 内容摘要）。"""

    seal_id: str
    event_id: str
    arm_id: str
    model_sha256: str
    feature_hash: str
    sample_set_hash: str
    n_samples: int
    path: str
    file_sha256: str
    content_sha256: str
    payload: Dict[str, Any]

    def record_for_verify(self) -> Dict[str, Any]:
        """交给数据源 read_feedback 的封存核验记录（T7 语义）。"""

        return {
            "seal_id": self.seal_id,
            "event_id": self.event_id,
            "model_sha256": self.model_sha256,
            "feature_hash": self.feature_hash,
            "sample_set_hash": self.sample_set_hash,
            "n_samples": self.n_samples,
            "seal_path": self.path,
            "seal_file_sha256": self.file_sha256,
            "n_predictions": self.n_samples,
        }

    def to_json(self) -> Dict[str, Any]:
        return {
            "seal_id": self.seal_id, "event_id": self.event_id,
            "arm_id": self.arm_id, "model_sha256": self.model_sha256,
            "feature_hash": self.feature_hash,
            "sample_set_hash": self.sample_set_hash,
            "n_samples": self.n_samples, "path": self.path,
            "file_sha256": self.file_sha256,
            "content_sha256": self.content_sha256,
        }


def _write_seal(*, exp_dir: Any, subdir: str, event_id: str, unit_id: str,
                role: str, sample_ids: Sequence[str],
                feature_hash: str, sample_set_hash: str,
                model: ArmModel, prediction: ArmPrediction,
                extra: Optional[Mapping[str, Any]] = None) -> PredictionSeal:
    """把一条预测封存为不可变文件；写文件前不读取任何标签。"""

    from pathlib import Path

    seal_id = "seal-{}-{}-{}".format(event_id, model.arm_id, model.sha256[:12])
    payload: Dict[str, Any] = {
        "schema": "zxe-live-prediction-seal/1.0",
        "seal_id": seal_id,
        "event_id": event_id,
        "unit_id": unit_id,
        "role": role,
        "task_type": prediction.task_type,
        "sample_ids": [str(item) for item in sample_ids],
        "values": _round_values(list(prediction.values)),
        "probabilities": (
            [[round(float(v), 12) for v in row] for row in prediction.probabilities]
            if prediction.probabilities is not None else None),
        "unit": prediction.unit,
        "feature_hash": feature_hash,
        "sample_set_hash": sample_set_hash,
        "model_sha256": model.sha256,
        "model_artifact_path": model.artifact_path,
        "model_component_digests": dict(model.digests),
        "n_samples": len(sample_ids),
        "label_available": False,
        "sealed_at": _utc_now(),
        "prediction_extra": {
            "rows": (prediction.extra or {}).get("rows"),
            "sample_ids": [str(item) for item in
                           (prediction.extra or {}).get("sample_ids") or []],
        },
        "extra": dict(extra or {}),
    }
    body = _canonical_json(payload).encode("utf-8")
    content_sha = _sha256_bytes(body)
    directory = Path(exp_dir) / subdir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "{}.json".format(seal_id)
    if path.exists():
        existing = path.read_bytes()
        if existing != body + b"\n" and json.loads(existing.decode("utf-8")) != payload:
            raise RuntimeError("封存文件已存在且内容不同，拒绝覆盖: {}".format(path))
    else:
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(body + b"\n")
        temp.replace(path)
    file_sha = _sha256_file(path)
    return PredictionSeal(
        seal_id=seal_id, event_id=event_id, arm_id=model.arm_id,
        model_sha256=model.sha256, feature_hash=feature_hash,
        sample_set_hash=sample_set_hash, n_samples=len(sample_ids),
        path=str(path), file_sha256=file_sha, content_sha256=content_sha,
        payload=payload)


def _load_seal(path: Any) -> Dict[str, Any]:
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))


def _seal_predictions_from_payload(payload: Mapping[str, Any]) -> ArmPrediction:
    probabilities = payload.get("probabilities")
    extra = dict(payload.get("prediction_extra") or {})
    if not extra.get("sample_ids") and payload.get("sample_ids"):
        extra["sample_ids"] = [str(item) for item in payload["sample_ids"]]
    return ArmPrediction(
        task_type=str(payload.get("task_type") or "regression"),
        values=list(payload.get("values") or []),
        probabilities=([list(row) for row in probabilities]
                       if probabilities is not None else None),
        unit=str(payload.get("unit") or ""),
        extra=extra)


def _render_table(rows: Sequence[Mapping[str, Any]],
                  columns: Sequence[Tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _key, label in columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, divider]
    for row in rows:
        cells: List[str] = []
        for key, _label in columns:
            value = row.get(key, "")
            if value is None:
                cells.append("—")
            elif isinstance(value, float):
                cells.append("{:.6f}".format(value))
            else:
                cells.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

def run_live_stream(**kwargs: Any) -> Dict[str, Any]:
    """统一 live drift-stream 入口（实现见 ``harness/live_runner.py``）。"""

    from zhixun_engine.harness.live_runner import run_live_stream as _impl

    return _impl(**kwargs)
