"""气体任务适配器：加载冻结 Pipeline、预测、评分、训练候选（E1）。

模型/预处理定义复用 E0 的 MODEL_POLICY 与 build_pipeline，保证同初始制品与同算法；
适配器不持有标签，只接收 FeatureView 或训练侧传入的 (features, labels)。
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import joblib
import numpy as np

from zhixun_engine.core.contracts import FeatureView
from zhixun_engine.tasks.gas import metrics as gas_metrics
from zhixun_engine.tasks.gas.e0 import MODEL_POLICY, build_pipeline

FEATURE_COUNT = 128
LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def feature_matrix(features: Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise ValueError("特征矩阵形状非法: {}".format(matrix.shape))
    return matrix


class GasTaskAdapter:
    def __init__(self) -> None:
        self.model_policy = MODEL_POLICY

    # -- 制品 ------------------------------------------------------------
    def load_pipeline(self, artifact_path: Path) -> Any:
        pipeline = joblib.load(artifact_path)
        classes = [int(v) for v in pipeline.named_steps["clf"].classes_]
        if classes != list(LABELS):
            raise ValueError("制品类别顺序不符合固定六类: {}".format(classes))
        return pipeline

    def save_pipeline(self, pipeline: Any, target: Path) -> Dict[str, Any]:
        target.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        joblib.dump(pipeline, buffer)
        payload = buffer.getvalue()
        target.write_bytes(payload)
        return {"path": str(target), "sha256": sha256_bytes(payload),
                "bytes": len(payload)}

    # -- 预测/评分 -------------------------------------------------------
    def predict(self, pipeline: Any, view: FeatureView) -> Dict[str, Any]:
        if view.label_available:  # 防御：FeatureView 不得携带标签
            raise ValueError("FeatureView 携带标签，拒绝预测")
        matrix = feature_matrix(view.features)
        predictions = [int(v) for v in pipeline.predict(matrix)]
        probabilities = [[float(v) for v in row] for row in pipeline.predict_proba(matrix)]
        classes = [int(v) for v in pipeline.named_steps["clf"].classes_]
        return {"predictions": predictions, "probabilities": probabilities,
                "classes": classes, "n_samples": len(predictions)}

    def score(self, y_true: Sequence[int], y_pred: Sequence[int], set_name: str) -> Dict[str, Any]:
        return gas_metrics.compute_classification_metrics(list(y_true), list(y_pred), set_name)

    # -- 训练候选（E1 固定周期） -----------------------------------------
    def fit_candidate(self, features: Sequence[Sequence[float]],
                      labels: Sequence[int]) -> Any:
        matrix = feature_matrix(features)
        target = np.asarray([int(v) for v in labels], dtype=np.int64)
        if matrix.shape[0] != target.shape[0]:
            raise ValueError("训练特征与标签数量不一致")
        if set(int(v) for v in target) != set(LABELS):
            raise ValueError("E1候选训练集必须覆盖固定六类，实际={}".format(
                sorted(set(int(v) for v in target))))
        pipeline = build_pipeline()
        with warnings.catch_warnings():
            # sklearn 1.5 对 multi_class 的 FutureWarning 不影响本轮确定性结果，保持E0同参数
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            pipeline.fit(matrix, target)
        return pipeline
