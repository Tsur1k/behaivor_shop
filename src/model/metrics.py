from __future__ import annotations

import math
from typing import Any

import numpy as np
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.model.data import LABEL_COL

def _extract_y_and_proba(predictions: DataFrame, prob_col: str = "probability") -> tuple[np.ndarray, np.ndarray]:
    """Извлекает (y_true, y_prob_class_1) из Spark DataFrame в numpy-массивы."""
    pdf = (
        predictions.select(
            F.col(LABEL_COL).cast("int").alias("y_true"),
            vector_to_array(F.col(prob_col))[1].cast("double").alias("y_prob"),
        )
        .dropna()
        .toPandas()
    )
    if pdf.empty:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    return pdf["y_true"].to_numpy(dtype=np.int32), pdf["y_prob"].to_numpy(dtype=np.float64)

def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Вычисляет Kolmogorov-Smirnov статистику между распределениями классов 1 и 0."""
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0

    thresholds = np.linspace(0.0, 1.0, 1001)
    pos_sorted = np.sort(pos)
    neg_sorted = np.sort(neg)
    cdf_pos = np.searchsorted(pos_sorted, thresholds, side="right") / len(pos)
    cdf_neg = np.searchsorted(neg_sorted, thresholds, side="right") / len(neg)
    return round(float(np.max(np.abs(cdf_pos - cdf_neg))), 6)

def compute_binary_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = len(y_true)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Подбирает порог по максимуму F1 на валидационной выборке."""
    if len(y_true) == 0 or np.sum(y_true == 1) == 0:
        return 0.5
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        m = compute_binary_metrics_at_threshold(y_true, y_prob, float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return round(best_t, 4)

def compute_curve_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Готовит компактные массивы для ROC, PR и калибровки в reports/metrics.json."""
    if len(y_true) == 0:
        return {"roc": [], "pr": [], "calibration": []}

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    pos_total = max(int(np.sum(y_true == 1)), 1)
    neg_total = max(int(np.sum(y_true == 0)), 1)

    # Прореживаем до ~200 точек, чтобы JSON не раздувался
    step = max(1, len(y_sorted) // 200)
    idx = np.arange(0, len(y_sorted), step)
    tp_cum = np.cumsum(y_sorted)[idx]
    fp_cum = np.cumsum(1 - y_sorted)[idx]

    tpr = tp_cum / pos_total
    fpr = fp_cum / neg_total
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recall = tpr

    roc_pts = [{"fpr": round(float(f), 5), "tpr": round(float(t), 5)} for f, t in zip(fpr, tpr)]
    pr_pts = [{"recall": round(float(r), 5), "precision": round(float(p), 5)} for r, p in zip(recall, precision)]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    cal_pts = []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            cal_pts.append({
                "bin": i,
                "count": int(np.sum(mask)),
                "pred_mean": round(float(np.mean(y_prob[mask])), 5),
                "emp_rate": round(float(np.mean(y_true[mask])), 5),
            })

    return {"roc": roc_pts, "pr": pr_pts, "calibration": cal_pts}

def evaluate_predictions(
    predictions: DataFrame,
    *,
    threshold: float | None = None,
    include_curves: bool = True,
) -> dict[str, Any]:
    """Считает Spark- и numpy-метрики для предсказаний бинарного классификатора."""
    eval_roc = BinaryClassificationEvaluator(labelCol=LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    eval_pr = BinaryClassificationEvaluator(labelCol=LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderPR")

    roc_auc = float(eval_roc.evaluate(predictions))
    pr_auc = float(eval_pr.evaluate(predictions))

    y_true, y_prob = _extract_y_and_proba(predictions)
    ks = compute_ks_statistic(y_true, y_prob)
    default_metrics = compute_binary_metrics_at_threshold(y_true, y_prob, 0.5)

    used_threshold = threshold if threshold is not None else find_best_f1_threshold(y_true, y_prob)
    tuned_metrics = compute_binary_metrics_at_threshold(y_true, y_prob, used_threshold)

    def _safe(val: float) -> float:
        return 0.0 if (math.isnan(val) or math.isinf(val)) else round(val, 6)

    result: dict[str, Any] = {
        "rows": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)) if len(y_true) else 0,
        "roc_auc": _safe(roc_auc),
        "pr_auc": _safe(pr_auc),
        "ks": ks,
        "at_0_5": default_metrics,
        "at_best_f1": tuned_metrics,
    }
    if include_curves:
        result["curves"] = compute_curve_data(y_true, y_prob)
    return result





