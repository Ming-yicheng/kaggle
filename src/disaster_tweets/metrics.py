"""统一验证集阈值选择与二分类指标。"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_threshold(y, scores, default):
    """只在验证集上最大化 F1；并列时取离默认阈值最近的值。"""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    candidates = np.flatnonzero(np.isclose(values, values.max()))
    index = candidates[np.argmin(np.abs(thresholds[candidates] - default))]
    return float(thresholds[index])


def classification_metrics(y, scores, threshold):
    prediction = np.asarray(scores) >= threshold
    return {
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
    }


def grouped_bootstrap_f1(y, prediction, groups, seed, repetitions=500):
    """按文本组重采样，估计固定模型在本次留出集上的 F1 区间。"""
    y, prediction, groups = np.asarray(y), np.asarray(prediction), np.asarray(groups)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        index = np.concatenate([members[g] for g in rng.choice(unique, len(unique))])
        values.append(f1_score(y[index], prediction[index], zero_division=0))
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]
