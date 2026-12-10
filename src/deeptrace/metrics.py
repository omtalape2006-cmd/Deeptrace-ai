"""Video-level binary metrics with explicit undefined values and tie-aware AUC."""

import numpy as np


def binary_metrics(labels, scores, threshold=0.5):
    if (
        not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("Threshold must be finite and strictly between zero and one")
    y, p = np.asarray(labels), np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or p.shape != y.shape
        or len(y) == 0
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError(
            "Metrics require nonempty binary labels and finite scores in [0,1]"
        )
    decision = p >= threshold
    confusion = [
        [int(np.sum((y == a) & (decision == b))) for b in (0, 1)] for a in (0, 1)
    ]

    def ratio(a, b):
        return a / b if b else None

    per_class = {}
    for c in (0, 1):
        tp = confusion[c][c]
        fp = confusion[1 - c][c]
        fn = confusion[c][1 - c]
        per_class[str(c)] = {
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "support": int(np.sum(y == c)),
        }
    positives = int(np.sum(y == 1))
    negatives = len(y) - positives
    auc = None
    if positives and negatives:
        order = np.argsort(p, kind="stable")
        ranks = np.empty(len(p), float)
        i = 0
        while i < len(p):
            j = i + 1
            while j < len(p) and p[order[j]] == p[order[i]]:
                j += 1
            ranks[order[i:j]] = (i + 1 + j) / 2
            i = j
        auc = float(
            (ranks[y == 1].sum() - positives * (positives + 1) / 2)
            / (positives * negatives)
        )
    balanced = (
        sum(confusion[i][i] / sum(confusion[i]) for i in range(2)) / 2
        if positives and negatives
        else None
    )
    return {
        "balanced_accuracy": balanced,
        "count": len(y),
        "threshold": threshold,
        "accuracy": float(np.mean(decision == y)),
        **{key: per_class["1"][key] for key in ("precision", "recall", "f1")},
        "false_positive_rate": ratio(confusion[0][1], negatives),
        "false_negative_rate": ratio(confusion[1][0], positives),
        "roc_auc": auc,
        "confusion_matrix": confusion,
        "confusion_axes": "rows=true [0,1], columns=predicted [0,1]",
        "class_wise": per_class,
        "undefined_policy": "null for zero denominators; AUC null for single-class data",
    }


def select_binary_threshold(labels, scores):
    """Maximize balanced accuracy, breaking ties toward fake recall."""
    if set(labels) != {0, 1}:
        raise ValueError("Threshold selection requires both validation classes")
    values = np.unique(scores)
    candidates = np.r_[
        np.nextafter(values[0], 0.0),
        (values[:-1] + values[1:]) / 2,
        np.nextafter(values[-1], 1.0),
    ]
    candidates = np.unique(np.clip(np.r_[candidates, 0.5], 1e-12, 1 - 1e-12))
    records = [binary_metrics(labels, scores, float(cutoff)) for cutoff in candidates]
    # Prefer a threshold that makes useful decisions for both classes.
    usable = [
        record
        for record in records
        if record["recall"] > 0 and record["class_wise"]["0"]["recall"] >= 0.5
    ]
    return max(
        usable or records,
        key=lambda record: (
            record["balanced_accuracy"],
            record["recall"],
            -abs(record["threshold"] - 0.5),
        ),
    )
