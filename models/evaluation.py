"""
models/evaluation.py — Honest classification metrics for an imbalanced label.

Why not accuracy?  Only ~10-15 % of 15m bars are followed by a > 0.5 % rise
within 3 bars. A model that always answers "no" is ~85-90 % accurate and
completely useless. We therefore report:

* base_rate          share of positive labels (what precision must beat)
* majority_accuracy  accuracy of always predicting the majority class
* roc_auc            ranking quality, 0.5 = random
* pr_auc             average precision; compare it with base_rate
* precision / recall / signal_rate at the trading threshold
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, precision_score, recall_score, roc_auc_score,
)


def classification_metrics(y_true, prob_up, threshold: float = 0.55) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob_up, dtype=float)
    pred = (p >= threshold).astype(int)
    base_rate = float(y.mean()) if len(y) else float("nan")
    both_classes = len(np.unique(y)) == 2

    return {
        "n": int(len(y)),
        "base_rate": base_rate,
        "majority_accuracy": float(max(base_rate, 1 - base_rate)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both_classes else float("nan"),
        "pr_auc_lift": float(average_precision_score(y, p) / base_rate) if both_classes and base_rate > 0 else float("nan"),
        "threshold": float(threshold),
        "signal_rate": float(pred.mean()) if len(pred) else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
    }


def format_classification_metrics(m: dict) -> str:
    return "\n".join([
        f"  Rows                : {m['n']:,}",
        f"  Positive base rate  : {m['base_rate']:.2%}",
        f"  ROC-AUC             : {m['roc_auc']:.4f}   (0.5 = random)",
        f"  PR-AUC              : {m['pr_auc']:.4f}   ({m['pr_auc_lift']:.2f}x the base rate)",
        f"  Accuracy            : {m['accuracy']:.4f}   (always-'no' baseline: {m['majority_accuracy']:.4f})",
        f"  Balanced accuracy   : {m['balanced_accuracy']:.4f}",
        f"  @ threshold {m['threshold']:.2f}   : signal rate {m['signal_rate']:.2%}, "
        f"precision {m['precision']:.2%}, recall {m['recall']:.2%}",
    ])
