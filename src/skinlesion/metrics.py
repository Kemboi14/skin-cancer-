"""Evaluation metrics suited to an imbalanced, safety-sensitive task."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from skinlesion.constants import CLASSES, MELANOMA


def compute_metrics(
    y_true: np.ndarray, probs: np.ndarray, classes: list[str] = CLASSES
) -> dict[str, Any]:
    """Compute headline and per-class metrics from true labels and probabilities.

    Plain accuracy is reported but is misleading here (~67% of HAM10000 is
    ``nv``, so always predicting nevus scores ~0.67). Balanced accuracy (mean
    per-class recall) and melanoma sensitivity are the numbers to watch.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(classes)))

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            c: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": {"labels": list(classes), "matrix": cm.tolist()},
    }

    present = np.unique(y_true)
    if len(present) == len(classes):
        out["macro_auc_ovr"] = float(
            roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)
        )

    if MELANOMA in classes:
        m = classes.index(MELANOMA)
        is_mel = y_true == m
        pred_mel = y_pred == m
        tp = int(np.sum(is_mel & pred_mel))
        fn = int(np.sum(is_mel & ~pred_mel))
        tn = int(np.sum(~is_mel & ~pred_mel))
        fp = int(np.sum(~is_mel & pred_mel))
        out["melanoma"] = {
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
        }
        if 0 < is_mel.sum() < len(is_mel):
            out["melanoma"]["auc"] = float(roc_auc_score(is_mel, probs[:, m]))
    return out


def format_report(m: dict[str, Any]) -> str:
    """Human-readable text summary of :func:`compute_metrics` output."""
    lines = [
        f"n={m['n']}  accuracy={m['accuracy']:.4f}  balanced_accuracy={m['balanced_accuracy']:.4f}"
        f"  macro_f1={m['macro_f1']:.4f}"
        + (f"  macro_auc={m['macro_auc_ovr']:.4f}" if "macro_auc_ovr" in m else ""),
    ]
    if "melanoma" in m:
        mel = m["melanoma"]
        lines.append(
            f"melanoma: sensitivity={mel['sensitivity']:.4f} specificity={mel['specificity']:.4f}"
            + (f" auc={mel['auc']:.4f}" if "auc" in mel else "")
            + f" (tp={mel['tp']} fn={mel['fn']} fp={mel['fp']} tn={mel['tn']})"
        )
    lines.append(f"{'class':<6} {'prec':>6} {'recall':>6} {'f1':>6} {'n':>6}")
    for c, r in m["per_class"].items():
        lines.append(
            f"{c:<6} {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f} {r['support']:>6d}"
        )
    labels = m["confusion_matrix"]["labels"]
    lines.append("confusion matrix (rows=true, cols=pred):")
    lines.append("       " + " ".join(f"{c:>6}" for c in labels))
    for c, row in zip(labels, m["confusion_matrix"]["matrix"], strict=True):
        lines.append(f"{c:<6} " + " ".join(f"{v:>6d}" for v in row))
    return "\n".join(lines)
