# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Binary-classification metrics shared by the fine-tuning and inference scripts."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    roc_auc_score,
)


def binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """AUROC, AUPRC and confusion-matrix metrics at a fixed probability threshold.

    All values are plain Python numbers, so the result can be stored in a
    checkpoint or written to JSON directly.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, preds, labels=[0, 1]).ravel())
    both_classes = len(np.unique(labels)) > 1
    return {
        "n": int(len(labels)),
        "n_pos": int(labels.sum()),
        "auroc": float(roc_auc_score(labels, probs)) if both_classes else float("nan"),
        "auprc": float(average_precision_score(labels, probs)) if both_classes else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": float(precision_score(labels, preds, zero_division=0)),
        "npv": tn / max(tn + fn, 1),
        "threshold": float(threshold),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def format_metrics(m: dict) -> str:
    """Human-readable multi-line summary of :func:`binary_metrics` output."""
    pct = 100.0 * m["n_pos"] / max(m["n"], 1)
    return "\n".join([
        f"  n={m['n']}  positives={m['n_pos']} ({pct:.1f}%)",
        f"  AUROC:              {m['auroc']:.4f}",
        f"  AUPRC:              {m['auprc']:.4f}",
        f"  Balanced accuracy:  {m['balanced_accuracy']:.4f}",
        f"  Sensitivity:        {m['sensitivity']:.4f}",
        f"  Specificity:        {m['specificity']:.4f}",
        f"  PPV / NPV:          {m['ppv']:.4f} / {m['npv']:.4f}",
        f"  Confusion (TN,FP,FN,TP): {m['tn']}, {m['fp']}, {m['fn']}, {m['tp']}",
    ])
