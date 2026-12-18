"""Metrics and figures for the report."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "var" / "figures"

def metrics(true_labels, scores, threshold=0.5):
    """Precision, recall, F1, false-positive rate, ROC-AUC, PR-AUC and the confusion counts."""
    true_labels = np.asarray(true_labels)
    predicted_labels = (np.asarray(scores) >= threshold).astype(int)
    counts = confusion_matrix(true_labels, predicted_labels, labels=[0, 1]).ravel()
    true_negatives, false_positives, false_negatives, true_positives = counts
    negatives = false_positives + true_negatives
    both_classes = len(set(true_labels.tolist())) == 2
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(true_labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "false_positive_rate": float(false_positives / negatives) if negatives else 0.0,
        "roc_auc": float(roc_auc_score(true_labels, scores)) if both_classes else None,
        "pr_auc": float(average_precision_score(true_labels, scores)) if both_classes else None,
        "confusion": {"tn": int(true_negatives), "fp": int(false_positives),
                      "fn": int(false_negatives), "tp": int(true_positives)},
    }
