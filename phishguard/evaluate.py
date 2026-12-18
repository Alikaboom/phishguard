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

def plot_confusion(y_true, y_pred, filename, title=""):
    """Save a confusion-matrix PNG in var/figures/ and return its path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["legit", "phishing"])
    display.ax_.set_title(title)
    path = FIGURES_DIR / filename
    display.figure_.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(display.figure_)
    return path

def ablation(forest_scores, regression_scores, fused_scores, true_labels, threshold, phishing_share):
    """
    Majority baseline vs Random Forest only vs Logistic Regression only vs fused, same rows.
    phishing_share = share of phishing in the train set. the baseline predicts it for everyone.
    """
    candidates = [
        ("Majority baseline", np.full(len(true_labels), phishing_share)),
        ("Layer 1: Random Forest", forest_scores),
        ("Layer 2: Logistic Regression", regression_scores),
        ("Fused soft vote", fused_scores),
    ]
    rows = []
    for name, scores in candidates:
        row = {"model": name}
        row.update(flatten(metrics(true_labels, scores, threshold)))
        rows.append(row)
    return pd.DataFrame(rows)

def per_source(emails, final_scores, threshold):
    """
    Metrics for each dataset on its own.
    Legit-only sources (enron, clinton), read false_positive_rate. Phishing-only sources, read recall.
    """
    emails = emails.reset_index(drop=True)
    final_scores = np.asarray(final_scores)
    rows = []
    for source in sorted(emails["source"].unique()):
        positions = np.flatnonzero(emails["source"].to_numpy() == source)
        row = {"source": source, "rows": len(positions)}
        row.update(flatten(metrics(emails["label"].to_numpy()[positions], final_scores[positions], threshold)))
        rows.append(row)
    return pd.DataFrame(rows)

def bootstrap_ci(true_labels, scores, threshold, metric="f1", repeats=1000, seed=42):
    """Calculate the 95% confidence interval (low, high) for a given metric."""
    generator = np.random.default_rng(seed)
    true_labels = np.asarray(true_labels)
    scores = np.asarray(scores)
    values = []
    for _ in range(repeats):
        picked = generator.integers(0, len(true_labels), len(true_labels))
        values.append(metrics(true_labels[picked], scores[picked], threshold)[metric])
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))

def flatten(result):
    """metrics() dict with the confusion counts moved to their own columns for CSV tables."""
    flat = {key: value for key, value in result.items() if key != "confusion"}
    for key, value in result["confusion"].items():
        flat[key] = value
    return flat