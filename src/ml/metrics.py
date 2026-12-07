"""Shared classification metrics and evaluation plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(
    y_true: Any,
    y_pred: Any,
    y_prob: Any,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 6),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 6),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 6),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 6),
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Plot and save a single annotated 2x2 confusion matrix."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred Normal (0)", "Pred Failure (1)"],
        yticklabels=["True Normal (0)", "True Failure (1)"],
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: list[float] | np.ndarray,
    title: str,
    out_path: Path,
    top_n: int = 15,
) -> None:
    """Plot horizontal bar chart of top feature importances."""
    pairs = sorted(
        zip(feature_names, [float(v) for v in importances], strict=True),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]
    names = [p[0] for p in reversed(pairs)]
    vals = [p[1] for p in reversed(pairs)]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    sns.barplot(x=vals, y=names, hue=names, palette="viridis", legend=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison_curves(
    model_probs: dict[str, np.ndarray],
    y_true: Any,
    out_path: Path,
) -> None:
    """Plot ROC and Precision-Recall comparison curves across candidate models."""
    y_true_arr = np.asarray(y_true, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true_arr, probs)
        roc_val = roc_auc_score(y_true_arr, probs)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (ROC-AUC={roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_true_arr, probs)
        pr_val = average_precision_score(y_true_arr, probs)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC={pr_val:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Test ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_pos = float(y_true_arr.mean())
    axes[1].axhline(baseline_pos, color="k", linestyle="--", alpha=0.5, label=f"No-Skill ({baseline_pos:.3f})")
    axes[1].set_title("Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison_confusion_matrices(
    model_preds: dict[str, np.ndarray],
    y_true: Any,
    out_path: Path,
) -> None:
    """Plot side-by-side test confusion matrices for all compared models."""
    y_true_arr = np.asarray(y_true, dtype=int)
    fig, axes = plt.subplots(1, len(model_preds), figsize=(5 * len(model_preds), 4.4))
    if len(model_preds) == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, model_preds.items(), strict=True):
        cm = confusion_matrix(y_true_arr, preds, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal (0)", "Failure (1)"],
            yticklabels=["Normal (0)", "Failure (1)"],
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Held-Out Test Confusion Matrices", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
