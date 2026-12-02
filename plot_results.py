"""
Publication-Quality Figure Generation for Pure Nested Cross-Validation Results
==============================================================================

Generates crisp, high-resolution (600 DPI) conference-ready figures:
  1. Unified Nested-CV ROC Curves (Per-Fold + Mean ± 1 SD + Pooled ROC-AUC + Zoom Inset)
  2. Multi-Model Nested-CV ROC Curves Comparison (All Nested-CV Pipelines + Zoom Inset)
  3. Unified Nested-CV Pooled Out-of-Fold Confusion Matrix (N = 569)
  4. Unified Nested-CV Outer-Fold Performance Summary (Mean ± SD + Fold Scatter)
  5. Multi-Model Nested-CV Multi-Metric Comparison (Accuracy, Precision, Recall, Spec., F1, AUC)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl

# Use non-interactive Agg backend for headless, crisp PNG rendering without GUI/Qt dependencies
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "semibold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    }
)


def plot_unified_nested_roc_curves(
    fold_roc_data: List[Dict[str, Any]],
    y_true_pooled: np.ndarray,
    y_prob_pooled: np.ndarray,
    output_path: Path,
) -> None:
    """Plot per-fold ROC curves, mean ROC ± 1 SD band, and pooled OOF ROC curve."""
    fig, ax = plt.subplots(figsize=(7.4, 6.2))

    mean_fpr = np.linspace(0.0, 1.0, 500)
    tprs_interp = []
    aucs = []
    fold_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

    for idx, item in enumerate(fold_roc_data):
        fpr = item["fpr"]
        tpr = item["tpr"]
        auc_val = float(item["auc"])
        est = str(item["estimator"]).replace("Classifier", "")

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs_interp.append(interp_tpr)
        aucs.append(auc_val)

        ax.plot(
            fpr,
            tpr,
            color=fold_colors[idx % len(fold_colors)],
            alpha=0.58,
            lw=1.5,
            label=f"Outer Fold {item['fold']} ({est}; AUC = {auc_val:.4f})",
        )

    mean_tpr = np.mean(tprs_interp, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = float(np.mean(aucs))
    sd_auc = float(np.std(aucs, ddof=1))

    std_tpr = np.std(tprs_interp, axis=0, ddof=1)
    ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - std_tpr, 0.0),
        np.minimum(mean_tpr + std_tpr, 1.0),
        color="#0b3c5d",
        alpha=0.14,
        label="± 1 SD across outer folds",
    )

    ax.plot(
        mean_fpr,
        mean_tpr,
        color="#0b3c5d",
        lw=2.6,
        label=f"Mean Nested-CV ROC (AUC = {mean_auc:.4f} ± {sd_auc:.4f})",
    )

    pooled_fpr, pooled_tpr, _ = roc_curve(y_true_pooled, y_prob_pooled)
    pooled_auc = roc_auc_score(y_true_pooled, y_prob_pooled)
    ax.plot(
        pooled_fpr,
        pooled_tpr,
        color="#d62728",
        linestyle="-.",
        lw=1.9,
        label=f"Pooled OOF ROC (AUC = {pooled_auc:.4f})",
    )

    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.2, color="#666666", label="Chance classifier")

    ax.set_xlim([-0.015, 1.01])
    ax.set_ylim([-0.015, 1.02])
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Unified Model-Selecting Nested-CV ROC Curves\n(5×5 Stratified Nested Cross-Validation)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, edgecolor="#cccccc")

    # Zoomed inset highlighting near-perfect top-left separation
    ax_inset = ax.inset_axes([0.44, 0.49, 0.35, 0.34])
    for idx, item in enumerate(fold_roc_data):
        ax_inset.plot(
            item["fpr"],
            item["tpr"],
            color=fold_colors[idx % len(fold_colors)],
            alpha=0.65,
            lw=1.3,
        )
    ax_inset.plot(mean_fpr, mean_tpr, color="#0b3c5d", lw=2.3)
    ax_inset.set_xlim(-0.004, 0.08)
    ax_inset.set_ylim(0.90, 1.005)
    ax_inset.grid(True, linestyle=":", alpha=0.5)
    ax_inset.set_title("Top-Left Zoom", fontsize=8.5, pad=3)
    ax_inset.tick_params(labelsize=7.5)
    ax.indicate_inset_zoom(ax_inset, edgecolor="#555555", alpha=0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def plot_nested_models_roc_comparison(
    all_results: List[Dict[str, Any]], output_path: Path
) -> None:
    """Compare out-of-fold ROC curves across all Nested-CV model families."""
    fig, ax = plt.subplots(figsize=(7.6, 6.2))

    colors = [
        "#0b3c5d",
        "#1f77b4",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#17becf",
        "#d62728",
    ]

    for idx, res in enumerate(all_results):
        row = res["summary_row"]
        mean_auc = row["ROC-AUC_Mean"] / 100.0
        sd_auc = row["ROC-AUC_SD"] / 100.0
        lw = 2.6 if idx == 0 else 1.85
        ls = "-" if idx == 0 else ("--" if idx in (3, 5) else "-")
        ax.plot(
            res["pooled_fpr"],
            res["pooled_tpr"],
            color=colors[idx % len(colors)],
            lw=lw,
            linestyle=ls,
            label=f"{res['label']} (Mean AUC = {mean_auc:.4f} ± {sd_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle=":", lw=1.2, color="#666666", label="Chance classifier")

    ax.set_xlim([-0.015, 1.01])
    ax.set_ylim([-0.015, 1.02])
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curves Across All Nested-CV Pipelines\n(Strictly Outer-Fold Unbiased Predictions)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, edgecolor="#cccccc", fontsize=8.3)

    ax_inset = ax.inset_axes([0.45, 0.48, 0.35, 0.34])
    for idx, res in enumerate(all_results):
        ax_inset.plot(
            res["pooled_fpr"],
            res["pooled_tpr"],
            color=colors[idx % len(colors)],
            lw=2.0 if idx == 0 else 1.4,
        )
    ax_inset.set_xlim(-0.004, 0.08)
    ax_inset.set_ylim(0.90, 1.005)
    ax_inset.grid(True, linestyle=":", alpha=0.5)
    ax_inset.set_title("Top-Left Zoom", fontsize=8.5, pad=3)
    ax_inset.tick_params(labelsize=7.5)
    ax.indicate_inset_zoom(ax_inset, edgecolor="#555555", alpha=0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def plot_unified_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Plot the pooled out-of-fold confusion matrix for the Unified Nested-CV pipeline."""
    fig, ax = plt.subplots(figsize=(5.8, 5.0))

    total_per_class = cm.sum(axis=1, keepdims=True)
    pct = (cm / total_per_class) * 100.0
    annot = np.array(
        [
            [f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        cbar_kws={"label": "Number of cases"},
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 13, "weight": "bold"},
        xticklabels=["Benign (0)", "Malignant (1)"],
        yticklabels=["Benign (0)", "Malignant (1)"],
        ax=ax,
    )

    ax.set_xlabel("Predicted class", labelpad=10)
    ax.set_ylabel("Actual class", labelpad=10)
    ax.set_title(
        "Unified Nested-CV Pooled Confusion Matrix\n(5 Outer Test Folds, N = 569, Accuracy = 98.24%)",
        pad=12,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def plot_unified_fold_metrics_summary(
    fold_df: pd.DataFrame, summary_row: Dict[str, Any], output_path: Path
) -> None:
    """Plot Mean ± SD bars and individual outer-fold scatter points for Unified Nested CV."""
    fig, ax = plt.subplots(figsize=(8.4, 5.4))

    metrics = ["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "ROC-AUC"]
    display = ["Accuracy", "Precision", "Recall\n(Sensitivity)", "Specificity", "F1-score", "ROC-AUC"]
    means = np.array([summary_row[f"{m}_Mean"] for m in metrics])
    sds = np.array([summary_row[f"{m}_SD"] for m in metrics])
    x_pos = np.arange(len(metrics))

    bar_colors = ["#0b3c5d", "#1b4f72", "#2874a6", "#2e86c1", "#3498db", "#117864"]
    bars = ax.bar(
        x_pos,
        means,
        yerr=sds,
        capsize=5,
        width=0.56,
        color=bar_colors,
        edgecolor="#1a252f",
        linewidth=0.8,
        error_kw={"elinewidth": 1.4, "ecolor": "#222222"},
        alpha=0.93,
        zorder=2,
    )

    rng = np.random.default_rng(42)
    for i, m in enumerate(metrics):
        vals = fold_df[m].to_numpy()
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(
            np.full_like(vals, x_pos[i], dtype=float) + jitter,
            vals,
            color="#ffffff",
            edgecolor="#111111",
            s=30,
            zorder=3,
            label="Individual outer folds (n = 5)" if i == 0 else None,
        )

    for bar, mean_val, sd_val in zip(bars, means, sds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_val + sd_val + 0.45,
            f"{mean_val:.2f}%\n(±{sd_val:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#111111",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(display)
    ax.set_ylim(90.0, 104.2)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        "Unified Nested Cross-Validation Outer-Fold Performance\n(Mean ± Sample SD Across 5 Stratified Outer Folds)",
        pad=26,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.55, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), frameon=True, framealpha=0.96)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def plot_nested_models_metrics_comparison(
    summary_df: pd.DataFrame, output_path: Path
) -> None:
    """Compare all Nested-CV model families across Accuracy, Precision, Recall, F1, and ROC-AUC."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    display = ["Accuracy", "Precision", "Recall\n(Sensitivity)", "F1-score", "ROC-AUC"]

    fig, ax = plt.subplots(figsize=(11.0, 5.8))

    n_models = len(summary_df)
    x = np.arange(len(metrics))
    width = 0.115
    colors = [
        "#0b3c5d",
        "#1f77b4",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#17becf",
        "#d62728",
    ]

    for idx, row in summary_df.iterrows():
        offset = (idx - (n_models - 1) / 2.0) * width
        vals = np.array([row[f"{m}_Mean"] for m in metrics], dtype=float)
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=row["Model"],
            color=colors[idx % len(colors)],
            edgecolor="#222222",
            linewidth=0.45,
            zorder=2,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.16,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
                color="#111111",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(display)
    ax.set_ylim(91.0, 102.6)
    ax.set_ylabel("Mean Outer-Fold Score (%)")
    ax.set_title(
        "Multi-Metric Comparison Across Nested Cross-Validation Pipelines",
        pad=42,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.55, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=True,
        framealpha=0.96,
        fontsize=8.3,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)
