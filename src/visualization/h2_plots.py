"""Publication-ready figures for the H2 spurious correlation experiment."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_h2_figures(
    mean_bal_acc_matrix: pd.DataFrame,
    mean_acc_matrix: pd.DataFrame,
    summary_by_condition: pd.DataFrame,
    rhos: Sequence[float],
    figures_dir: str | Path,
) -> list[Path]:
    """Generate and save H2 heatmaps and shift degradation curves (PNG + PDF)."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    saved_paths: list[Path] = []

    # 1. Balanced Accuracy Matrix Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        mean_bal_acc_matrix,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_title("H2: Mean Balanced Accuracy Matrix across Folds")
    ax.set_xlabel(r"Evaluation Correlation ($\rho_{\mathrm{eval}}$)")
    ax.set_ylabel(r"Training Correlation ($\rho_{\mathrm{train}}$)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = figures_dir / f"balanced_accuracy_matrix.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        saved_paths.append(out)
    plt.close(fig)

    # 2. Accuracy Matrix Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        mean_acc_matrix,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_title("H2: Mean Accuracy Matrix across Folds")
    ax.set_xlabel(r"Evaluation Correlation ($\rho_{\mathrm{eval}}$)")
    ax.set_ylabel(r"Training Correlation ($\rho_{\mathrm{train}}$)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = figures_dir / f"accuracy_matrix.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        saved_paths.append(out)
    plt.close(fig)

    # 3. Performance vs rho_eval curves
    fig, ax = plt.subplots(figsize=(9, 6))
    for rho_train in rhos:
        sub = summary_by_condition[summary_by_condition["rho_train"] == rho_train]
        if sub.empty:
            continue
        ax.plot(
            sub["rho_eval"],
            sub["mean_balanced_accuracy"],
            marker="o",
            label=rf"Train $\rho={rho_train:.2f}$",
        )
    ax.set_title("H2: Balanced Accuracy Degradation under Correlation Shift")
    ax.set_xlabel(r"Evaluation Correlation ($\rho_{\mathrm{eval}}$)")
    ax.set_ylabel("Mean Balanced Accuracy")
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = figures_dir / f"shift_degradation.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        saved_paths.append(out)
    plt.close(fig)

    return saved_paths
