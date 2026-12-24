from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # headless bakend so it works without display
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def save_h2_figures(
    mean_bal_acc_matrix,
    mean_acc_matrix,
    summary_by_condition,
    rhos,
    figures_dir,
):
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    saved = []

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        mean_bal_acc_matrix, annot=True, fmt=".3f", cmap="viridis", vmin=0.0, vmax=1.0, ax=ax
    )
    ax.set_title("H2: Mean Balanced Accuracy Matrix across Folds")
    ax.set_xlabel(r"Evaluation Correlation ($\rho_{\mathrm{eval}}$)")
    ax.set_ylabel(r"Training Correlation ($\rho_{\mathrm{train}}$)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"balanced_accuracy_matrix.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300)
        else:
            fig.savefig(p)
        saved.append(p)
    plt.close(fig)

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
    for ext in ('png', "pdf"):
        p = fig_dir / f"accuracy_matrix.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        saved.append(p)
    plt.close(fig)

    # shift degradation curves
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in rhos:
        sub = summary_by_condition[summary_by_condition["rho_train"] == r]
        if sub.empty:
            continue
        ax.plot(
            sub["rho_eval"],
            sub["mean_balanced_accuracy"],
            marker="o",
            label=rf"Train $\rho={r:.2f}$",
        )
    ax.set_title("H2: Balanced Accuracy Degradation under Correlation Shift")
    ax.set_xlabel(r"Evaluation Correlation ($\rho_{\mathrm{eval}}$)")
    ax.set_ylabel("Mean Balanced Accuracy")
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = fig_dir / f"shift_degradation.{ext}"
        if ext == "png":
            fig.savefig(out, dpi=300)
        else:
            fig.savefig(out)
        saved.append(out)
    plt.close(fig)

    return saved