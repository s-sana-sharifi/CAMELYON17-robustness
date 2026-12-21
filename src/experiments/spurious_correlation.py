"""Full H2 Spurious Correlation ERM Matrix pipeline (migrated from notebook 03)."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch.utils.data import DataLoader

from src.data.patch_dataset import PatchDataset, default_eval_transform
from src.models.probes import TumorClassifier
from src.training.engine import (
    evaluate_classifier,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    train_one_epoch,
)
from src.utils.reproducibility import (
    derive_seed,
    make_generator,
    make_worker_init_fn,
    set_seed,
    write_run_manifest,
)
from src.utils.tar_cache import extract_tar_members_to_cache, make_tar_member_from_row
from src.visualization.h2_plots import save_h2_figures


@dataclass
class H2ExperimentConfig:
    tar_path: Path
    h2_samples_dir: Path
    output_dir: Path
    cache_dir: Path | None = None
    extract_cache: bool = True
    folds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    rhos: list[float] = field(default_factory=lambda: [0.50, 0.75, 0.90, 1.00])
    centers: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    expected_rows_per_csv: int = 1000
    expected_per_center: int = 200
    expected_per_tumor: int = 500
    pretrained: bool = False
    num_classes: int = 2
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    deterministic: bool = True
    dry_run: bool = False
    device: str | None = None


def validate_h2_csv(
    csv_path: Path,
    *,
    centers: Sequence[int] = (0, 1, 2, 3, 4),
    expected_rows: int = 1000,
    expected_per_center: int = 200,
    expected_per_tumor: int = 500,
) -> pd.DataFrame:
    """Verify row counts, center balance, tumor balance, and uniqueness for an H2 CSV."""
    df = pd.read_csv(csv_path)
    if len(df) != expected_rows:
        raise ValueError(
            f"{csv_path.name} has {len(df)} rows, expected exactly {expected_rows}."
        )

    center_counts = df["center"].value_counts().to_dict()
    for c in centers:
        if center_counts.get(c, 0) != expected_per_center:
            raise ValueError(
                f"{csv_path.name} center {c} count is {center_counts.get(c, 0)}, "
                f"expected {expected_per_center}."
            )

    tumor_counts = df["tumor"].value_counts().to_dict()
    if (
        tumor_counts.get(0, 0) != expected_per_tumor
        or tumor_counts.get(1, 0) != expected_per_tumor
    ):
        raise ValueError(
            f"{csv_path.name} tumor counts invalid: {tumor_counts}, "
            f"expected {expected_per_tumor} each."
        )

    if "Unnamed: 0" in df.columns and df["Unnamed: 0"].duplicated().any():
        raise ValueError(f"{csv_path.name} contains duplicate row indices.")
    if "image_id" in df.columns and df["image_id"].duplicated().any():
        raise ValueError(f"{csv_path.name} contains duplicate image_id values.")
    if df.duplicated(subset=["patient", "node", "x_coord", "y_coord"]).any():
        raise ValueError(f"{csv_path.name} contains duplicate patch coordinates.")

    return df


def compute_per_center_metrics(
    eval_results: dict[str, Any],
    *,
    fold: int,
    rho_train: float,
    rho_eval: float,
    centers: Sequence[int] = (0, 1, 2, 3, 4),
) -> list[dict[str, Any]]:
    """Break down overall evaluation predictions into per-center accuracy metrics."""
    preds = np.asarray(eval_results["preds"])
    targets = np.asarray(eval_results["targets"])
    center_arr = np.asarray(eval_results["centers"])

    rows: list[dict[str, Any]] = []
    for c in centers:
        mask = center_arr == c
        n_c = int(mask.sum())
        if n_c == 0:
            continue
        c_preds = preds[mask]
        c_targets = targets[mask]
        c_acc = float(accuracy_score(c_targets, c_preds))
        try:
            c_bal_acc = float(balanced_accuracy_score(c_targets, c_preds))
        except Exception:
            c_bal_acc = float("nan")
        rows.append(
            {
                "fold": fold,
                "rho_train": rho_train,
                "rho_eval": rho_eval,
                "center": int(c),
                "n": n_c,
                "accuracy": c_acc,
                "balanced_accuracy": c_bal_acc,
            }
        )
    return rows


def aggregate_h2_results(
    eval_df: pd.DataFrame,
    center_df: pd.DataFrame,
    rhos: Sequence[float],
    output_dir: Path,
    figures_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Generate summary tables, pivot matrices, and publication figures."""
    mean_bal_acc_matrix = eval_df.pivot_table(
        index="rho_train", columns="rho_eval", values="balanced_accuracy", aggfunc="mean"
    )
    mean_acc_matrix = eval_df.pivot_table(
        index="rho_train", columns="rho_eval", values="accuracy", aggfunc="mean"
    )
    mean_bal_acc_matrix.to_csv(output_dir / "matrix_balanced_accuracy.csv")
    mean_acc_matrix.to_csv(output_dir / "matrix_accuracy.csv")

    summary_records = []
    for rho_train in rhos:
        for rho_eval in rhos:
            subset = eval_df[
                (eval_df["rho_train"] == rho_train) & (eval_df["rho_eval"] == rho_eval)
            ]
            if subset.empty:
                continue
            summary_records.append(
                {
                    "rho_train": rho_train,
                    "rho_eval": rho_eval,
                    "mean_accuracy": float(subset["accuracy"].mean()),
                    "std_accuracy": float(subset["accuracy"].std()),
                    "mean_balanced_accuracy": float(subset["balanced_accuracy"].mean()),
                    "std_balanced_accuracy": float(subset["balanced_accuracy"].std()),
                    "mean_loss": float(subset["loss"].mean()),
                }
            )
    summary_by_condition = pd.DataFrame(summary_records)
    summary_by_condition.to_csv(output_dir / "summary_by_condition.csv", index=False)

    center_summary = (
        center_df.groupby(["rho_train", "rho_eval", "center"])
        .agg({"accuracy": ["mean", "std"], "balanced_accuracy": ["mean", "std"]})
        .reset_index()
    )
    center_summary.to_csv(output_dir / "per_center_summary_by_condition.csv", index=False)

    save_h2_figures(
        mean_bal_acc_matrix=mean_bal_acc_matrix,
        mean_acc_matrix=mean_acc_matrix,
        summary_by_condition=summary_by_condition,
        rhos=rhos,
        figures_dir=figures_dir,
    )

    return {
        "mean_bal_acc_matrix": mean_bal_acc_matrix,
        "mean_acc_matrix": mean_acc_matrix,
        "summary_by_condition": summary_by_condition,
        "center_summary": center_summary,
    }

def _checkpoint_spec(
    cfg: H2ExperimentConfig,
    *,
    fold: int,
    rho_train: float,
    run_seed: int,
    epochs: int,
) -> dict[str, Any]:
    return {
        "architecture": "ResNet-18",
        "pretrained": cfg.pretrained,
        "num_classes": cfg.num_classes,
        "fold": fold,
        "rho_train": round(float(rho_train), 4),
        "run_seed": run_seed,
        "epochs": epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
    }
def run_spurious_correlation_experiment(cfg: H2ExperimentConfig) -> dict[str, Any]:
    """Execute the resume-safe, deterministically seeded H2 ERM matrix experiment."""
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = resolve_device(cfg.device)

    checkpoint_dir = cfg.output_dir / "checkpoints"
    figures_dir = cfg.output_dir / "figures"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_run_manifest(
        cfg.output_dir,
        experiment="spurious_correlation_h2",
        config=asdict(cfg),
        seed=cfg.seed,
        deterministic=cfg.deterministic,
    )

    active_folds = [cfg.folds[0]] if cfg.dry_run else list(cfg.folds)
    active_rhos = list(cfg.rhos[:2]) if cfg.dry_run else list(cfg.rhos)
    epochs = 1 if cfg.dry_run else cfg.epochs

    # 1. Discover and validate expected sample CSVs
    expected_csvs = [
        cfg.h2_samples_dir / f"fold_{fold}_rho_{rho:.2f}_{part}.csv"
        for fold in active_folds
        for rho in active_rhos
        for part in ("train", "val")
    ]
    missing_csvs = [p for p in expected_csvs if not p.is_file()]
    if missing_csvs:
        raise FileNotFoundError(
            f"Missing {len(missing_csvs)} expected H2 sample CSV file(s) in "
            f"{cfg.h2_samples_dir}. First missing: {missing_csvs[0]}"
        )

    integrity_records = []
    unique_tar_members: set[str] = set()
    for csv_path in expected_csvs:
        df = validate_h2_csv(
            csv_path,
            centers=cfg.centers,
            expected_rows=cfg.expected_rows_per_csv,
            expected_per_center=cfg.expected_per_center,
            expected_per_tumor=cfg.expected_per_tumor,
        )
        parts = csv_path.stem.split("_")
        integrity_records.append(
            {
                "file": csv_path.name,
                "fold": int(parts[1]),
                "rho": float(parts[3]),
                "partition": parts[4],
                "rows": len(df),
                "status": "PASS",
            }
        )
        for _, row in df.iterrows():
            unique_tar_members.add(make_tar_member_from_row(row))

    pd.DataFrame(integrity_records).to_csv(
        cfg.output_dir / "integrity_summary.csv", index=False
    )

    # 2. Optional fast local image cache
    cache_dir: Path | None = None
    if cfg.extract_cache and cfg.cache_dir is not None:
        cache_dir = cfg.cache_dir
        extracted = extract_tar_members_to_cache(
            cfg.tar_path, unique_tar_members, cache_dir
        )
        print(
            f"Local H2 cache ready: {len(unique_tar_members):,} required patches "
            f"({extracted:,} newly extracted)."
        )

    transform = default_eval_transform()
    criterion = nn.CrossEntropyLoss()

    def _make_loader(csv_path: Path, *, is_train: bool, run_seed: int) -> DataLoader:
        ds = PatchDataset(
            pd.read_csv(csv_path),
            tar_path=cfg.tar_path,
            cache_dir=cache_dir,
            transform=transform,
            target_col="tumor",
        )
        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=is_train,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
            worker_init_fn=make_worker_init_fn(run_seed),
            generator=make_generator(run_seed) if is_train else None,
        )

    # 3. Train/resume models with per-(fold, rho_train) deterministic seeding
    eval_records: list[dict[str, Any]] = []
    per_center_records: list[dict[str, Any]] = []
    history_records: list[dict[str, Any]] = []
    global_start = time.time()

    for fold in active_folds:
        for rho_train in active_rhos:
            run_seed = derive_seed(cfg.seed, "h2_erm", fold, f"{rho_train:.2f}")
            set_seed(run_seed, deterministic=cfg.deterministic)

            ckpt_path = checkpoint_dir / f"fold_{fold}_rho_train_{rho_train:.2f}.pt"
            train_csv = cfg.h2_samples_dir / f"fold_{fold}_rho_{rho_train:.2f}_train.csv"

            model = TumorClassifier(
                num_classes=cfg.num_classes,
                pretrained=cfg.pretrained,
            ).to(device)
            spec = _checkpoint_spec(
                cfg,
                fold=fold,
                rho_train=rho_train,
                run_seed=run_seed,
                epochs=epochs,
            )
            if ckpt_path.is_file():
                print(
                    f"[Resume] Fold {fold}, rho_train={rho_train:.2f} "
                    f"(seed={run_seed}) from {ckpt_path}"
                )
                payload = load_checkpoint(ckpt_path, model, device, expected_spec= spec)
                history = payload.get("history", [])
            else:
                print(
                    f"[Train]  Fold {fold}, rho_train={rho_train:.2f} "
                    f"(seed={run_seed})"
                )
                train_loader = _make_loader(train_csv, is_train=True, run_seed=run_seed)
                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=cfg.learning_rate,
                    weight_decay=cfg.weight_decay,
                )
                history = []
                for epoch in range(1, epochs + 1):
                    metrics = train_one_epoch(
                        model, train_loader, criterion, optimizer, device
                    )
                    row = {
                        "fold": fold,
                        "rho_train": rho_train,
                        "run_seed": run_seed,
                        "epoch": epoch,
                        "train_loss": metrics["loss"],
                        "train_acc": metrics["accuracy"],
                        "epoch_time_sec": metrics["time_sec"],
                    }
                    history.append(row)
                    print(
                        f"  [Fold {fold} | rho_train={rho_train:.2f}] "
                        f"Epoch {epoch}/{epochs} | Loss: {metrics['loss']:.4f} | "
                        f"Acc: {metrics['accuracy']:.4f} | Time: {metrics['time_sec']:.1f}s"
                    )
                save_checkpoint(
                    ckpt_path,
                    model,
                    metadata={
                        "fold": fold,
                        "rho_train": rho_train,
                        "run_seed": run_seed,
                        "epochs": epochs,
                        "batch_size": cfg.batch_size,
                        "learning_rate": cfg.learning_rate,
                        "weight_decay": cfg.weight_decay,
                        "architecture": "ResNet-18",
                        **spec,
                        "history": history,
                    },
                    expected_spec= spec,
                )

            history_records.extend(history)

            for rho_eval in active_rhos:
                eval_csv = cfg.h2_samples_dir / f"fold_{fold}_rho_{rho_eval:.2f}_val.csv"
                val_loader = _make_loader(eval_csv, is_train=False, run_seed=run_seed)
                eval_res = evaluate_classifier(model, val_loader, criterion, device)

                eval_records.append(
                    {
                        "fold": fold,
                        "rho_train": rho_train,
                        "rho_eval": rho_eval,
                        "run_seed": run_seed,
                        "n": eval_res["n"],
                        "loss": eval_res["loss"],
                        "accuracy": eval_res["accuracy"],
                        "balanced_accuracy": eval_res["balanced_accuracy"],
                        "checkpoint_path": str(ckpt_path),
                    }
                )
                per_center_records.extend(
                    compute_per_center_metrics(
                        eval_res,
                        fold=fold,
                        rho_train=rho_train,
                        rho_eval=rho_eval,
                        centers=cfg.centers,
                    )
                )

            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    eval_df = pd.DataFrame(eval_records)
    center_df = pd.DataFrame(per_center_records)
    history_df = pd.DataFrame(history_records)

    eval_df.to_csv(cfg.output_dir / "evaluation_results.csv", index=False)
    center_df.to_csv(cfg.output_dir / "per_center_results.csv", index=False)
    history_df.to_csv(cfg.output_dir / "training_history.csv", index=False)

    assert not eval_df.isnull().any().any(), "Evaluation results contain null values."
    expected_eval_rows = len(active_folds) * len(active_rhos) * len(active_rhos)
    assert len(eval_df) == expected_eval_rows, (
        f"Expected {expected_eval_rows} evaluation rows, got {len(eval_df)}."
    )

    summaries = aggregate_h2_results(
        eval_df=eval_df,
        center_df=center_df,
        rhos=active_rhos,
        output_dir=cfg.output_dir,
        figures_dir=figures_dir,
    )

    elapsed_min = (time.time() - global_start) / 60.0
    print(f"H2 experiment completed in {elapsed_min:.2f} min. Outputs: {cfg.output_dir}")
    return {
        "eval_df": eval_df,
        "center_df": center_df,
        "history_df": history_df,
        **summaries,
    }
def __post_init__(self) -> None:
        self.tar_path = Path(self.tar_path)
        self.h2_samples_dir = Path(self.h2_samples_dir)
        self.output_dir = Path(self.output_dir)
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)

        if self.extract_cache and self.cache_dir is None:
            raise ValueError("cache_dir must be set when extract_cache is True")
        if not self.folds or len(set(self.folds)) != len(self.folds):
            raise ValueError("folds must be non-empty and unique")
        if not self.rhos or len(set(self.rhos)) != len(self.rhos):
            raise ValueError("rhos must be non-empty and unique")
        if any(not (0.5 <= r <= 1.0) for r in self.rhos):
            raise ValueError("all rho values must lie in [0.5, 1.0]")
        if not self.centers or len(set(self.centers)) != len(self.centers):
            raise ValueError("centers must be non-empty and unique")
        if self.expected_per_center <= 0 or self.expected_per_tumor <= 0:
            raise ValueError("expected_per_center and expected_per_tumor must be positive")
        if self.expected_rows_per_csv != len(self.centers) * self.expected_per_center:
            raise ValueError("expected_rows_per_csv must equal len(centers) * expected_per_center")
        if self.expected_rows_per_csv != 2 * self.expected_per_tumor:
            raise ValueError("expected_rows_per_csv must equal 2 * expected_per_tumor")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")