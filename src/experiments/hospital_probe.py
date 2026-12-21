"""5-fold patient-grouped Hospital Probe experiment (migrated from notebook 02)."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from src.data.patch_dataset import PatchDataset, default_eval_transform
from src.data.sampling import sample_patches_by_patient
from src.models.probes import HospitalProbe
from src.training.engine import evaluate_classifier, resolve_device, train_one_epoch
from src.utils.reproducibility import (
    derive_seed,
    make_generator,
    make_worker_init_fn,
    set_seed,
    write_run_manifest,
)
from src.utils.tar_cache import (
    extract_tar_members_to_cache,
    make_tar_member_from_row,
    read_metadata_from_tar,
)


@dataclass
class HospitalProbeConfig:
    tar_path: Path
    output_dir: Path
    cache_dir: Path | None = None
    extract_cache: bool = True
    samples_per_patient: int = 500
    n_splits: int = 5
    num_centers: int = 5
    pretrained: bool = True
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    deterministic: bool = True
    device: str | None = None


def run_hospital_probe(cfg: HospitalProbeConfig) -> dict[str, Any]:
    """Train and evaluate a 5-fold patient-grouped ResNet-18 hospital classifier."""
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = resolve_device(cfg.device)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    write_run_manifest(
        cfg.output_dir,
        experiment="hospital_probe_h1",
        config=asdict(cfg),
        seed=cfg.seed,
        deterministic=cfg.deterministic,
    )

    metadata = read_metadata_from_tar(cfg.tar_path)
    probe_metadata = sample_patches_by_patient(
        metadata,
        n_samples=cfg.samples_per_patient,
        seed=cfg.seed,
    ).reset_index(drop=True)

    cache_dir: Path | None = None
    if cfg.extract_cache and cfg.cache_dir is not None:
        cache_dir = cfg.cache_dir
        members = [make_tar_member_from_row(row) for _, row in probe_metadata.iterrows()]
        extracted = extract_tar_members_to_cache(cfg.tar_path, members, cache_dir)
        print(f"Local patch cache ready ({extracted:,} newly extracted).")

    transform = default_eval_transform()
    gkf = GroupKFold(n_splits=cfg.n_splits)
    folds = list(
        gkf.split(
            X=np.zeros(len(probe_metadata)),
            groups=probe_metadata["patient"].to_numpy(),
        )
    )

    fold_results: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        fold_seed = derive_seed(cfg.seed, "hospital_probe", fold_id)
        set_seed(fold_seed, deterministic=cfg.deterministic)

        train_df = probe_metadata.iloc[train_idx].reset_index(drop=True)
        val_df = probe_metadata.iloc[val_idx].reset_index(drop=True)

        assert set(train_df["patient"]).isdisjoint(set(val_df["patient"])), (
            f"Patient leakage detected in fold {fold_id}."
        )

        print(
            f"\n{'=' * 60}\n"
            f"FOLD {fold_id}/{cfg.n_splits} (seed={fold_seed}) | "
            f"train={len(train_df):,} ({train_df['patient'].nunique()} patients) | "
            f"val={len(val_df):,} ({val_df['patient'].nunique()} patients)\n"
            f"{'=' * 60}"
        )

        train_ds = PatchDataset(
            train_df,
            tar_path=cfg.tar_path,
            cache_dir=cache_dir,
            transform=transform,
            target_col="center",
        )
        val_ds = PatchDataset(
            val_df,
            tar_path=cfg.tar_path,
            cache_dir=cache_dir,
            transform=transform,
            target_col="center",
        )

        worker_fn = make_worker_init_fn(fold_seed)

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
            worker_init_fn=worker_fn,
            generator=make_generator(fold_seed),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
            worker_init_fn=worker_fn,
        )

        model = HospitalProbe(
            num_centers=cfg.num_centers,
            pretrained=cfg.pretrained,
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        val_metrics: dict[str, Any] = {}
        for epoch in range(1, cfg.epochs + 1):
            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = evaluate_classifier(model, val_loader, criterion, device)

            history_rows.append(
                {
                    "fold": fold_id,
                    "fold_seed": fold_seed,
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_acc": train_metrics["accuracy"],
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["accuracy"],
                    "val_bal_acc": val_metrics["balanced_accuracy"],
                    "epoch_time_sec": train_metrics["time_sec"],
                }
            )
            print(
                f"Epoch {epoch}/{cfg.epochs} | time={train_metrics['time_sec']:.1f}s | "
                f"train_loss={train_metrics['loss']:.4f} | train_acc={train_metrics['accuracy']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
                f"val_bal_acc={val_metrics['balanced_accuracy']:.4f}"
            )

        labels = list(range(cfg.num_centers))
        cm = confusion_matrix(val_metrics["targets"], val_metrics["preds"], labels=labels)
        cls_report = classification_report(
            val_metrics["targets"],
            val_metrics["preds"],
            labels=labels,
            target_names=[f"Center {c}" for c in labels],
            output_dict=True,
            zero_division=0,
        )

        fold_results.append(
            {
                "fold": fold_id,
                "fold_seed": fold_seed,
                "accuracy": val_metrics["accuracy"],
                "balanced_accuracy": val_metrics["balanced_accuracy"],
                "confusion_matrix": cm.tolist(),
                "classification_report": cls_report,
            }
        )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    accs = np.array([r["accuracy"] for r in fold_results], dtype=float)
    bal_accs = np.array([r["balanced_accuracy"] for r in fold_results], dtype=float)

    summary = {
        "n_splits": cfg.n_splits,
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "balanced_accuracy_mean": float(bal_accs.mean()),
        "balanced_accuracy_std": float(bal_accs.std(ddof=1)) if len(bal_accs) > 1 else 0.0,
        "folds": fold_results,
    }

    pd.DataFrame(history_rows).to_csv(cfg.output_dir / "training_history.csv", index=False)
    pd.DataFrame(
        [
            {
                "fold": r["fold"],
                "fold_seed": r["fold_seed"],
                "accuracy": r["accuracy"],
                "balanced_accuracy": r["balanced_accuracy"],
            }
            for r in fold_results
        ]
    ).to_csv(cfg.output_dir / "fold_results.csv", index=False)
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
def __post_init__(self) -> None:
        self.tar_path = Path(self.tar_path)
        self.output_dir = Path(self.output_dir)
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)

        if self.extract_cache and self.cache_dir is None:
            raise ValueError("cache_dir must be set when extract_cache is True")
        if self.samples_per_patient <= 0:
            raise ValueError("samples_per_patient must be positive")
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if self.num_centers < 2:
            raise ValueError("num_centers must be at least 2")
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