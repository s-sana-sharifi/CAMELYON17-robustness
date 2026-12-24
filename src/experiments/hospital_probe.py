import gc
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, classification_report

from src.data.sampling import sample_patches_by_patient
from src.data.patch_dataset import PatchDataset, default_eval_transform
from src.models.probes import HospitalProbe
from src.training.engine import resolve_device, train_one_epoch, evaluate_classifier
from src.utils.reproducibility import (
    set_seed,
    derive_seed,
    make_generator,
    make_worker_init_fn,
    write_run_manifest,
)
from src.utils.tar_cache import (
    read_metadata_from_tar,
    make_tar_member_from_row,
    extract_tar_members_to_cache,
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

    def __post_init__(self):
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


def run_hospital_probe(cfg):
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

    meta = read_metadata_from_tar(cfg.tar_path)
    probe_df = sample_patches_by_patient(
        meta,
        n_samples=cfg.samples_per_patient,
        seed=cfg.seed,
    ).reset_index(drop=True)

    cache_dir = None
    if cfg.extract_cache and cfg.cache_dir is not None:
        cache_dir = cfg.cache_dir
        members = [make_tar_member_from_row(r) for _, r in probe_df.iterrows()]
        n_ext = extract_tar_members_to_cache(cfg.tar_path, members, cache_dir)
        print(f"patch cache ready ({n_ext:,} newly extracted)")

    tfm = default_eval_transform()
    gkf = GroupKFold(n_splits=cfg.n_splits)
    folds = list(gkf.split(X=np.zeros(len(probe_df)), groups=probe_df["patient"].to_numpy()))

    fold_res = []
    hist_rows = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
        f_seed = derive_seed(cfg.seed, "hospital_probe", fold_id)
        set_seed(f_seed, deterministic=cfg.deterministic)

        tr_df = probe_df.iloc[tr_idx].reset_index(drop=True)
        va_df = probe_df.iloc[va_idx].reset_index(drop=True)

        assert set(tr_df["patient"]).isdisjoint(set(va_df["patient"])), f"patient leakage in fold {fold_id}"

        print(
            f"\n--- fold {fold_id}/{cfg.n_splits} (seed={f_seed}) | "
            f"train={len(tr_df):,} ({tr_df['patient'].nunique()} pats) | "
            f"val={len(va_df):,} ({va_df['patient'].nunique()} pats) ---"
        )

        tr_ds = PatchDataset(
            tr_df,
            tar_path=cfg.tar_path,
            cache_dir=cache_dir,
            transform=tfm,
            target_col="center",
        )
        va_ds = PatchDataset(
            va_df,
            tar_path=cfg.tar_path,
            cache_dir=cache_dir,
            transform=tfm,
            target_col='center',
        )

        w_fn = make_worker_init_fn(f_seed)
        pin = device.type == "cuda"
        persist = cfg.num_workers > 0

        tr_loader = DataLoader(
            tr_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=persist,
            worker_init_fn=w_fn,
            generator=make_generator(f_seed),
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=persist,
            worker_init_fn=w_fn,
        )

        model = HospitalProbe(num_centers=cfg.num_centers, pretrained=cfg.pretrained).to(device)
        crit = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

        val_m = {}
        for ep in range(1, cfg.epochs + 1):
            tr_m = train_one_epoch(model, tr_loader, crit, opt, device)
            val_m = evaluate_classifier(model, va_loader, crit, device)

            hist_rows.append(
                {
                    "fold": fold_id,
                    "fold_seed": f_seed,
                    "epoch": ep,
                    "train_loss": tr_m["loss"],
                    "train_acc": tr_m["accuracy"],
                    "val_loss": val_m["loss"],
                    "val_acc": val_m["accuracy"],
                    "val_bal_acc": val_m["balanced_accuracy"],
                    "epoch_time_sec": tr_m["time_sec"],
                }
            )
            print(
                f"ep {ep}/{cfg.epochs} ({tr_m['time_sec']:.1f}s) | "
                f"tr_loss={tr_m['loss']:.4f} tr_acc={tr_m['accuracy']:.4f} | "
                f"val_loss={val_m['loss']:.4f} val_acc={val_m['accuracy']:.4f} bal={val_m['balanced_accuracy']:.4f}"
            )

        labels = list(range(cfg.num_centers))
        cm = confusion_matrix(val_m["targets"], val_m["preds"], labels=labels)
        cls_rep = classification_report(
            val_m["targets"],
            val_m["preds"],
            labels=labels,
            target_names=[f"Center {c}" for c in labels],
            output_dict=True,
            zero_division=0,
        )

        fold_res.append(
            {
                "fold": fold_id,
                "fold_seed": f_seed,
                "accuracy": val_m["accuracy"],
                "balanced_accuracy": val_m["balanced_accuracy"],
                "confusion_matrix": cm.tolist(),
                "classification_report": cls_rep,
            }
        )

        # free vram betwen folds
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    accs = np.array([r["accuracy"] for r in fold_res], dtype=float)
    bal_accs = np.array([r["balanced_accuracy"] for r in fold_res], dtype=float)

    if len(accs) > 1:
        acc_std = float(accs.std(ddof=1))
        bal_std = float(bal_accs.std(ddof=1))
    else:
        acc_std = 0.0
        bal_std = 0.0

    summary = {
        "n_splits": cfg.n_splits,
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": acc_std,
        "balanced_accuracy_mean": float(bal_accs.mean()),
        "balanced_accuracy_std": bal_std,
        "folds": fold_res,
    }

    pd.DataFrame(hist_rows).to_csv(cfg.output_dir / "training_history.csv", index=False)
    flat_folds = [
        {
            "fold": r["fold"],
            "fold_seed": r["fold_seed"],
            "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"],
        }
        for r in fold_res
    ]
    pd.DataFrame(flat_folds).to_csv(cfg.output_dir / "fold_results.csv", index=False)
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary