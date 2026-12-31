import gc
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src.data.patch_dataset import PatchDataset, default_eval_transform
from src.experiments.spurious import compute_alignment
from src.models.probes import TumorClassifier
from src.training.engine import (
    resolve_device,
    train_one_epoch,
    evaluate_classifier,
    save_checkpoint,
    load_checkpoint,
)
from src.utils.reproducibility import (
    set_seed,
    derive_seed,
    make_generator,
    make_worker_init_fn,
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

    def __post_init__(self):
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


def validate_h2_csv(
    csv_path,
    *,
    centers=(0, 1, 2, 3, 4),
    expected_rows=1000,
    expected_per_center=200,
    expected_per_tumor=500,
    expected_rho=None,
    rho_tol=0.01,
):
    df = pd.read_csv(csv_path)
    if len(df) != expected_rows:
        raise ValueError(f"{csv_path.name} has {len(df)} rows, expected {expected_rows}")

    c_cnts = df["center"].value_counts().to_dict()
    for c in centers:
        if c_cnts.get(c, 0) != expected_per_center:
            raise ValueError(f"{csv_path.name} center {c} has {c_cnts.get(c, 0)}, expected {expected_per_center}")

    t_cnts = df["tumor"].value_counts().to_dict()
    if t_cnts.get(0, 0) != expected_per_tumor or t_cnts.get(1, 0) != expected_per_tumor:
        raise ValueError(f"{csv_path.name} bad tumor counts: {t_cnts}")

    if "Unnamed: 0" in df.columns and df["Unnamed: 0"].duplicated().any():
        raise ValueError(f"{csv_path.name} has duplicate row indices")
    if "image_id" in df.columns and df["image_id"].duplicated().any():
        raise ValueError(f"{csv_path.name} has duplicate image_id values")
    if df.duplicated(subset=["patient", "node", "x_coord", "y_coord"]).any():
        raise ValueError(f"{csv_path.name} has duplicate patch coords")

    if expected_rho is not None:
        got_rho = compute_alignment(df)
        if abs(got_rho - expected_rho) > rho_tol:
            raise ValueError(f"{csv_path.name} alignment={got_rho:.3f}, expected ~{expected_rho:.2f}")

    return df


def compute_per_center_metrics(eval_results, *, fold, rho_train, rho_eval, centers=(0, 1, 2, 3, 4)):
    preds = np.asarray(eval_results["preds"])
    targets = np.asarray(eval_results["targets"])
    c_arr = np.asarray(eval_results["centers"])

    rows = []
    for c in centers:
        m = c_arr == c
        n_c = int(m.sum())
        if n_c == 0:
            continue
        c_preds = preds[m]
        c_targs = targets[m]
        c_acc = float(accuracy_score(c_targs, c_preds))
        # balanced_accuracy can blow up if only one class shows up
        try:
            c_bal = float(balanced_accuracy_score(c_targs, c_preds))
        except Exception:
            c_bal = float("nan")
        rows.append(
            {
                "fold": fold,
                "rho_train": rho_train,
                "rho_eval": rho_eval,
                "center": int(c),
                "n": n_c,
                "accuracy": c_acc,
                "balanced_accuracy": c_bal,
            }
        )
    return rows


def aggregate_h2_results(eval_df, center_df, rhos, output_dir, figures_dir):
    bal_mat = eval_df.pivot_table(
        index="rho_train", columns="rho_eval", values="balanced_accuracy", aggfunc="mean"
    )
    acc_mat = eval_df.pivot_table(
        index="rho_train", columns="rho_eval", values="accuracy", aggfunc="mean"
    )
    bal_mat.to_csv(output_dir / "matrix_balanced_accuracy.csv")
    acc_mat.to_csv(output_dir / "matrix_accuracy.csv")

    recs = []
    for r_tr in rhos:
        for r_ev in rhos:
            sub = eval_df[(eval_df["rho_train"] == r_tr) & (eval_df["rho_eval"] == r_ev)]
            if sub.empty:
                continue
            recs.append(
                {
                    "rho_train": r_tr,
                    "rho_eval": r_ev,
                    "mean_accuracy": float(sub["accuracy"].mean()),
                    "std_accuracy": float(sub["accuracy"].std()),
                    "mean_balanced_accuracy": float(sub["balanced_accuracy"].mean()),
                    "std_balanced_accuracy": float(sub["balanced_accuracy"].std()),
                    "mean_loss": float(sub["loss"].mean()),
                }
            )
    cond_df = pd.DataFrame(recs)
    cond_df.to_csv(output_dir / "summary_by_condition.csv", index=False)

    center_sum = (
        center_df.groupby(["rho_train", "rho_eval", "center"])
        .agg({"accuracy": ["mean", "std"], "balanced_accuracy": ["mean", "std"]})
        .reset_index()
    )
    center_sum.to_csv(output_dir / "per_center_summary_by_condition.csv", index=False)

    save_h2_figures(
        mean_bal_acc_matrix=bal_mat,
        mean_acc_matrix=acc_mat,
        summary_by_condition=cond_df,
        rhos=rhos,
        figures_dir=figures_dir,
    )

    out = {
        "mean_bal_acc_matrix": bal_mat,
        "mean_acc_matrix": acc_mat,
        "summary_by_condition": cond_df,
        "center_summary": center_sum,
    }
    return out


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _checkpoint_spec(cfg, *, fold, rho_train, run_seed, epochs, train_csv):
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
        "train_csv_sha256": _file_sha256(train_csv),
    }


def run_spurious_correlation_experiment(cfg):
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = resolve_device(cfg.device)

    ckpt_dir = cfg.output_dir / "checkpoints"
    fig_dir = cfg.output_dir / "figures"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    write_run_manifest(
        cfg.output_dir,
        experiment="spurious_correlation_h2",
        config=asdict(cfg),
        seed=cfg.seed,
        deterministic=cfg.deterministic,
    )

    if cfg.dry_run:
        active_folds = [cfg.folds[0]]
        active_rhos = list(cfg.rhos[:2])
        epochs = 1
    else:
        active_folds = list(cfg.folds)
        active_rhos = list(cfg.rhos)
        epochs = cfg.epochs

    csvs = [
        cfg.h2_samples_dir / f"fold_{f}_rho_{r:.2f}_{part}.csv"
        for f in active_folds
        for r in active_rhos
        for part in ("train", "val")
    ]
    missing = [p for p in csvs if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} H2 csv(s) in {cfg.h2_samples_dir}, first: {missing[0]}")

    int_recs = []
    tar_members = set()
    pats_by_fold = {}
    for p in csvs:
        parts = p.stem.split("_")
        f_id = int(parts[1])
        rho_val = float(parts[3])
        part_name = parts[4]

        df = validate_h2_csv(
            p,
            centers=cfg.centers,
            expected_rows=cfg.expected_rows_per_csv,
            expected_per_center=cfg.expected_per_center,
            expected_per_tumor=cfg.expected_per_tumor,
            expected_rho=rho_val,
        )
        pats_by_fold.setdefault((f_id, part_name), set()).update(df["patient"].unique())

        int_recs.append(
            {
                "file": p.name,
                "fold": f_id,
                "rho": rho_val,
                "partition": part_name,
                "rows": len(df),
                "status": "PASS",
            }
        )
        for _, row in df.iterrows():
            tar_members.add(make_tar_member_from_row(row))

    for f_id in active_folds:
        tr_p = pats_by_fold.get((f_id, "train"), set())
        va_p = pats_by_fold.get((f_id, "val"), set())
        ovlp = tr_p & va_p
        if ovlp:
            raise ValueError(f"patient leakage in fold {f_id}: {len(ovlp)} shared patients")

    pd.DataFrame(int_recs).to_csv(cfg.output_dir / "integrity_summary.csv", index=False)

    cache_dir = None
    if cfg.extract_cache and cfg.cache_dir is not None:
        cache_dir = cfg.cache_dir
        n_ext = extract_tar_members_to_cache(cfg.tar_path, tar_members, cache_dir)
        print(f"H2 cache ready: {len(tar_members):,} patches ({n_ext:,} newly extracted)")

    tfm = default_eval_transform()
    crit = nn.CrossEntropyLoss()

    def _make_loader(csv_path, *, is_train, run_seed):
        ds = PatchDataset(
            pd.read_csv(csv_path),
            tar_path=cfg.tar_path,
            cache_dir=cache_dir,
            transform=tfm,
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

    eval_recs = []
    center_recs = []
    hist_recs = []
    t0 = time.time()

    for fold in active_folds:
        for rho_train in active_rhos:
            run_seed = derive_seed(cfg.seed, "h2_erm", fold, f"{rho_train:.2f}")
            set_seed(run_seed, deterministic=cfg.deterministic)

            ckpt_path = ckpt_dir / f"fold_{fold}_rho_train_{rho_train:.2f}.pt"
            train_csv = cfg.h2_samples_dir / f"fold_{fold}_rho_{rho_train:.2f}_train.csv"

            model = TumorClassifier(num_classes=cfg.num_classes, pretrained=cfg.pretrained).to(device)
            spec = _checkpoint_spec(
                cfg,
                fold=fold,
                rho_train=rho_train,
                run_seed=run_seed,
                epochs=epochs,
                train_csv=train_csv,
            )

            # reuse ckpt if it alredy exists
            if ckpt_path.is_file():
                print(f"[resume] fold={fold} rho_train={rho_train:.2f} seed={run_seed} <- {ckpt_path}")
                payload = load_checkpoint(ckpt_path, model, device, expected_spec=spec)
                history = payload.get("history", [])
            else:
                print(f"[train] fold={fold} rho_train={rho_train:.2f} seed={run_seed}")
                tr_loader = _make_loader(train_csv, is_train=True, run_seed=run_seed)
                opt = torch.optim.Adam(
                    model.parameters(),
                    lr=cfg.learning_rate,
                    weight_decay=cfg.weight_decay,
                )
                history = []
                for ep in range(1, epochs + 1):
                    m = train_one_epoch(model, tr_loader, crit, opt, device)
                    row = {
                        "fold": fold,
                        "rho_train": rho_train,
                        "run_seed": run_seed,
                        "epoch": ep,
                        "train_loss": m["loss"],
                        "train_acc": m["accuracy"],
                        "epoch_time_sec": m["time_sec"],
                    }
                    history.append(row)
                    print(
                        f"  fold {fold} rho={rho_train:.2f} | ep {ep}/{epochs} "
                        f"loss={m['loss']:.4f} acc={m['accuracy']:.4f} ({m['time_sec']:.1f}s)"
                    )
                save_checkpoint(
                    ckpt_path,
                    model,
                    metadata={**spec, "history": history},
                    expected_spec=spec,
                )

            hist_recs.extend(history)

            for rho_eval in active_rhos:
                eval_csv = cfg.h2_samples_dir / f"fold_{fold}_rho_{rho_eval:.2f}_val.csv"
                va_loader = _make_loader(eval_csv, is_train=False, run_seed=run_seed)
                ev = evaluate_classifier(model, va_loader, crit, device)

                eval_recs.append(
                    {
                        "fold": fold,
                        "rho_train": rho_train,
                        "rho_eval": rho_eval,
                        "run_seed": run_seed,
                        "n": ev["n"],
                        "loss": ev["loss"],
                        "accuracy": ev["accuracy"],
                        "balanced_accuracy": ev["balanced_accuracy"],
                        "checkpoint_path": str(ckpt_path),
                    }
                )
                center_recs.extend(
                    compute_per_center_metrics(
                        ev,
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

    eval_df = pd.DataFrame(eval_recs)
    center_df = pd.DataFrame(center_recs)
    hist_df = pd.DataFrame(hist_recs)

    eval_df.to_csv(cfg.output_dir / "evaluation_results.csv", index=False)
    center_df.to_csv(cfg.output_dir / "per_center_results.csv", index=False)
    hist_df.to_csv(cfg.output_dir / 'training_history.csv', index=False)

    assert not eval_df.isnull().any().any(), "null values in eval_df"
    n_expected = len(active_folds) * len(active_rhos) * len(active_rhos)
    assert len(eval_df) == n_expected, f"expected {n_expected} eval rows, got {len(eval_df)}"

    sums = aggregate_h2_results(
        eval_df=eval_df,
        center_df=center_df,
        rhos=active_rhos,
        output_dir=cfg.output_dir,
        figures_dir=fig_dir,
    )

    mins = (time.time() - t0) / 60.0
    print(f"H2 done in {mins:.2f} min -> {cfg.output_dir}")
    return {
        "eval_df": eval_df,
        "center_df": center_df,
        "history_df": hist_df,
        **sums,
    }