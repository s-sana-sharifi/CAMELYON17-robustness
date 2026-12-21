"""CLI entrypoint for the H2 Spurious Correlation ERM Matrix experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.spurious_correlation import (
    H2ExperimentConfig,
    run_spurious_correlation_experiment,
)
from src.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the H2 Spurious Correlation ERM Matrix experiment on CAMELYON17."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/spurious_correlation.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument("--tar-path", type=Path, default=None, help="Override TAR path.")
    parser.add_argument("--h2-samples-dir", type=Path, default=None, help="Override H2 CSV dir.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override local cache dir.")
    parser.add_argument("--no-cache", action="store_true", help="Read directly from TAR.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--dry-run", action="store_true", help="Run a 1-fold, 1-epoch smoke test.")
    parser.add_argument("--device", type=str, default=None, help="Force device (cpu/cuda).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_yaml_config(args.config)
    data_cfg = raw.get("data", {})
    proto_cfg = raw.get("protocol", {})
    model_cfg = raw.get("model", {})
    train_cfg = raw.get("training", {})
    out_cfg = raw.get("output", {})

    cfg = H2ExperimentConfig(
        tar_path=args.tar_path or Path(data_cfg.get("tar_path", "data/camelyon17_v1.0.tar")),
        h2_samples_dir=args.h2_samples_dir or Path(data_cfg.get("h2_samples_dir", "results/h2_samples")),
        cache_dir=args.cache_dir or Path(data_cfg.get("cache_dir", "outputs/cache/h2_patches")),
        extract_cache=False if args.no_cache else bool(data_cfg.get("extract_cache", True)),
        folds=list(proto_cfg.get("folds", [0, 1, 2, 3, 4])),
        rhos=[float(r) for r in proto_cfg.get("rhos", [0.50, 0.75, 0.90, 1.00])],
        centers=list(proto_cfg.get("centers", [0, 1, 2, 3, 4])),
        expected_rows_per_csv=int(proto_cfg.get("expected_rows_per_csv", 1000)),
        expected_per_center=int(proto_cfg.get("expected_per_center", 200)),
        expected_per_tumor=int(proto_cfg.get("expected_per_tumor", 500)),
        pretrained=bool(model_cfg.get("pretrained", False)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        epochs=args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 5)),
        batch_size=int(train_cfg.get("batch_size", 64)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        num_workers=int(train_cfg.get("num_workers", 2)),
        seed=args.seed if args.seed is not None else int(train_cfg.get("seed", 42)),
        deterministic=bool(train_cfg.get("deterministic", True)),
        output_dir=args.output_dir or Path(out_cfg.get("dir", "outputs/h2_erm_matrix")),
        dry_run=args.dry_run,
        device=args.device,
    )

    results = run_spurious_correlation_experiment(cfg)
    print("\nMean Balanced Accuracy Matrix:")
    print(results["mean_bal_acc_matrix"])


if __name__ == "__main__":
    main()
