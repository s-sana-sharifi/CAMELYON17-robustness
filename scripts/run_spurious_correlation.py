import argparse
from pathlib import Path

from src.utils.config import load_yaml_config
from src.experiments.spurious_correlation import H2ExperimentConfig, run_spurious_correlation_experiment


def parse_args():
    p = argparse.ArgumentParser(description="H2 spurious correlation ERM matrix")
    p.add_argument("--config", type=Path, default=Path("configs/spurious_correlation.yaml"))
    p.add_argument("--tar-path", type=Path, default=None)
    p.add_argument("--h2-samples-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--no-cache", action="store_true", help="skip local patch cache")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="1 fold, 1 epoch quick check")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    raw = load_yaml_config(args.config)
    data_cfg = raw.get("data", {})
    proto_cfg = raw.get("protocol", {})
    model_cfg = raw.get("model", {})
    train_cfg = raw.get('training', {})
    out_cfg = raw.get("output", {})

    # cli flags overide yaml values when provided
    extract_cache = False if args.no_cache else bool(data_cfg.get("extract_cache", True))
    rhos = [float(r) for r in proto_cfg.get("rhos", [0.5, 0.75, 0.9, 1.0])]

    if args.epochs is not None:
        epochs = args.epochs
    else:
        epochs = int(train_cfg.get("epochs", 5))

    if args.seed is not None:
        seed = args.seed
    else:
        seed = int(train_cfg.get("seed", 42))

    cfg = H2ExperimentConfig(
        tar_path=args.tar_path or Path(data_cfg.get("tar_path", "data/camelyon17_v1.0.tar")),
        h2_samples_dir=args.h2_samples_dir or Path(data_cfg.get("h2_samples_dir", "results/h2_samples")),
        cache_dir=args.cache_dir or Path(data_cfg.get("cache_dir", "outputs/cache/h2_patches")),
        extract_cache=extract_cache,
        folds=list(proto_cfg.get("folds", [0, 1, 2, 3, 4])),
        rhos=rhos,
        centers=list(proto_cfg.get("centers", [0, 1, 2, 3, 4])),
        expected_rows_per_csv=int(proto_cfg.get("expected_rows_per_csv", 1000)),
        expected_per_center=int(proto_cfg.get("expected_per_center", 200)),
        expected_per_tumor=int(proto_cfg.get("expected_per_tumor", 500)),
        pretrained=bool(model_cfg.get("pretrained", False)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        epochs=epochs,
        batch_size=int(train_cfg.get("batch_size", 64)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        num_workers=int(train_cfg.get("num_workers", 2)),
        seed=seed,
        deterministic=bool(train_cfg.get("deterministic", True)),
        output_dir=args.output_dir or Path(out_cfg.get("dir", "outputs/h2_erm_matrix")),
        dry_run=args.dry_run,
        device=args.device,
    )

    out = run_spurious_correlation_experiment(cfg)
    mat = out["mean_bal_acc_matrix"]
    print("\nMean balanced accuracy matrix:")
    print(mat)


if __name__ == "__main__":
    main()