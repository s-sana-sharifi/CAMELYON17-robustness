import argparse
from pathlib import Path

from src.utils.config import load_yaml_config
from src.experiments.hospital_probe import HospitalProbeConfig, run_hospital_probe


def parse_args():
    parser = argparse.ArgumentParser(description="5-fold ResNet-18 hospital probe (H1)")
    parser.add_argument("--config", type=Path, default=Path("configs/hospital_probe.yaml"))
    parser.add_argument("--tar-path", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true", help="read patches straight from tar")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    raw = load_yaml_config(args.config)
    data_cfg = raw.get("data", {})
    model_cfg = raw.get("model", {})
    train_cfg = raw.get("training", {})
    out_cfg = raw.get('output', {})

    if args.no_cache:
        use_cache = False
    else:
        use_cache = bool(data_cfg.get("extract_cache", True))

    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 5))
    bs = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 64))
    seed = args.seed if args.seed is not None else int(train_cfg.get("seed", 42))

    # let cli args override yaml defaults
    cfg = HospitalProbeConfig(
        tar_path=args.tar_path or Path(data_cfg.get("tar_path", "data/camelyon17_v1.0.tar")),
        cache_dir=args.cache_dir or Path(data_cfg.get("cache_dir", "outputs/cache/hospital_probe_patches")),
        extract_cache=use_cache,
        samples_per_patient=int(data_cfg.get("samples_per_patient", 500)),
        n_splits=int(data_cfg.get("n_splits", 5)),
        num_centers=int(model_cfg.get("num_centers", 5)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        epochs=epochs,
        batch_size=bs,
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        num_workers=int(train_cfg.get("num_workers", 2)),
        seed=seed,
        deterministic=bool(train_cfg.get("deterministic", True)),
        output_dir=args.output_dir or Path(out_cfg.get("dir", "outputs/hospital_probe")),
        device=args.device,
    )

    res = run_hospital_probe(cfg)
    print("\n--- 5-fold hospital probe summary ---")
    print(f"acc: {res['accuracy_mean']:.4f} +/- {res['accuracy_std']:.4f}")
    print(f"bal_acc: {res['balanced_accuracy_mean']:.4f} +/- {res['balanced_accuracy_std']:.4f}")


if __name__ == "__main__":
    main()