"""CLI entrypoint for the 5-fold patient-grouped Hospital Probe experiment (H1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.hospital_probe import HospitalProbeConfig, run_hospital_probe
from src.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-fold patient-grouped ResNet-18 hospital probe on CAMELYON17."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/hospital_probe.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument("--tar-path", type=Path, default=None, help="Override TAR path.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override local cache dir.")
    parser.add_argument("--no-cache", action="store_true", help="Read directly from TAR.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--device", type=str, default=None, help="Force device (cpu/cuda).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_yaml_config(args.config)
    data_cfg = raw.get("data", {})
    model_cfg = raw.get("model", {})
    train_cfg = raw.get("training", {})
    out_cfg = raw.get("output", {})

    cfg = HospitalProbeConfig(
        tar_path=args.tar_path or Path(data_cfg.get("tar_path", "data/camelyon17_v1.0.tar")),
        cache_dir=args.cache_dir or Path(data_cfg.get("cache_dir", "outputs/cache/hospital_probe_patches")),
        extract_cache=False if args.no_cache else bool(data_cfg.get("extract_cache", True)),
        samples_per_patient=int(data_cfg.get("samples_per_patient", 500)),
        n_splits=int(data_cfg.get("n_splits", 5)),
        num_centers=int(model_cfg.get("num_centers", 5)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        epochs=args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 5)),
        batch_size=args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 64)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        num_workers=int(train_cfg.get("num_workers", 2)),
        seed=args.seed if args.seed is not None else int(train_cfg.get("seed", 42)),
        deterministic=bool(train_cfg.get("deterministic", True)),
        output_dir=args.output_dir or Path(out_cfg.get("dir", "outputs/hospital_probe")),
        device=args.device,
    )

    summary = run_hospital_probe(cfg)
    print("\n" + "=" * 60)
    print("5-FOLD HOSPITAL PROBE SUMMARY")
    print("=" * 60)
    print(f"Accuracy:          {summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}")
    print(f"Balanced Accuracy: {summary['balanced_accuracy_mean']:.4f} +/- {summary['balanced_accuracy_std']:.4f}")


if __name__ == "__main__":
    main()
