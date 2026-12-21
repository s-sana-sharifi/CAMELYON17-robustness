"""CLI entrypoint for the CAMELYON17 dataset structural and integrity audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.dataset_audit import run_dataset_audit
from src.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible structural and integrity audit of CAMELYON17."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dataset.yaml"),
        help="Path to dataset YAML config.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Path to extracted metadata.csv (overrides config).",
    )
    parser.add_argument(
        "--tar-path",
        type=Path,
        default=None,
        help="Path to camelyon17_v1.0.tar (used if --metadata-path is omitted).",
    )
    parser.add_argument(
        "--patches-root",
        type=Path,
        default=None,
        help="Optional extracted patches/ directory to verify 1-to-1 PNG integrity.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dataset_audit"),
        help="Directory where audit CSVs and audit_report.json will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config).get("dataset", {}) if args.config.is_file() else {}

    metadata_path = args.metadata_path
    tar_path = args.tar_path
    if metadata_path is None and tar_path is None:
        root_dir = Path(cfg.get("root_dir", "data/camelyon17_v1.0"))
        candidate_csv = root_dir / cfg.get("metadata_filename", "metadata.csv")
        if candidate_csv.is_file():
            metadata_path = candidate_csv
        else:
            tar_path = Path(cfg.get("tar_path", "data/camelyon17_v1.0.tar"))

    result = run_dataset_audit(
        metadata_path=metadata_path,
        tar_path=tar_path,
        patches_root=args.patches_root,
        output_dir=args.output_dir,
    )

    report = result["report"]
    print("=== Dataset Summary ===")
    for k, v in report["dataset_summary"].items():
        print(f"  {k}: {v:,}")

    print("\n=== Official WILDS Splits ===")
    print(result["tables"]["official_splits"].to_string(index=False))

    print("\n=== Tumor Probability by Center ===")
    print(result["tables"]["tumor_probability_by_center"].to_string(index=False))

    print("\n=== Consistency Issues ===")
    print(report["consistency_issues"] or "None")

    if report["image_integrity"] is not None:
        print("\n=== Image-Metadata Integrity ===")
        for k, v in report["image_integrity"].items():
            print(f"  {k}: {v}")

    print(f"\nSaved full audit outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
