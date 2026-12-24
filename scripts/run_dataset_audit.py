import argparse
from pathlib import Path

from src.utils.config import load_yaml_config
from src.experiments.dataset_audit import run_dataset_audit


def parse_args():
    p = argparse.ArgumentParser(description="CAMELYON17 dataset audit")
    p.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    p.add_argument("--metadata-path", type=Path, default=None)
    p.add_argument("--tar-path", type=Path, default=None)
    p.add_argument(
        "--patches-root",
        type=Path,
        default=None,
        help="optional patches dir to check pngs against metadata",
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/dataset_audit"))
    return p.parse_args()


def main():
    args = parse_args()

    if args.config.is_file():
        cfg = load_yaml_config(args.config).get("dataset", {})
    else:
        cfg = {}

    meta_path = args.metadata_path
    tar_path = args.tar_path

    # fall back to tar if metadata.csv isnt extracted yet
    if meta_path is None and tar_path is None:
        root_dir = Path(cfg.get("root_dir", "data/camelyon17_v1.0"))
        cand = root_dir / cfg.get('metadata_filename', "metadata.csv")
        if cand.is_file():
            meta_path = cand
        else:
            tar_path = Path(cfg.get("tar_path", "data/camelyon17_v1.0.tar"))

    res = run_dataset_audit(
        metadata_path=meta_path,
        tar_path=tar_path,
        patches_root=args.patches_root,
        output_dir=args.output_dir,
    )

    rep = res["report"]
    print("Dataset sumary:")
    for k, v in rep["dataset_summary"].items():
        print(f"  {k}: {v:,}")

    print("\nOfficial WILDS splits:")
    print(res["tables"]["official_splits"].to_string(index=False))

    print("\nTumor prob by center:")
    print(res["tables"]["tumor_probability_by_center"].to_string(index=False))

    print("\nConsistency issues:")
    print(rep["consistency_issues"] or "None")

    if rep["image_integrity"] is not None:
        print("\nImage-metadata integrity:")
        for k, v in rep["image_integrity"].items():
            print(f"  {k}: {v}")

    print(f"\nSaved audit outputs to {args.output_dir}")


if __name__ == "__main__":
    main()