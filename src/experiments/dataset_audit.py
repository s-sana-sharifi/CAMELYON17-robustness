"""Reproducible CAMELYON17 dataset audit pipeline (migrated from notebook 01)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.audit import (
    center_label_distribution,
    check_metadata_consistency,
    load_metadata,
    patient_structure,
    slide_structure,
    summarize_centers,
    summarize_dataset,
    summarize_labels,
    summarize_official_split_overlap,
    summarize_official_splits,
    tumor_probability_by_center,
    verify_image_metadata_integrity,
)
from src.utils.tar_cache import read_metadata_from_tar


def run_dataset_audit(
    *,
    metadata_path: str | Path | None = None,
    tar_path: str | Path | None = None,
    patches_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run structural, split, label, and optional image-file integrity checks."""
    if metadata_path is not None:
        metadata = load_metadata(metadata_path)
    elif tar_path is not None:
        metadata = read_metadata_from_tar(tar_path)
    else:
        raise ValueError("Provide either `metadata_path` or `tar_path`.")

    dataset_summary = summarize_dataset(metadata)
    official_splits = summarize_official_splits(metadata)
    center_summary = summarize_centers(metadata)
    label_summary = summarize_labels(metadata)
    center_tumor = center_label_distribution(metadata)
    tumor_prob = tumor_probability_by_center(metadata)
    patients = patient_structure(metadata)
    slides = slide_structure(metadata)
    consistency_issues = check_metadata_consistency(metadata)
    patient_split_overlap = summarize_official_split_overlap(metadata, group_col="patient")
    slide_split_overlap = summarize_official_split_overlap(metadata, group_col="slide")

    image_integrity: dict[str, Any] | None = None
    if patches_root is not None:
        image_integrity = verify_image_metadata_integrity(metadata, patches_root)

    report: dict[str, Any] = {
        "dataset_summary": dataset_summary,
        "consistency_issues": consistency_issues,
        "patient_split_overlap": patient_split_overlap,
        "slide_split_overlap": slide_split_overlap,
        "image_integrity": image_integrity,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        official_splits.to_csv(out / "official_splits.csv", index=False)
        center_summary.to_csv(out / "center_summary.csv", index=False)
        label_summary.to_csv(out / "label_summary.csv", index=False)
        center_tumor.to_csv(out / "center_label_distribution.csv", index=False)
        tumor_prob.to_csv(out / "tumor_probability_by_center.csv", index=False)
        patients.to_csv(out / "patient_structure.csv", index=False)
        slides.to_csv(out / "slide_structure.csv", index=False)
        (out / "audit_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    return {
        "report": report,
        "tables": {
            "official_splits": official_splits,
            "center_summary": center_summary,
            "label_summary": label_summary,
            "center_tumor": center_tumor,
            "tumor_probability_by_center": tumor_prob,
            "patient_structure": patients,
            "slide_structure": slides,
        },
    }
