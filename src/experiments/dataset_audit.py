import json
from pathlib import Path

from src.utils.tar_cache import read_metadata_from_tar
from src.data.audit import (
    load_metadata,
    summarize_dataset,
    summarize_official_splits,
    summarize_centers,
    summarize_labels,
    center_label_distribution,
    tumor_probability_by_center,
    patient_structure,
    slide_structure,
    check_metadata_consistency,
    summarize_official_split_overlap,
    verify_image_metadata_integrity,
)


def run_dataset_audit(*, metadata_path=None, tar_path=None, patches_root=None, output_dir=None):
    if metadata_path is not None:
        df = load_metadata(metadata_path)
    elif tar_path is not None:
        df = read_metadata_from_tar(tar_path)
    else:
        raise ValueError("pass either metadata_path or tar_path")

    ds_summary = summarize_dataset(df)
    off_splits = summarize_official_splits(df)
    center_sum = summarize_centers(df)
    label_sum = summarize_labels(df)
    center_tumor = center_label_distribution(df)
    tumor_prob = tumor_probability_by_center(df)
    patients = patient_structure(df)
    slides = slide_structure(df)
    issues = check_metadata_consistency(df)
    pat_ovlp = summarize_official_split_overlap(df, group_col="patient")
    sl_ovlp = summarize_official_split_overlap(df, group_col='slide')

    # skip disk check unless patches_root is passed (slow on full dump)
    img_check = None
    if patches_root is not None:
        img_check = verify_image_metadata_integrity(df, patches_root)

    rep = {
        "dataset_summary": ds_summary,
        "consistency_issues": issues,
        "patient_split_overlap": pat_ovlp,
        "slide_split_overlap": sl_ovlp,
        "image_integrity": img_check,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        off_splits.to_csv(out / "official_splits.csv", index=False)
        center_sum.to_csv(out / "center_summary.csv", index=False)
        label_sum.to_csv(out / "label_summary.csv", index=False)
        center_tumor.to_csv(out / "center_label_distribution.csv", index=False)
        tumor_prob.to_csv(out / "tumor_probability_by_center.csv", index=False)
        patients.to_csv(out / "patient_structure.csv", index=False)
        slides.to_csv(out / "slide_structure.csv", index=False)
        (out / "audit_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    res = {
        "report": rep,
        "tables": {
            "official_splits": off_splits,
            "center_summary": center_sum,
            "label_summary": label_sum,
            "center_tumor": center_tumor,
            "tumor_probability_by_center": tumor_prob,
            "patient_structure": patients,
            "slide_structure": slides,
        },
    }
    return res