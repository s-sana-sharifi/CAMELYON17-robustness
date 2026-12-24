from pathlib import Path
import re

import pandas as pd

from src.data.splits import assign_official_split_ids


REQUIRED_COLUMNS = {
    "patient",
    "node",
    "x_coord",
    "y_coord",
    "tumor",
    "slide",
    "center",
    "split",
}

OFFICIAL_SPLIT_NAMES = {
    0: "Train",
    1: "Validation (ID)",
    2: "Test (OOD)",
    3: "Validation (OOD)",
}

IMAGE_FILENAME_PATTERN = re.compile(
    r"patch_patient_(\d+)_node_(\d+)_x_(\d+)_y_(\d+)\.png$"
)


def load_metadata(metadata_path):
    p = Path(metadata_path)
    if not p.exists():
        raise FileNotFoundError(f"metadata file not found: {p}")

    df = pd.read_csv(p)
    mising = REQUIRED_COLUMNS - set(df.columns)
    if mising:
        raise ValueError(f"missing required columns: {sorted(mising)}")

    return df


def summarize_dataset(metadata):
    res = {
        "num_samples": len(metadata),
        "num_patients": metadata["patient"].nunique(),
        "num_slides": metadata["slide"].nunique(),
        "num_centers": metadata["center"].nunique(),
    }
    return res


def summarize_splits(metadata):
    s = metadata["split"].value_counts().rename_axis("split").reset_index(name="num_samples")
    s["proportion"] = s["num_samples"] / len(metadata)
    return s.sort_values("split").reset_index(drop=True)


def summarize_centers(metadata):
    out = (
        metadata['center']
        .value_counts()
        .rename_axis("center")
        .reset_index(name="num_samples")
    )
    out["proportion"] = out["num_samples"] / len(metadata)
    return out.sort_values("center").reset_index(drop=True)


def summarize_labels(metadata):
    out = metadata["tumor"].value_counts().rename_axis("tumor").reset_index(name="num_samples")
    out["proportion"] = out["num_samples"] / len(metadata)
    return out.sort_values("tumor").reset_index(drop=True)


def center_label_distribution(metadata):
    cnts = metadata.groupby(["center", "tumor"]).size().reset_index(name="num_samples")
    totals = cnts.groupby("center")["num_samples"].transform("sum")
    cnts["proportion_within_center"] = cnts["num_samples"] / totals
    return cnts.sort_values(["center", "tumor"]).reset_index(drop=True)


def tumor_probability_by_center(metadata):
    res = metadata.groupby("center")["tumor"].mean().rename("p_tumor_1").reset_index()
    return res.sort_values("center").reset_index(drop=True)


def patient_structure(metadata):
    return (
        metadata.groupby(["center", "patient"])
        .agg(num_samples=("patient", "size"), num_slides=("slide", "nunique"))
        .reset_index()
    )


def slide_structure(metadata):
    return (
        metadata.groupby(["center", "patient", "slide"])
        .agg(num_samples=("slide", "size"), num_patients=("patient", "nunique"))
        .reset_index()
    )


def check_metadata_consistency(metadata):
    # return dict of issues instead of raising so we can inspect everything at once
    problems = {}

    bad_vals = sorted(set(metadata["tumor"].dropna().unique()) - {0, 1})
    if bad_vals:
        problems["invalid_tumor_values"] = bad_vals

    for col in ["patient", "slide", "center", "tumor", "split"]:
        n_na = int(metadata[col].isna().sum())
        if n_na > 0:
            problems[f"missing_{col}"] = n_na

    return problems


def find_duplicate_rows(metadata, subset=None):
    if subset is None:
        cols = list(metadata.columns)
    else:
        cols = list(subset)

    dups = metadata[metadata.duplicated(subset=cols, keep=False)].copy()
    return dups


def find_patient_split_leakage(metadata):
    pat_splits = metadata.groupby("patient")["split"].nunique().reset_index(name="num_splits")
    leaking = pat_splits[pat_splits["num_splits"] > 1]["patient"]
    return metadata[metadata["patient"].isin(leaking)].sort_values(["patient", "split"])


def find_slide_split_leakage(metadata):
    sl_splits = metadata.groupby("slide")["split"].nunique().reset_index(name="num_splits")
    leaking = sl_splits[sl_splits["num_splits"] > 1]["slide"]
    return metadata[metadata["slide"].isin(leaking)].sort_values(["slide", "split"])


def summarize_patient_center_relationship(metadata):
    res = metadata.groupby("patient")["center"].nunique().rename("num_centers").reset_index()
    return res


def summarize_slide_center_relationship(metadata):
    return metadata.groupby("slide")["center"].nunique().rename("num_centers").reset_index()


def summarize_official_splits(metadata):
    off_split = assign_official_split_ids(
        metadata["center"].to_numpy(),
        metadata["split"].to_numpy(),
    )
    df = (
        pd.Series(off_split)
        .value_counts()
        .sort_index()
        .rename_axis("split_id")
        .reset_index(name="num_samples")
    )
    df["split"] = df["split_id"].map(OFFICIAL_SPLIT_NAMES)
    df["proportion"] = df["num_samples"] / len(metadata)
    return df[["split_id", "split", "num_samples", "proportion"]]


def summarize_official_split_overlap(metadata, group_col="patient"):
    tmp = metadata.copy()
    tmp["official_split"] = assign_official_split_ids(
        tmp["center"].to_numpy(),
        tmp["split"].to_numpy(),
    )
    n_splits = tmp.groupby(group_col)["official_split"].nunique()
    combos = (
        tmp.groupby(group_col)["official_split"]
        .apply(lambda s: tuple(sorted(s.unique().tolist())))
        .value_counts()
        .sort_index()
    )
    return {
        "total_groups": int(n_splits.size),
        "single_split_groups": int((n_splits == 1).sum()),
        "multi_split_groups": int((n_splits > 1).sum()),
        "split_combinations": {str(k): int(v) for k, v in combos.items()},
    }


def verify_image_metadata_integrity(metadata, patches_root):
    # slow on full disk dump, fine for sanity checks
    root = Path(patches_root)
    if not root.is_dir():
        raise FileNotFoundError(f"patches dir not found: {root}")

    pngs = list(root.rglob("*.png"))
    img_ids = []
    for p in pngs:
        m = IMAGE_FILENAME_PATTERN.search(p.name)
        if m is None:
            raise ValueError(f"unexpected filename format: {p}")
        img_ids.append(tuple(map(int, m.groups())))

    img_set = set(img_ids)
    meta_arr = metadata[["patient", "node", "x_coord", "y_coord"]].astype(int).to_numpy()
    meta_set = set(map(tuple, meta_arr))

    return {
        "png_files_found": len(pngs),
        "unique_image_identities": len(img_set),
        "unique_metadata_identities": len(meta_set),
        "images_missing_from_metadata": len(img_set - meta_set),
        "metadata_missing_from_images": len(meta_set - img_set),
        "exact_identity_match": img_set == meta_set,
    }