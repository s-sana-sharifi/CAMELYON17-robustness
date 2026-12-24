import numpy as np

VAL_CENTER = 1
TEST_CENTER = 2

SPLIT_TO_ID = {
    "train": 0,
    "id_val": 1,
    "test": 2,
    "val": 3,
}
ID_TO_SPLIT = {v: k for k, v in SPLIT_TO_ID.items()}

SPLIT_ALIASES = {
    "validation": "val",
    "ood_val": "val",
    "id_validation": "id_val",
}

CENTER_NAMES = {
    0: "train-center1",
    1: "validation-center",
    2: "test-center",
    3: "train-center2",
    4: "train-center3",
}
LABEL_NAMES = {0: "non-tumor", 1: "tumor"}

HF_SPLIT_FOR_OFFICIAL = {
    "train": "train",
    "id_val": "validation",
    "val": "validation",
    "test": "test",
}


def canonicalize_split(split):
    name = SPLIT_ALIASES.get(split, split)
    if name not in SPLIT_TO_ID:
        allowed = ", ".join(sorted(SPLIT_TO_ID) + sorted(SPLIT_ALIASES))
        raise ValueError(f"unknown split {split!r}, expected one of: {allowed}")
    return name


def assign_official_split_ids(centers, raw_splits):
    # hospital 1 -> ood val, hospital 2 -> ood test (offical wilds remap)
    out = np.asarray(raw_splits, dtype=np.int64).copy()
    c = np.asarray(centers)
    out[c == VAL_CENTER] = SPLIT_TO_ID["val"]
    out[c == TEST_CENTER] = SPLIT_TO_ID["test"]
    return out


def official_split_ids_from_hf(hf_split, centers):
    c = np.asarray(centers)
    if hf_split == 'train':
        return np.full(len(c), SPLIT_TO_ID["train"], dtype=np.int64)
    elif hf_split == "test":
        return np.full(len(c), SPLIT_TO_ID["test"], dtype=np.int64)
    elif hf_split == "validation":
        out = np.full(len(c), SPLIT_TO_ID["id_val"], dtype=np.int64)
        out[c == VAL_CENTER] = SPLIT_TO_ID["val"]
        return out
    else:
        raise ValueError(f"unknown HF split {hf_split!r}")


def mask_for_split(split_ids, split):
    name = canonicalize_split(split)
    m = np.asarray(split_ids) == SPLIT_TO_ID[name]
    return m