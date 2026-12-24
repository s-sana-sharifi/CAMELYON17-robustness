import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.data.splits import (
    HF_SPLIT_FOR_OFFICIAL,
    assign_official_split_ids,
    canonicalize_split,
    mask_for_split,
    official_split_ids_from_hf,
)

_METADATA_COLUMNS = (
    "image_id",
    "patient",
    "node",
    "x_coord",
    "y_coord",
    "label",
    "slide",
    "center",
    "hospital",
)


class Camelyon17Dataset(Dataset):
    def __init__(
        self,
        root=None,
        split="train",
        *,
        transform=None,
        hf_dataset=None,
        hf_split=None,
        tar_path=None,
    ):
        self.split = canonicalize_split(split)
        self.transform = transform

        self._hf_dataset = None
        self._hf_indices = None
        self._data_dir = None
        self._tar_path = None
        self._tar = None
        self._tar_member_prefix = "camelyon17_v1.0/patches"

        n_src = sum(x is not None for x in (root, hf_dataset, tar_path))
        if n_src != 1:
            raise ValueError("Pass exactly one of root, hf_dataset, or tar_path")

        if hf_dataset is not None:
            self._init_from_hf(hf_dataset, hf_split)
        elif tar_path is not None:
            self._init_from_tar(Path(tar_path))
        else:
            self._init_from_wilds_root(Path(root))

    @property
    def data_dir(self):
        return self._data_dir

    @property
    def tar_path(self):
        return self._tar_path

    def __len__(self):
        return len(self._metadata)

    def __getitem__(self, index):
        row = self._metadata.iloc[index]
        img = self._load_image(index)
        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "label": int(row["label"]),
            "center": int(row["center"]),
            "hospital": int(row["hospital"]),
            "patient": str(row["patient"]),
            "slide": int(row["slide"]),
            "node": int(row["node"]),
            "x_coord": int(row["x_coord"]),
            "y_coord": int(row["y_coord"]),
            "image_id": int(row["image_id"]),
        }

    def patch_path(self, index):
        if self._data_dir is None:
            raise RuntimeError("patch_path() only works for local WILDS files")

        row = self._metadata.iloc[index]
        pat = row["patient"]
        node = int(row["node"])
        rel = (
            f"patches/patient_{pat}_node_{node}/"
            f"patch_patient_{pat}_node_{node}_x_{int(row['x_coord'])}_y_{int(row['y_coord'])}.png"
        )
        return self._data_dir / rel

    def _init_from_wilds_root(self, root):
        data_dir = _resolve_wilds_dir(root)
        meta_p = data_dir / "metadata.csv"
        if not meta_p.is_file():
            raise FileNotFoundError(f"metadata not found at {meta_p}")

        df = pd.read_csv(meta_p, index_col=0, dtype={"patient": "str"})
        self._set_metadata_from_wilds_dataframe(df)
        self._data_dir = data_dir

    def _init_from_tar(self, tar_path):
        tar_path = tar_path.expanduser().resolve()
        if not tar_path.is_file():
            raise FileNotFoundError(f"tar archive not found: {tar_path}")

        try:
            with tarfile.open(tar_path, mode="r") as tar:
                m = tar.getmember("camelyon17_v1.0/metadata.csv")
                f = tar.extractfile(m)
                if f is None:
                    raise FileNotFoundError("could not read metadata.csv from tar")
                df = pd.read_csv(f, dtype={"patient": "str"})
        except tarfile.TarError as e:
            raise RuntimeError(f"could not read tar archive: {tar_path}") from e

        self._set_metadata_from_wilds_dataframe(df)
        self._tar_path = tar_path

    def _set_metadata_from_wilds_dataframe(self, df):
        req = {"patient", "node", "x_coord", "y_coord", "tumor", "slide", "center", "split"}
        missing = req - set(df.columns)
        if missing:
            raise ValueError(f"metadata missing required columns: {sorted(missing)}")

        split_ids = assign_official_split_ids(
            df["center"].to_numpy(),
            df["split"].to_numpy(),
        )
        keep = mask_for_split(split_ids, self.split)
        sub = df.loc[keep].copy()

        sub["label"] = sub["tumor"].astype("int64")
        sub["hospital"] = sub["center"].astype("int64")
        sub["image_id"] = sub.index.astype("int64")

        self._metadata = sub.loc[:, _METADATA_COLUMNS].reset_index(drop=True)

    def _init_from_hf(self, hf_dataset, hf_split):
        ds, inferred = _unwrap_hf_dataset(
            hf_dataset,
            hf_split or HF_SPLIT_FOR_OFFICIAL[self.split],
        )

        centers = np.asarray(ds["center"])
        split_ids = official_split_ids_from_hf(inferred, centers)
        keep = mask_for_split(split_ids, self.split)
        idxs = np.flatnonzero(keep).tolist()

        if not idxs:
            raise ValueError(f"no HF rows left for split {self.split!r} in {inferred!r}")

        def get_col(name):
            return np.asarray(ds[name])[idxs]

        # patient ids in hf are ints, pad to match wilds filenames
        recs = {
            "image_id": get_col("image_id"),
            "patient": [str(v).zfill(3) for v in get_col("patient")],
            "node": get_col("node"),
            "x_coord": get_col("x_coord"),
            "y_coord": get_col("y_coord"),
            "label": get_col("label"),
            "slide": get_col("slide"),
            "center": centers[idxs],
            "hospital": centers[idxs],
        }

        self._metadata = pd.DataFrame(recs)
        self._hf_dataset = ds
        self._hf_indices = idxs

    def _load_image(self, index):
        if self._hf_dataset is not None and self._hf_indices is not None:
            row = self._hf_dataset[self._hf_indices[index]]
            img = row["image"]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            return img.convert("RGB")

        if self._tar_path is not None:
            return self._load_image_from_tar(index)

        p = self.patch_path(index)
        if not p.is_file():
            raise FileNotFoundError(f"missing patch: {p}")

        return Image.open(p).convert("RGB")

    def _load_image_from_tar(self, index):
        tar = self._get_tar()
        row = self._metadata.iloc[index]
        pat = row['patient']
        node = int(row["node"])
        member_name = (
            f"{self._tar_member_prefix}/patient_{pat}_node_{node}/"
            f"patch_patient_{pat}_node_{node}_x_{int(row['x_coord'])}_y_{int(row['y_coord'])}.png"
        )

        try:
            member = tar.getmember(member_name)
        except KeyError as e:
            raise FileNotFoundError(f"patch not in tar: {member_name}") from e

        f = tar.extractfile(member)
        if f is None:
            raise RuntimeError(f"could not extract patch: {member_name}")

        with f:
            img = Image.open(f)
            img.load()

        return img.convert("RGB")

    def _get_tar(self):
        if self._tar_path is None:
            raise RuntimeError("tar archive not configured")

        if self._tar is None:
            try:
                self._tar = tarfile.open(self._tar_path, mode="r")
            except tarfile.TarError as e:
                raise RuntimeError(f"could not open tar: {self._tar_path}") from e

        return self._tar

    def close(self):
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        # dont pickle open tar handel across workers
        st = self.__dict__.copy()
        st["_tar"] = None
        return st


def _resolve_wilds_dir(root):
    root = root.expanduser().resolve()
    if (root / "metadata.csv").is_file():
        return root

    sub = root / "camelyon17_v1.0"
    if (sub / "metadata.csv").is_file():
        return sub

    if sub.is_dir():
        return sub
    return root


def _unwrap_hf_dataset(hf_dataset, hf_split):
    if hasattr(hf_dataset, "keys") and hf_split in hf_dataset.keys():
        return hf_dataset[hf_split], hf_split
    return hf_dataset, hf_split