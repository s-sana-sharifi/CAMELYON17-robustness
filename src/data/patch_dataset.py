"""Unified PyTorch Dataset for sampled CAMELYON17 metadata tables."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils.tar_cache import DEFAULT_TAR_PREFIX, make_tar_member_from_row

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_eval_transform() -> transforms.Compose:
    """Standard ImageNet normalization transform used across probe and ERM runs."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PatchDataset(Dataset):
    """Loads CAMELYON17 patches for an arbitrary metadata DataFrame.

    Reads from ``cache_dir`` when the extracted patch exists locally, and
    transparently falls back to ``tar_path`` otherwise.
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        *,
        tar_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        target_col: str = "tumor",
        tar_prefix: str = DEFAULT_TAR_PREFIX,
    ) -> None:
        if tar_path is None and cache_dir is None:
            raise ValueError("Provide at least one of `tar_path` or `cache_dir`.")

        self.metadata = metadata.reset_index(drop=True)
        self.tar_path = Path(tar_path) if tar_path is not None else None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.transform = transform
        self.target_col = target_col
        self.tar_prefix = tar_prefix
        self._tar: tarfile.TarFile | None = None

    def __len__(self) -> int:
        return len(self.metadata)

    def _get_tar(self) -> tarfile.TarFile:
        if self.tar_path is None:
            raise RuntimeError("No tar_path configured for fallback image loading.")
        if self._tar is None:
            self._tar = tarfile.open(self.tar_path, "r")
        return self._tar

    def _load_image(self, member_name: str) -> Image.Image:
        if self.cache_dir is not None:
            cached = self.cache_dir / member_name
            if cached.is_file():
                with Image.open(cached) as img:
                    return img.convert("RGB")

        tar = self._get_tar()
        member = tar.getmember(member_name)
        file_obj = tar.extractfile(member)
        if file_obj is None:
            raise FileNotFoundError(
                f"Could not extract {member_name} from archive {self.tar_path}."
            )
        return Image.open(io.BytesIO(file_obj.read())).convert("RGB")

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.metadata.iloc[index]
        member_name = make_tar_member_from_row(row, prefix=self.tar_prefix)
        image = self._load_image(member_name)

        if self.transform is not None:
            image = self.transform(image)

        item: dict[str, Any] = {
            "image": image,
            "target": int(row[self.target_col]),
            "center": int(row["center"]),
            "patient": int(row["patient"]),
        }
        if "tumor" in row:
            item["tumor"] = int(row["tumor"])
        return item

    def close(self) -> None:
        if self._tar is not None:
            try:
                self._tar.close()
            finally:
                self._tar = None

    def __del__(self) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_tar"] = None
        return state
