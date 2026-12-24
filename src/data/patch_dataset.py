import io
import tarfile
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils.tar_cache import DEFAULT_TAR_PREFIX, make_tar_member_from_row

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_eval_transform():
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t


class PatchDataset(Dataset):
    def __init__(
        self,
        metadata,
        *,
        tar_path=None,
        cache_dir=None,
        transform=None,
        target_col="tumor",
        tar_prefix=DEFAULT_TAR_PREFIX,
    ):
        if tar_path is None and cache_dir is None:
            raise ValueError("need at least one of tar_path or cache_dir")

        self.metadata = metadata.reset_index(drop=True)
        if tar_path is not None:
            self.tar_path = Path(tar_path)
        else:
            self.tar_path = None

        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = None

        self.transform = transform
        self.target_col = target_col
        self.tar_prefix = tar_prefix
        self._tar = None

    def __len__(self):
        return len(self.metadata)

    def _get_tar(self):
        if self.tar_path is None:
            raise RuntimeError("no tar_path set for fallback")
        if self._tar is None:
            self._tar = tarfile.open(self.tar_path, "r")
        return self._tar

    def _load_image(self, member_name):
        if self.cache_dir is not None:
            p = self.cache_dir / member_name
            if p.is_file():
                with Image.open(p) as im:
                    return im.convert("RGB")

        # fallback to reading directly from tar
        tar = self._get_tar()
        m = tar.getmember(member_name)
        f = tar.extractfile(m)
        if f is None:
            raise FileNotFoundError(f"could not extract {member_name} from {self.tar_path}")
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
        return img

    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        member_name = make_tar_member_from_row(row, prefix=self.tar_prefix)
        img = self._load_image(member_name)

        if self.transform is not None:
            img = self.transform(img)

        out = {
            "image": img,
            "target": int(row[self.target_col]),
            'center': int(row["center"]),
            "patient": int(row["patient"]),
        }
        if "tumor" in row:
            out["tumor"] = int(row["tumor"])
        return out

    def close(self):
        if self._tar is not None:
            try:
                self._tar.close()
            finally:
                self._tar = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_tar"] = None
        return st