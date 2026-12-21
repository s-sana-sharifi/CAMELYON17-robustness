"""Utilities for resolving CAMELYON17 TAR members and caching patches locally."""

from __future__ import annotations

import tarfile
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

DEFAULT_TAR_PREFIX = "camelyon17_v1.0"


def make_tar_member_name(
    patient: int | str,
    node: int,
    x_coord: int,
    y_coord: int,
    prefix: str = DEFAULT_TAR_PREFIX,
) -> str:
    """Build the canonical TAR member path for a CAMELYON17 patch."""
    patient_str = f"{int(patient):03d}"
    return (
        f"{prefix}/patches/"
        f"patient_{patient_str}_node_{int(node)}/"
        f"patch_patient_{patient_str}_node_{int(node)}_"
        f"x_{int(x_coord)}_y_{int(y_coord)}.png"
    )


def make_tar_member_from_row(
    row: pd.Series,
    prefix: str = DEFAULT_TAR_PREFIX,
) -> str:
    """Build the canonical TAR member path from a metadata row."""
    return make_tar_member_name(
        patient=row["patient"],
        node=int(row["node"]),
        x_coord=int(row["x_coord"]),
        y_coord=int(row["y_coord"]),
        prefix=prefix,
    )


def read_metadata_from_tar(
    tar_path: str | Path,
    member_name: str = f"{DEFAULT_TAR_PREFIX}/metadata.csv",
) -> pd.DataFrame:
    """Read ``metadata.csv`` directly from a CAMELYON17 ``.tar`` archive."""
    tar_path = Path(tar_path)
    if not tar_path.is_file():
        raise FileNotFoundError(f"CAMELYON17 tar archive not found: {tar_path}")
    with tarfile.open(tar_path, "r") as tar:
        f_obj = tar.extractfile(member_name)
        if f_obj is None:
            raise FileNotFoundError(
                f"Member '{member_name}' not found in archive: {tar_path}"
            )
        return pd.read_csv(f_obj)


def extract_tar_members_to_cache(
    tar_path: str | Path,
    member_names: Iterable[str],
    cache_dir: str | Path,
    log_every: int = 1000,
) -> int:
    """Extract a specific set of TAR members to ``cache_dir`` if not already cached.

    Preserves the relative TAR member path under ``cache_dir``.
    Returns the number of newly extracted files.
    """
    tar_path = Path(tar_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    unique_members = set(member_names)
    missing = {m for m in unique_members if not (cache_dir / m).is_file()}
    if not missing:
        return 0

    if not tar_path.is_file():
        raise FileNotFoundError(f"CAMELYON17 tar archive not found: {tar_path}")

    start = time.time()
    extracted = 0
    with tarfile.open(tar_path, "r") as tar:
        members_map = {m.name: m for m in tar.getmembers() if m.name in missing}
        not_found = missing - set(members_map)
        if not_found:
            sample = next(iter(sorted(not_found)))
            raise FileNotFoundError(
                f"{len(not_found)} requested member(s) missing from {tar_path}; "
                f"first missing: {sample}"
            )

        for idx, member_name in enumerate(sorted(missing), start=1):
            target_path = cache_dir / member_name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            f_obj = tar.extractfile(members_map[member_name])
            if f_obj is None:
                raise RuntimeError(f"Could not extract {member_name} from {tar_path}")
            target_path.write_bytes(f_obj.read())
            extracted += 1

            if log_every and idx % log_every == 0:
                elapsed = time.time() - start
                print(
                    f"[cache] {idx:,}/{len(missing):,} "
                    f"({idx / len(missing) * 100:.1f}%) - {elapsed:.1f}s"
                )

    return extracted
