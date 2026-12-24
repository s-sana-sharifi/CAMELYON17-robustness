import time
import tarfile
from pathlib import Path

import pandas as pd

DEFAULT_TAR_PREFIX = "camelyon17_v1.0"


def make_tar_member_name(patient, node, x_coord, y_coord, prefix=DEFAULT_TAR_PREFIX):
    pat = f"{int(patient):03d}"
    n = int(node)
    name = (
        f"{prefix}/patches/patient_{pat}_node_{n}/"
        f"patch_patient_{pat}_node_{n}_x_{int(x_coord)}_y_{int(y_coord)}.png"
    )
    return name


def make_tar_member_from_row(row, prefix=DEFAULT_TAR_PREFIX):
    return make_tar_member_name(
        patient=row["patient"],
        node=int(row["node"]),
        x_coord=int(row["x_coord"]),
        y_coord=int(row["y_coord"]),
        prefix=prefix,
    )


def read_metadata_from_tar(tar_path, member_name=f"{DEFAULT_TAR_PREFIX}/metadata.csv"):
    p = Path(tar_path)
    if not p.is_file():
        raise FileNotFoundError(f"tar archive not found: {p}")

    with tarfile.open(p, "r") as tar:
        f = tar.extractfile(member_name)
        if f is None:
            raise FileNotFoundError(f"member '{member_name}' not found in {p}")
        df = pd.read_csv(f)
    return df


def extract_tar_members_to_cache(tar_path, member_names, cache_dir, log_every=1000):
    p = Path(tar_path)
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    uniq = set(member_names)
    need = {m for m in uniq if not (cdir / m).is_file()}
    if not need:
        return 0

    if not p.is_file():
        raise FileNotFoundError(f"tar archive not found: {p}")

    t0 = time.time()
    n_ext = 0
    with tarfile.open(p, 'r') as tar:
        # scan header once insted of calling getmember() in a loop
        mem_map = {m.name: m for m in tar.getmembers() if m.name in need}
        missing = need - set(mem_map)
        if missing:
            first = sorted(missing)[0]
            raise FileNotFoundError(f"{len(missing)} member(s) missing from {p}; first: {first}")

        for idx, m_name in enumerate(sorted(need), start=1):
            dst = cdir / m_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            f = tar.extractfile(mem_map[m_name])
            if f is None:
                raise RuntimeError(f"could not extract {m_name} from {p}")
            dst.write_bytes(f.read())
            n_ext += 1

            if log_every and idx % log_every == 0:
                dt = time.time() - t0
                pct = idx / len(need) * 100
                print(f"[cache] {idx:,}/{len(need):,} ({pct:.1f}%) - {dt:.1f}s")

    return n_ext