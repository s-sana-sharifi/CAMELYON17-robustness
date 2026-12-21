"""Deterministic seeding and environment manifest utilities."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision


def derive_seed(base_seed: int, *keys: int | float | str) -> int:
    """Derive a stable, resume-independent 31-bit seed from ``base_seed`` and keys."""
    payload = "|".join([str(base_seed), *(str(k) for k in keys)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_worker_init_fn(base_seed: int):
    """Return a PyTorch DataLoader ``worker_init_fn`` derived from ``base_seed``."""

    def _seed_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _seed_worker


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch DataLoader generator."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def write_run_manifest(
    output_dir: str | Path,
    *,
    experiment: str,
    config: dict[str, Any],
    seed: int,
    deterministic: bool = True,
) -> Path:
    """Save software/hardware versions, seeds, and config to ``run_manifest.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": experiment,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "deterministic": deterministic,
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "cuda": {
            "available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_version": torch.version.cuda,
        },
        "config": config,
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str),
        encoding="utf-8",
    )
    return manifest_path
