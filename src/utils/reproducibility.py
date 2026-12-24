import os
import sys
import json
import random
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torchvision
import sklearn


def derive_seed(base_seed, *keys):
    # keep it 31-bit so numpy/torch dont complain
    parts = [str(base_seed)] + [str(k) for k in keys]
    raw = "|".join(parts).encode("utf-8")
    h = hashlib.sha256(raw).digest()
    val = int.from_bytes(h[:4], "big") & 0x7FFFFFFF
    return val


def set_seed(seed, *, deterministic=True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # cublas needs this for determinstic matmul on cuda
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


def make_worker_init_fn(base_seed):
    def _seed_worker(worker_id):
        w_seed = (base_seed + worker_id) % (2**32)
        np.random.seed(w_seed)
        random.seed(w_seed)
        torch.manual_seed(w_seed)

    return _seed_worker


def make_generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def write_run_manifest(output_dir, *, experiment, config, seed, deterministic=True):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = None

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
            "available": has_cuda,
            "device_name": dev_name,
            "cuda_version": torch.version.cuda,
        },
        "config": config,
    }

    p = out_dir / 'run_manifest.json'
    p.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return p