from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.experiments.hospital_probe import HospitalProbeConfig
from src.experiments.spurious_correlation import H2ExperimentConfig
from src.training.engine import checkpoint_fingerprint, load_checkpoint, save_checkpoint


def _base_probe_kwargs(tmp_path: Path) -> dict:
    return {
        "tar_path": tmp_path / "camelyon17.tar",
        "output_dir": tmp_path / "out",
        "cache_dir": tmp_path / "cache",
    }


def _base_h2_kwargs(tmp_path: Path) -> dict:
    return {
        "tar_path": tmp_path / "camelyon17.tar",
        "h2_samples_dir": tmp_path / "samples",
        "output_dir": tmp_path / "out",
        "cache_dir": tmp_path / "cache",
    }


@pytest.mark.parametrize(
    "bad_override",
    [
        {"samples_per_patient": 0},
        {"n_splits": 1},
        {"num_centers": 1},
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": -1e-4},
        {"weight_decay": -0.1},
        {"num_workers": -1},
        {"extract_cache": True, "cache_dir": None},
    ],
)
def test_hospital_probe_config_rejects_invalid_values(tmp_path: Path, bad_override: dict) -> None:
    kwargs = {**_base_probe_kwargs(tmp_path), **bad_override}
    with pytest.raises(ValueError):
        HospitalProbeConfig(**kwargs)


@pytest.mark.parametrize(
    "bad_override",
    [
        {"folds": []},
        {"folds": [0, 0]},
        {"rhos": [0.25, 0.75]},
        {"rhos": [0.5, 1.2]},
        {"rhos": [0.5, 0.5]},
        {"centers": [0, 1, 1]},
        {"expected_rows_per_csv": 999},
        {"expected_per_tumor": 400},
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"weight_decay": -1e-4},
        {"num_classes": 1},
        {"extract_cache": True, "cache_dir": None},
    ],
)
def test_h2_config_rejects_invalid_values(tmp_path: Path, bad_override: dict) -> None:
    kwargs = {**_base_h2_kwargs(tmp_path), **bad_override}
    with pytest.raises(ValueError):
        H2ExperimentConfig(**kwargs)


def test_checkpoint_roundtrip_and_mismatch_rejection(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    spec = {"fold": 0, "rho_train": 0.75, "epochs": 5, "lr": 1e-3}

    m1 = nn.Linear(4, 2)
    save_checkpoint(ckpt, m1, metadata={"fold": 0}, expected_spec=spec)

    m2 = nn.Linear(4, 2)
    payload = load_checkpoint(ckpt, m2, torch.device("cpu"), expected_spec=spec)
    assert payload["config_hash"] == checkpoint_fingerprint(spec)
    assert torch.equal(m1.weight, m2.weight)

    wrong_spec = {**spec, "epochs": 10}
    with pytest.raises(ValueError, match="config mismatch"):
        load_checkpoint(ckpt, m2, torch.device("cpu"), expected_spec=wrong_spec)


def test_corrupt_checkpoint_raises(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"fold": 0}, bad_ckpt)
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        load_checkpoint(bad_ckpt, nn.Linear(4, 2), torch.device("cpu"))