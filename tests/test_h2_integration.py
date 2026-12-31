import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.experiments import spurious_correlation as sc
from src.experiments.spurious import PREFERRED_TUMOR_BY_CENTER
from src.experiments.spurious_correlation import (
    H2ExperimentConfig,
    run_spurious_correlation_experiment,
    validate_h2_csv,
)
from src.utils.tar_cache import make_tar_member_name


# tiny net so test runs fast on cpu
class _TinyClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(3, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def _build_synthetic_h2_fixture(root):
    tar_path = root / "camelyon17_v1.0.tar"
    samples_dir = root / "h2_samples"
    samples_dir.mkdir(parents=True)

    rng = np.random.default_rng(7)
    written = set()

    with tarfile.open(tar_path, "w") as tar:
        for rho in (0.50, 0.75):
            for part_idx, part in enumerate(("train", "val")):
                rows = []
                idx = 0
                for c in range(5):
                    pref = PREFERRED_TUMOR_BY_CENTER[c]
                    if pref is None:
                        labels = [0, 0, 1, 1]
                    else:
                        n_pref = int(round(4 * rho))
                        labels = [pref] * n_pref + [1 - pref] * (4 - n_pref)

                    for k in range(4):
                        tumor = labels[k]
                        pat = c * 10 + part_idx * 2 + (k // 2)
                        node = k % 2
                        x = 100 + idx * 10
                        y = 200 + int(rho * 100)
                        rows.append(
                            {
                                "image_id": part_idx * 1000 + int(rho * 100) * 10 + idx,
                                "patient": pat,
                                "node": node,
                                "x_coord": x,
                                "y_coord": y,
                                "tumor": tumor,
                                "slide": c,
                                "center": c,
                                "split": part_idx,
                            }
                        )
                        m_name = make_tar_member_name(pat, node, x, y)
                        if m_name not in written:
                            arr = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
                            buf = io.BytesIO()
                            Image.fromarray(arr).save(buf, format="PNG")
                            raw = buf.getvalue()
                            info = tarfile.TarInfo(name=m_name)
                            info.size = len(raw)
                            tar.addfile(info, io.BytesIO(raw))
                            written.add(m_name)
                        idx += 1

                pd.DataFrame(rows).to_csv(samples_dir / f"fold_0_rho_{rho:.2f}_{part}.csv", index=False)

    return tar_path, samples_dir


def test_h2_end_to_end_resume_and_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "TumorClassifier", _TinyClassifier)

    tar_path, samples_dir = _build_synthetic_h2_fixture(tmp_path)
    out_dir = tmp_path / "h2_out"
    cache_dir = tmp_path / 'h2_cache'

    cfg = H2ExperimentConfig(
        tar_path=tar_path,
        h2_samples_dir=samples_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        extract_cache=True,
        folds=[0],
        rhos=[0.5, 0.75],
        centers=[0, 1, 2, 3, 4],
        expected_rows_per_csv=20,
        expected_per_center=4,
        expected_per_tumor=10,
        epochs=1,
        batch_size=8,
        num_workers=0,
        seed=42,
        dry_run=True,
        device="cpu",
    )

    first = run_spurious_correlation_experiment(cfg)
    assert len(first["eval_df"]) == 4
    for fname in [
        "evaluation_results.csv",
        "per_center_results.csv",
        "training_history.csv",
        "matrix_balanced_accuracy.csv",
        "matrix_accuracy.csv",
        "summary_by_condition.csv",
        "run_manifest.json",
    ]:
        assert (out_dir / fname).is_file()

    for stem in ("balanced_accuracy_matrix", "accuracy_matrix", "shift_degradation"):
        assert (out_dir / "figures" / f"{stem}.png").is_file()
        assert (out_dir / "figures" / f"{stem}.pdf").is_file()

    def _no_retrain(*args, **kwargs):
        raise AssertionError("train_one_epoch should not run on resume")

    monkeypatch.setattr(sc, "train_one_epoch", _no_retrain)
    second = run_spurious_correlation_experiment(cfg)
    pd.testing.assert_frame_equal(first["eval_df"], second["eval_df"])
        # changing the training CSV should invalidate the checkpoint
    train_csv = samples_dir / "fold_0_rho_0.50_train.csv"
    original_df = pd.read_csv(train_csv)

    changed_df = original_df.copy()
    changed_df.loc[0, "image_id"] += 100000
    changed_df.to_csv(train_csv, index=False)

    with pytest.raises(ValueError, match="config mismatch"):
        run_spurious_correlation_experiment(cfg)

    original_df.to_csv(train_csv, index=False)
    bad_cfg = H2ExperimentConfig(
        tar_path=tar_path,
        h2_samples_dir=samples_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        extract_cache=True,
        folds=[0],
        rhos=[0.5, 0.75],
        centers=[0, 1, 2, 3, 4],
        expected_rows_per_csv=20,
        expected_per_center=4,
        expected_per_tumor=10,
        epochs=1,
        batch_size=8,
        learning_rate=5e-4,
        num_workers=0,
        seed=42,
        dry_run=True,
        device="cpu",
    )
    with pytest.raises(ValueError, match="config mismatch"):
        run_spurious_correlation_experiment(bad_cfg)


def test_h2_rejects_bad_alignment_and_patient_leakage(tmp_path):
    tar_path, samples_dir = _build_synthetic_h2_fixture(tmp_path)

    rho50_csv = samples_dir / "fold_0_rho_0.50_train.csv"
    with pytest.raises(ValueError, match="alignment"):
        validate_h2_csv(
            rho50_csv,
            expected_rows=20,
            expected_per_center=4,
            expected_per_tumor=10,
            expected_rho=0.90,
        )

    val_csv = samples_dir / "fold_0_rho_0.50_val.csv"
    val_df = pd.read_csv(val_csv)
    tr_df = pd.read_csv(rho50_csv)
    val_df.loc[0, "patient"] = tr_df.loc[0, "patient"]
    val_df.to_csv(val_csv, index=False)

    cfg = H2ExperimentConfig(
        tar_path=tar_path,
        h2_samples_dir=samples_dir,
        output_dir=tmp_path / "leak_out",
        cache_dir=tmp_path / "leak_cache",
        extract_cache=False,
        folds=[0],
        rhos=[0.5, 0.75],
        centers=[0, 1, 2, 3, 4],
        expected_rows_per_csv=20,
        expected_per_center=4,
        expected_per_tumor=10,
        epochs=1,
        batch_size=8,
        num_workers=0,
        seed=42,
        dry_run=True,
        device="cpu",
    )
    with pytest.raises(ValueError, match="patient leakage"):
        run_spurious_correlation_experiment(cfg)