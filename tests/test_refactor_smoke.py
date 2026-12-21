"""Smoke tests verifying refactored configs, utilities, reproducibility, and audit pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from src.experiments.dataset_audit import run_dataset_audit
from src.models.probes import HospitalProbe, TumorClassifier
from src.utils.config import load_yaml_config
from src.utils.reproducibility import derive_seed, set_seed
from src.utils.tar_cache import make_tar_member_name

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_yaml_configs_load() -> None:
    for name in ("dataset.yaml", "hospital_probe.yaml", "spurious_correlation.yaml"):
        cfg = load_yaml_config(REPO_ROOT / "configs" / name)
        assert isinstance(cfg, dict) and len(cfg) > 0


def test_tar_member_name_formatting() -> None:
    name = make_tar_member_name(patient=4, node=2, x_coord=100, y_coord=200)
    assert name == "camelyon17_v1.0/patches/patient_004_node_2/patch_patient_004_node_2_x_100_y_200.png"


def test_derive_seed_is_stable_and_distinct() -> None:
    s1 = derive_seed(42, "h2_erm", 0, "0.50")
    s2 = derive_seed(42, "h2_erm", 0, "0.50")
    s3 = derive_seed(42, "h2_erm", 0, "0.75")
    assert s1 == s2
    assert s1 != s3


def test_model_initialization_is_reproducible() -> None:
    set_seed(123, deterministic=True)
    m1 = TumorClassifier(num_classes=2, pretrained=False)
    set_seed(123, deterministic=True)
    m2 = TumorClassifier(num_classes=2, pretrained=False)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    x = torch.randn(2, 3, 96, 96)
    probe = HospitalProbe(num_centers=5, pretrained=False)
    assert probe(x).shape == (2, 5)
    assert m1(x).shape == (2, 2)


def test_dataset_audit_pipeline_runs_on_synthetic_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "metadata.csv"
    pd.DataFrame(
        [
            {"patient": 4, "node": 0, "x_coord": 1, "y_coord": 2, "tumor": 0, "slide": 0, "center": 0, "split": 0},
            {"patient": 4, "node": 0, "x_coord": 3, "y_coord": 4, "tumor": 1, "slide": 0, "center": 0, "split": 0},
            {"patient": 20, "node": 1, "x_coord": 5, "y_coord": 6, "tumor": 1, "slide": 1, "center": 1, "split": 0},
            {"patient": 42, "node": 2, "x_coord": 7, "y_coord": 8, "tumor": 0, "slide": 2, "center": 2, "split": 0},
        ]
    ).to_csv(csv_path, index=False)

    out_dir = tmp_path / "audit_out"
    res = run_dataset_audit(metadata_path=csv_path, output_dir=out_dir)
    assert res["report"]["dataset_summary"]["num_samples"] == 4
    assert res["report"]["consistency_issues"] == {}
    assert (out_dir / "audit_report.json").is_file()
    assert (out_dir / "official_splits.csv").is_file()
