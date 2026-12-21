"""Unit tests for controlled center-tumor alignment sampling."""

from __future__ import annotations

import pandas as pd
import pytest

from src.experiments.spurious import (
    assign_preferred_tumor,
    compute_alignment,
    sample_with_center_tumor_alignment,
)


def _make_balanced_metadata(per_center_per_class: int = 50) -> pd.DataFrame:
    rows = []
    idx = 0
    for center in range(5):
        for tumor in (0, 1):
            for _ in range(per_center_per_class):
                rows.append({"image_id": idx, "center": center, "tumor": tumor})
                idx += 1
    return pd.DataFrame(rows)


def test_assign_preferred_tumor_marks_center_4_neutral() -> None:
    df = _make_balanced_metadata(5)
    pref = assign_preferred_tumor(df)
    assert pref[df["center"] == 4].isna().all()
    assert pref[df["center"] != 4].notna().all()


@pytest.mark.parametrize("rho", [0.5, 0.75, 0.9, 1.0])
def test_sample_with_center_tumor_alignment_matches_target_rho(rho: float) -> None:
    df = _make_balanced_metadata(50)
    sampled = sample_with_center_tumor_alignment(
        df, rho=rho, n_samples_per_center=40, seed=42
    )
    assert len(sampled) == 200
    assert (sampled["center"].value_counts() == 40).all()
    assert sampled["tumor"].value_counts().to_dict() == {0: 100, 1: 100}
    assert compute_alignment(sampled) == pytest.approx(rho)
