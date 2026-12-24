import pandas as pd
import pytest

from src.experiments.spurious import (
    assign_preferred_tumor,
    compute_alignment,
    sample_with_center_tumor_alignment,
)


def _make_balanced_metadata(per_center_per_class=50):
    rows = []
    idx = 0
    for c in range(5):
        for t in (0, 1):
            for _ in range(per_center_per_class):
                rows.append({"image_id": idx, "center": c, "tumor": t})
                idx += 1
    return pd.DataFrame(rows)


def test_assign_preferred_tumor_marks_center_4_neutral():
    # center 4 should stay nuetral
    df = _make_balanced_metadata(5)
    pref = assign_preferred_tumor(df)
    assert pref[df["center"] == 4].isna().all()
    assert pref[df['center'] != 4].notna().all()


@pytest.mark.parametrize("rho", [0.5, 0.75, 0.9, 1.0])
def test_sample_with_center_tumor_alignment_matches_target_rho(rho):
    df = _make_balanced_metadata(50)
    out = sample_with_center_tumor_alignment(df, rho=rho, n_samples_per_center=40, seed=42)
    assert len(out) == 200
    assert (out["center"].value_counts() == 40).all()
    assert out["tumor"].value_counts().to_dict() == {0: 100, 1: 100}
    assert compute_alignment(out) == pytest.approx(rho)