import pandas as pd
import pytest
from pathlib import Path
from src.data.splits import SPLIT_TO_ID, assign_official_split_ids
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

def prepare_h2_samples(
    metadata,
    output_dir,
    *,
    rhos=(0.50, 0.75, 0.90, 1.00),
    n_samples_per_center,
    repetitions=5,
    seed=42,
):
    required = {"patient", "center", "tumor", "split"}
    missing = required - set(metadata.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")

    if not rhos or len(set(rhos)) != len(rhos):
        raise ValueError("rhos must be non-empty and unique")

    split_ids = assign_official_split_ids(
        metadata["center"].to_numpy(),
        metadata["split"].to_numpy(),
    )

    train = metadata.loc[split_ids == SPLIT_TO_ID["train"]].copy()
    id_val = metadata.loc[split_ids == SPLIT_TO_ID["id_val"]].copy()
    val = metadata.loc[split_ids == SPLIT_TO_ID["val"]].copy()

    if set(train["center"].unique()) != {0, 3, 4}:
        raise ValueError("official training data must contain centers 0, 3, and 4")

    if set(val["center"].unique()) != {1}:
        raise ValueError("official OOD validation data must contain center 1")

    train_patients = set(train["patient"])
    id_val_patients = set(id_val["patient"])
    val_patients = set(val["patient"])

    if train_patients & id_val_patients or train_patients & val_patients:
        raise ValueError("patient leakage between training and validation splits")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    id_val.to_csv(output_dir / "id_val.csv", index=False)
    val.to_csv(output_dir / "val.csv", index=False)

    for repetition in range(repetitions):
        run_seed = seed + repetition

        for rho in rhos:
            sampled = sample_with_center_tumor_alignment(
                train,
                rho=rho,
                n_samples_per_center=n_samples_per_center,
                seed=run_seed,
                centers=(0, 3, 4),
            )

            path = output_dir / (
                f"rep_{repetition:02d}_rho_{rho:.2f}_train.csv"
            )
            sampled.to_csv(path, index=False)
            
def test_training_centers_produce_balanced_labels():
    df = _make_balanced_metadata(50)
    train_df = df[df["center"].isin([0, 3, 4])]

    out = sample_with_center_tumor_alignment(
        train_df,
        rho=0.75,
        n_samples_per_center=40,
        seed=42,
        centers=(0, 3, 4),
    )

    assert len(out) == 120
    assert out["center"].value_counts().to_dict() == {0: 40, 3: 40, 4: 40}
    assert out["tumor"].value_counts().to_dict() == {0: 60, 1: 60}
    assert compute_alignment(out) == pytest.approx(0.75)


def test_sampling_is_nested_across_rhos_for_same_seed():
    df = _make_balanced_metadata(50)
    train_df = df[df["center"].isin([0, 3, 4])]

    low = sample_with_center_tumor_alignment(
        train_df, 0.50, 40, 42, centers=(0, 3, 4)
    )
    high = sample_with_center_tumor_alignment(
        train_df, 0.75, 40, 42, centers=(0, 3, 4)
    )

    for center, preferred in ((0, 0), (3, 1)):
        low_ids = set(low.loc[
            (low["center"] == center) & (low["tumor"] == preferred),
            "image_id",
        ])
        high_ids = set(high.loc[
            (high["center"] == center) & (high["tumor"] == preferred),
            "image_id",
        ])
        assert low_ids.issubset(high_ids)
