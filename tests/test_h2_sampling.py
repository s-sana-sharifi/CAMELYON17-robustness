
import pandas as pd
import pytest

from src.data.splits import SPLIT_TO_ID
from src.experiments.spurious import (
    compute_alignment,
    prepare_h2_samples,
)


def _make_official_metadata():
    rows = []
    image_id = 0
    patient_id = 0

    # Official training centers: 0, 3, 4.
    for center in (0, 3, 4):
        for tumor in (0, 1):
            for _ in range(30):
                rows.append({
                    "image_id": image_id,
                    "patient": patient_id,
                    "center": center,
                    "tumor": tumor,
                    "split": SPLIT_TO_ID["train"],
                })
                image_id += 1
                patient_id += 1

    # ID validation samples from training centers.
    for center in (0, 3, 4):
        rows.append({
            "image_id": image_id,
            "patient": patient_id,
            "center": center,
            "tumor": 0,
            "split": SPLIT_TO_ID["id_val"],
        })
        image_id += 1
        patient_id += 1

    # OOD validation: center 1.
    rows.append({
        "image_id": image_id,
        "patient": patient_id,
        "center": 1,
        "tumor": 1,
        "split": SPLIT_TO_ID["train"],
    })
    image_id += 1
    patient_id += 1

    # OOD test: center 2.
    rows.append({
        "image_id": image_id,
        "patient": patient_id,
        "center": 2,
        "tumor": 0,
        "split": SPLIT_TO_ID["train"],
    })

    return pd.DataFrame(rows)


def test_prepare_h2_samples_uses_official_splits(tmp_path):
    metadata = _make_official_metadata()

    prepare_h2_samples(
        metadata,
        tmp_path,
        n_samples_per_center=20,
        repetitions=5,
        seed=42,
    )

    train_files = sorted(tmp_path.glob("rep_*_rho_*_train.csv"))
    assert len(train_files) == 20

    id_val = pd.read_csv(tmp_path / "id_val.csv")
    val = pd.read_csv(tmp_path / "val.csv")

    assert set(id_val["center"]) == {0, 3, 4}
    assert set(val["center"]) == {1}

    # The official test split must not be exported.
    assert not (tmp_path / "test.csv").exists()

    for path in train_files:
        sampled = pd.read_csv(path)

        assert len(sampled) == 60
        assert sampled["center"].value_counts().to_dict() == {
            0: 20, 3: 20, 4: 20
        }
        assert sampled["tumor"].value_counts().to_dict() == {
            0: 30, 1: 30
        }


def test_prepare_h2_samples_rejects_patient_leakage(tmp_path):
    metadata = _make_official_metadata()

    train_patient = metadata.loc[
        metadata["center"] == 0, "patient"
    ].iloc[0]

    id_val_index = metadata.index[
        metadata["split"] == SPLIT_TO_ID["id_val"]
    ][0]

    metadata.loc[id_val_index, "patient"] = train_patient

    with pytest.raises(ValueError, match="patient leakage"):
        prepare_h2_samples(
            metadata,
            tmp_path,
            n_samples_per_center=20,
            repetitions=5,
            seed=42,
        )
