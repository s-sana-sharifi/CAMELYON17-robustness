import numpy as np
import pandas as pd
import pytest

from src.data.sampling import sample_patches_by_patient


def make_metadata(patients):
    rows = []
    for pat, n in patients.items():
        for i in range(n):
            rows.append({"patient": pat, "patch_id": f"{pat}_{i}"})
    return pd.DataFrame(rows)


def test_samples_exact_number_per_patient():
    df = make_metadata({1: 10, 2: 20, 3: 30})
    out = sample_patches_by_patient(df, n_samples=5, seed=42)

    cnts = out["patient"].value_counts().sort_index()
    exp = pd.Series({1: 5, 2: 5, 3: 5})
    exp.index.name = "patient"
    pd.testing.assert_series_equal(cnts, exp, check_names=False)


def test_samples_without_replacement():
    df = make_metadata({1: 10, 2: 10})
    out = sample_patches_by_patient(df, n_samples=5, seed=42)
    assert out.index.is_unique


def test_sampling_is_reproducible():
    df = make_metadata({1: 10, 2: 10, 3: 10})
    s1 = sample_patches_by_patient(df, n_samples=5, seed=42)
    s2 = sample_patches_by_patient(df, n_samples=5, seed=42)
    pd.testing.assert_frame_equal(s1, s2)


def test_different_seeds_can_produce_different_samples():
    # make sure diff seeds actually change the draw
    df = make_metadata({1: 20, 2: 20})
    s1 = sample_patches_by_patient(df, n_samples=5, seed=42)
    s2 = sample_patches_by_patient(df, n_samples=5, seed=123)
    assert not s1.index.equals(s2.index)


def test_patient_identity_is_preserved():
    df = make_metadata({1: 10, 2: 10, 3: 10})
    out = sample_patches_by_patient(df, n_samples=5, seed=42)
    assert set(out['patient']) == {1, 2, 3}


def test_sampled_index_is_unique():
    df = make_metadata({1: 10, 2: 10, 3: 10})
    out = sample_patches_by_patient(df, n_samples=5, seed=42)
    assert out.index.is_unique


def test_insufficient_patches_raises_value_error():
    df = make_metadata({1: 10, 2: 3})
    with pytest.raises(ValueError):
        sample_patches_by_patient(df, n_samples=5, seed=42)


def test_invalid_n_samples_raises_value_error():
    df = make_metadata({1: 10})
    with pytest.raises(ValueError):
        sample_patches_by_patient(df, n_samples=0, seed=42)


def test_missing_patient_column_raises_key_error():
    df = pd.DataFrame({"patch_id": ["a", "b", "c"]})
    with pytest.raises(KeyError):
        sample_patches_by_patient(df, n_samples=1, seed=42)


def test_seed_must_be_integer():
    df = make_metadata({1: 10})
    with pytest.raises(TypeError):
        sample_patches_by_patient(df, n_samples=5, seed="42")