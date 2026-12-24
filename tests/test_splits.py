import numpy as np
import pytest

from src.data.splits import (
    VAL_CENTER,
    TEST_CENTER,
    SPLIT_TO_ID,
    canonicalize_split,
    assign_official_split_ids,
    official_split_ids_from_hf,
)


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("train", "train"),
        ("id_val", "id_val"),
        ("val", "val"),
        ("test", "test"),
        ("validation", "val"),
        ("ood_val", "val"),
        ('id_validation', "id_val"),
    ],
)
def test_canonicalize_split_names_and_aliases(alias, canonical):
    assert canonicalize_split(alias) == canonical


def test_canonicalize_split_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown split"):
        canonicalize_split("mixed-to-test")


def test_official_center_mapping():
    # centers 0,3,4 stay in train/id_val; 1->val, 2->test
    centers = np.array([0, 3, 4, VAL_CENTER, TEST_CENTER, 0, 3])
    raw = np.array([0, 0, 0, 0, 0, 1, 1])

    s_ids = assign_official_split_ids(centers, raw)

    assert s_ids[0] == SPLIT_TO_ID["train"]
    assert s_ids[1] == SPLIT_TO_ID["train"]
    assert s_ids[2] == SPLIT_TO_ID["train"]
    assert s_ids[3] == SPLIT_TO_ID["val"]
    assert s_ids[4] == SPLIT_TO_ID["test"]
    assert s_ids[5] == SPLIT_TO_ID["id_val"]
    assert s_ids[6] == SPLIT_TO_ID["id_val"]

    src = s_ids[np.isin(centers, [0, 3, 4])]
    assert set(src.tolist()) <= {SPLIT_TO_ID["train"], SPLIT_TO_ID["id_val"]}
    assert np.all(s_ids[centers == VAL_CENTER] == SPLIT_TO_ID["val"])
    assert np.all(s_ids[centers == TEST_CENTER] == SPLIT_TO_ID["test"])


def test_hf_split_mapping():
    tr_c = np.array([0, 3, 4])
    assert np.all(official_split_ids_from_hf("train", tr_c) == SPLIT_TO_ID["train"])

    te_c = np.array([2, 2])
    assert np.all(official_split_ids_from_hf("test", te_c) == SPLIT_TO_ID["test"])

    va_c = np.array([0, 3, 4, 1])
    va_ids = official_split_ids_from_hf("validation", va_c)
    exp = [SPLIT_TO_ID["id_val"], SPLIT_TO_ID["id_val"], SPLIT_TO_ID["id_val"], SPLIT_TO_ID["val"]]
    assert va_ids.tolist() == exp