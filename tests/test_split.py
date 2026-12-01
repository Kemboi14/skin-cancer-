import numpy as np
import pandas as pd
import pytest

from skinlesion.constants import CLASSES
from skinlesion.data import (
    assert_no_lesion_leakage,
    inverse_frequency_weights,
    load_metadata,
    split_by_lesion,
)


def _fake_metadata(seed: int = 0) -> pd.DataFrame:
    """HAM10000-like imbalance with a variable number of images per lesion."""
    rng = np.random.default_rng(seed)
    freqs = np.array([327, 514, 1099, 115, 1113, 6705, 142]) / 10015
    rows, img = [], 0
    for lesion in range(1500):
        dx = CLASSES[rng.choice(len(CLASSES), p=freqs)]
        for _ in range(rng.integers(1, 5)):
            rows.append({"lesion_id": f"HAM_{lesion:07d}", "image_id": f"ISIC_{img:07d}", "dx": dx})
            img += 1
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_no_lesion_leakage(seed):
    df = split_by_lesion(_fake_metadata(seed), seed=seed)
    assert set(df["split"]) == {"train", "val", "test"}
    assert_no_lesion_leakage(df)
    groups = [set(df.loc[df.split == s, "lesion_id"]) for s in ("train", "val", "test")]
    assert (
        not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    )


def test_split_covers_every_image_once_and_is_stratified():
    meta = _fake_metadata()
    df = split_by_lesion(meta, val_frac=0.15, test_frac=0.15, seed=0)
    assert len(df) == len(meta) and df["image_id"].is_unique
    fracs = df["split"].value_counts(normalize=True)
    assert 0.6 < fracs["train"] < 0.8
    assert 0.1 < fracs["val"] < 0.2 and 0.1 < fracs["test"] < 0.2
    # every class, including rare ones, is present in every split
    for s in ("train", "val", "test"):
        assert set(df.loc[df.split == s, "dx"]) == set(CLASSES)


def test_split_is_deterministic():
    meta = _fake_metadata()
    a = split_by_lesion(meta, seed=7)["split"].tolist()
    b = split_by_lesion(meta, seed=7)["split"].tolist()
    assert a == b


def test_leakage_detector_fires():
    df = pd.DataFrame(
        {
            "lesion_id": ["L1", "L1", "L2"],
            "image_id": ["a", "b", "c"],
            "split": ["train", "test", "val"],
        }
    )
    with pytest.raises(AssertionError):
        assert_no_lesion_leakage(df)


def test_smoke_metadata_loads_and_splits(smoke_data):
    csv_path, _ = smoke_data
    df = split_by_lesion(load_metadata(csv_path), seed=0)
    assert_no_lesion_leakage(df)


def test_load_metadata_rejects_conflicting_lesion_labels(tmp_path):
    p = tmp_path / "m.csv"
    pd.DataFrame({"lesion_id": ["L1", "L1"], "image_id": ["a", "b"], "dx": ["mel", "nv"]}).to_csv(
        p, index=False
    )
    with pytest.raises(ValueError, match="conflicting"):
        load_metadata(p)


def test_inverse_frequency_weights_balance_classes():
    labels = np.array([0] * 90 + [1] * 10)
    w = inverse_frequency_weights(labels, num_classes=3)
    assert w[2] == 0  # absent class
    # weighted mass per present class is equal
    assert np.isclose(w[0] * 90, w[1] * 10)
