"""Metadata loading, leakage-free splitting, and the PyTorch dataset."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from skinlesion.constants import CLASSES

REQUIRED_COLUMNS = ("lesion_id", "image_id", "dx")
SPLITS = ("train", "val", "test")


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Read HAM10000-style metadata and validate the columns we rely on."""
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {missing}")
    unknown = sorted(set(df["dx"]) - set(CLASSES))
    if unknown:
        raise ValueError(f"{csv_path}: unknown dx labels {unknown}")
    if df["image_id"].duplicated().any():
        raise ValueError(f"{csv_path}: duplicate image_id values")
    # Each lesion must have a single diagnosis, otherwise grouping is ill-defined.
    per_lesion = df.groupby("lesion_id")["dx"].nunique()
    if (per_lesion > 1).any():
        bad = per_lesion[per_lesion > 1].index.tolist()[:5]
        raise ValueError(f"{csv_path}: lesions with conflicting dx, e.g. {bad}")
    return df


def _group_fold(df: pd.DataFrame, holdout_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (keep_idx, holdout_idx), grouped by lesion and stratified by dx."""
    n_splits = max(2, round(1.0 / holdout_frac))
    n_groups = df["lesion_id"].nunique()
    if n_groups < n_splits:
        raise ValueError(f"need at least {n_splits} lesions to split, got {n_groups}")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep, hold = next(sgkf.split(df, df["dx"], groups=df["lesion_id"]))
    return keep, hold


def split_by_lesion(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> pd.DataFrame:
    """Assign every image to train/val/test so that no lesion spans two splits.

    HAM10000 contains several images of the same lesion (same ``lesion_id``).
    A naive per-image random split puts near-duplicate photos of one lesion in
    both train and test and inflates test metrics. We therefore split on
    ``lesion_id`` groups, stratified by diagnosis so rare classes appear in
    every split. Fractions are approximate (they are realised as 1/k folds).
    """
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to < 1")
    df = df.reset_index(drop=True).copy()
    df["split"] = "train"

    rest_idx, test_idx = _group_fold(df, test_frac, seed)
    df.loc[test_idx, "split"] = "test"

    rest = df.iloc[rest_idx]
    _, val_local = _group_fold(rest.reset_index(drop=True), val_frac / (1 - test_frac), seed + 1)
    df.loc[rest.index[val_local], "split"] = "val"
    return df


def assert_no_lesion_leakage(df: pd.DataFrame) -> None:
    """Raise if any lesion_id appears in more than one split."""
    n = df.groupby("lesion_id")["split"].nunique()
    leaked = n[n > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} lesions leak across splits, e.g. {leaked.index[:5]}")


def class_counts(labels: np.ndarray | list[int], num_classes: int = len(CLASSES)) -> np.ndarray:
    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)


def inverse_frequency_weights(
    labels: np.ndarray | list[int], num_classes: int = len(CLASSES), power: float = 1.0
) -> torch.Tensor:
    """Per-class weights ``(N / (K * n_c)) ** power``; power=1 equalises classes.

    Classes absent from ``labels`` get weight 0 (they cannot contribute anyway).
    """
    counts = class_counts(labels, num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    weights[present] = (counts.sum() / (present.sum() * counts[present])) ** power
    return torch.tensor(weights, dtype=torch.float32)


class LesionDataset(Dataset):
    """Images listed in a metadata frame, returned as ``(tensor, class_index)``."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        ext: str = ".jpg",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.ext = ext
        self.labels = self.df["dx"].map(CLASSES.index).to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def image_path(self, i: int) -> Path:
        return self.image_dir / f"{self.df.at[i, 'image_id']}{self.ext}"

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.image_path(i)) as im:
            img = im.convert("RGB")
        x = self.transform(img) if self.transform else img
        return x, int(self.labels[i])


def make_smoke_dataset(
    root: str | Path,
    lesions_per_class: int = 8,
    images_per_lesion: int = 2,
    image_size: tuple[int, int] = (80, 60),
    seed: int = 0,
) -> tuple[Path, Path]:
    """Write a tiny synthetic HAM10000-shaped dataset of random images.

    Used by tests and ``skin-prepare --smoke`` to exercise the full pipeline
    without the real (licence-restricted, ~2.8 GB) data. The images are noise
    with a class-dependent tint, so they are meaningless clinically.

    Returns ``(metadata_csv, image_dir)``.
    """
    root = Path(root)
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    n = 0
    for c, dx in enumerate(CLASSES):
        tint = np.array([(37 * c) % 256, (91 * c) % 256, (151 * c) % 256], dtype=np.int16)
        for _ in range(lesions_per_class):
            lesion_id = f"SMOKE_{len(rows) // images_per_lesion:07d}"
            for _ in range(images_per_lesion):
                image_id = f"SMOKE_IMG_{n:07d}"
                n += 1
                noise = rng.integers(-40, 40, size=(image_size[1], image_size[0], 3))
                arr = np.clip(tint + 100 + noise, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(image_dir / f"{image_id}.jpg", quality=90)
                rows.append({"lesion_id": lesion_id, "image_id": image_id, "dx": dx})
    csv_path = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, image_dir
