"""Train a Random Forest baseline on HAM10000 (or the smoke dataset).

This provides a simple, non-deep-learning baseline using handcrafted image
features (resized pixel values + color histograms). It is intentionally simple
and fast on CPU, but it is NOT a medical device and should not be used for
diagnosis. See README / DISCLAIMER.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from skinlesion.constants import CLASSES, DISCLAIMER
from skinlesion.data import (
    assert_no_lesion_leakage,
    class_counts,
    load_metadata,
    make_smoke_dataset,
    split_by_lesion,
)
from skinlesion.metrics import compute_metrics, format_report


@dataclass
class RFConfig:
    metadata: str = "data/ham10000/splits.csv"
    image_dir: str = "data/ham10000/images"
    output_dir: str = "runs/random_forest"
    image_size: int = 64
    n_estimators: int = 300
    max_depth: int | None = None
    min_samples_leaf: int = 1
    class_weight: str | None = "balanced"
    n_jobs: int = -1
    seed: int = 42
    val_frac: float = 0.15
    test_frac: float = 0.15


def _resolve_path(base: Path, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p)


def extract_features(image_path: Path, image_size: int) -> np.ndarray:
    """Extract simple features: resized RGB pixels + per-channel histograms."""
    with Image.open(image_path) as im:
        img = im.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    pixels = arr.reshape(-1)
    # Per-channel histogram (16 bins each) captures color distribution.
    hists = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
        hists.append(hist.astype(np.float32))
    return np.concatenate([pixels, *hists])


def load_split_features(
    df, image_dir: Path, image_size: int, split: str
) -> tuple[np.ndarray, np.ndarray]:
    part = df[df["split"] == split].reset_index(drop=True)
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for i, row in part.iterrows():
        img_path = image_dir / f"{row['image_id']}.jpg"
        feats.append(extract_features(img_path, image_size))
        labels.append(CLASSES.index(row["dx"]))
        if (i + 1) % 500 == 0 or i + 1 == len(part):
            print(f"  [{split}] {i + 1}/{len(part)}")
    return np.stack(feats), np.asarray(labels, dtype=np.int64)


def train_rf(cfg: RFConfig, base_dir: Path | None = None) -> dict[str, Any]:
    base = base_dir or Path.cwd()
    out = _resolve_path(base, cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    metadata_path = _resolve_path(base, cfg.metadata)
    image_dir = _resolve_path(base, cfg.image_dir)

    # If the default HAM10000 data is missing, fall back to a smoke dataset so
    # the command still runs end-to-end. The smoke data is random noise and
    # useless for real evaluation; results will be meaningless.
    used_smoke = False
    if not metadata_path.exists() or not image_dir.exists():
        smoke_root = _resolve_path(base, "data/smoke_rf")
        print(
            f"Data not found at {metadata_path} / {image_dir}.\n"
            f"Generating synthetic smoke dataset at {smoke_root} for a runnable demo..."
        )
        metadata_path, image_dir = make_smoke_dataset(smoke_root, seed=cfg.seed)
        used_smoke = True

    df = load_metadata(metadata_path)
    if "split" not in df.columns:
        df = split_by_lesion(df, cfg.val_frac, cfg.test_frac, cfg.seed)
    assert_no_lesion_leakage(df)
    df.to_csv(out / "splits_used.csv", index=False)

    print(f"metadata={metadata_path}")
    print(f"image_dir={image_dir}")
    print(f"output_dir={out}")
    if used_smoke:
        print("WARNING: training on synthetic smoke data (random images), not real HAM10000.")

    print("Extracting features...")
    t0 = time.time()
    X_train, y_train = load_split_features(df, image_dir, cfg.image_size, "train")
    X_val, y_val = load_split_features(df, image_dir, cfg.image_size, "val")
    X_test, y_test = load_split_features(df, image_dir, cfg.image_size, "test")
    print(f"features: train={X_train.shape} val={X_val.shape} test={X_test.shape}")
    counts = class_counts(y_train)
    print("train class counts: " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts, strict=True)))

    clf = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        class_weight=cfg.class_weight,
        n_jobs=cfg.n_jobs,
        random_state=cfg.seed,
    )
    print(f"Training RandomForestClassifier(n_estimators={cfg.n_estimators}, class_weight={cfg.class_weight})...")
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    val_probs = clf.predict_proba(X_val)
    test_probs = clf.predict_proba(X_test)
    # sklearn may omit classes absent from training; align to CLASSES order.
    val_probs = _align_proba(clf, val_probs)
    test_probs = _align_proba(clf, test_probs)

    val_m = compute_metrics(y_val, val_probs)
    test_m = compute_metrics(y_test, test_probs)
    val_m["seconds"] = elapsed
    test_m["seconds"] = elapsed
    test_m["used_smoke_data"] = used_smoke

    model_path = out / "random_forest.joblib"
    joblib.dump(
        {
            "model": clf,
            "classes": list(CLASSES),
            "image_size": cfg.image_size,
            "config": asdict(cfg),
            "disclaimer": DISCLAIMER,
        },
        model_path,
    )
    (out / "metrics_val.json").write_text(json.dumps(val_m, indent=2))
    (out / "metrics_test.json").write_text(json.dumps(test_m, indent=2))

    print(f"\nSaved model: {model_path}")
    print(f"Elapsed: {elapsed:.1f}s")
    print("== validation ==\n" + format_report(val_m))
    print("== test ==\n" + format_report(test_m))
    if used_smoke:
        print("\nNOTE: Metrics above are on synthetic random images, not real dermoscopic data.")
    return {
        "model_path": str(model_path),
        "val": val_m,
        "test": test_m,
        "used_smoke_data": used_smoke,
    }


def _align_proba(clf: RandomForestClassifier, probs: np.ndarray) -> np.ndarray:
    """Align sklearn predict_proba output to CLASSES order."""
    full = np.zeros((probs.shape[0], len(CLASSES)), dtype=np.float64)
    for i, c in enumerate(clf.classes_):
        full[:, int(c)] = probs[:, i]
    # Rows should already sum to 1; normalize defensively.
    row_sums = full.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return full / row_sums


def parse_args(argv: list[str] | None = None) -> RFConfig:
    d = RFConfig()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", default=d.metadata)
    p.add_argument("--image-dir", default=d.image_dir)
    p.add_argument("--output-dir", default=d.output_dir)
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--n-estimators", type=int, default=d.n_estimators)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--min-samples-leaf", type=int, default=d.min_samples_leaf)
    p.add_argument("--class-weight", default=d.class_weight)
    p.add_argument("--n-jobs", type=int, default=d.n_jobs)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--val-frac", type=float, default=d.val_frac)
    p.add_argument("--test-frac", type=float, default=d.test_frac)
    return RFConfig(**vars(p.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    train_rf(parse_args(argv))


if __name__ == "__main__":
    main()
