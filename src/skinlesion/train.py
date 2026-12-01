"""Train a transfer-learning classifier on HAM10000 (or the smoke dataset)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from skinlesion.constants import CLASSES
from skinlesion.data import (
    LesionDataset,
    assert_no_lesion_leakage,
    class_counts,
    inverse_frequency_weights,
    load_metadata,
    split_by_lesion,
)
from skinlesion.evaluate import predict_loader
from skinlesion.metrics import compute_metrics, format_report
from skinlesion.model import ModelSpec, build_model, load_checkpoint, save_checkpoint
from skinlesion.transforms import build_transforms


@dataclass
class TrainConfig:
    metadata: str = "data/ham10000/splits.csv"
    image_dir: str = "data/ham10000/images"
    output_dir: str = "runs/mobilenetv3"
    arch: str = "mobilenetv3_large_100"
    pretrained: bool = True
    image_size: int = 224
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    label_smoothing: float = 0.1
    # Class-imbalance strategy: "loss" = inverse-frequency weighted cross-entropy,
    # "sampler" = inverse-frequency WeightedRandomSampler, "none" = plain CE.
    balance: str = "loss"
    balance_power: float = 1.0
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42
    num_workers: int = 4
    max_steps_per_epoch: int | None = None  # for smoke tests / quick debugging
    device: str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds any library using the global RNG
    torch.manual_seed(seed)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Run training; returns a dict with paths and val/test metrics."""
    if cfg.balance not in {"loss", "sampler", "none"}:
        raise ValueError(f"unknown balance strategy {cfg.balance!r}")
    seed_everything(cfg.seed)
    device = _resolve_device(cfg.device)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    df = load_metadata(cfg.metadata)
    if "split" not in df.columns:
        df = split_by_lesion(df, cfg.val_frac, cfg.test_frac, cfg.seed)
    assert_no_lesion_leakage(df)
    df.to_csv(out / "splits_used.csv", index=False)

    spec = ModelSpec(arch=cfg.arch, image_size=cfg.image_size)
    tf_train = build_transforms(True, cfg.image_size)
    tf_eval = build_transforms(False, cfg.image_size)
    train_ds = LesionDataset(df[df.split == "train"], cfg.image_dir, tf_train)
    val_ds = LesionDataset(df[df.split == "val"], cfg.image_dir, tf_eval)
    test_ds = LesionDataset(df[df.split == "test"], cfg.image_dir, tf_eval)
    counts = class_counts(train_ds.labels)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} images")
    print(
        "train class counts: " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts, strict=True))
    )

    class_w = inverse_frequency_weights(train_ds.labels, power=cfg.balance_power)
    sampler = None
    if cfg.balance == "sampler":
        sample_w = class_w[torch.from_numpy(train_ds.labels.copy())].double()
        sampler = WeightedRandomSampler(sample_w, num_samples=len(train_ds), replacement=True)
    loader_kw: dict[str, Any] = {
        "num_workers": cfg.num_workers,
        "persistent_workers": cfg.num_workers > 0,
        "pin_memory": device.type == "cuda",
    }
    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=len(train_ds) > cfg.batch_size,
        generator=g,
        **loader_kw,
    )
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size * 2, **loader_kw)
    test_dl = DataLoader(test_ds, batch_size=cfg.batch_size * 2, **loader_kw)

    model = build_model(spec, pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_w.to(device) if cfg.balance == "loss" else None,
        label_smoothing=cfg.label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_dl)
    if cfg.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    total = max(1, steps_per_epoch * cfg.epochs)
    warmup = int(cfg.warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_path, last_path = out / "best.pt", out / "last.pt"
    best_score, history = -1.0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        bar = tqdm(train_dl, total=steps_per_epoch, desc=f"epoch {epoch}/{cfg.epochs}")
        for step, (x, y) in enumerate(bar):
            if step >= steps_per_epoch:
                break
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(y)
            seen += len(y)
            bar.set_postfix(loss=f"{running / seen:.4f}")
        y_val, p_val = predict_loader(model, val_dl, device)
        val_m = compute_metrics(y_val, p_val)
        rec = {
            "epoch": epoch,
            "train_loss": running / max(1, seen),
            "val_balanced_accuracy": val_m["balanced_accuracy"],
            "val_accuracy": val_m["accuracy"],
            "val_melanoma_sensitivity": val_m["melanoma"]["sensitivity"],
            "seconds": time.time() - t0,
        }
        history.append(rec)
        print(json.dumps(rec))
        save_checkpoint(last_path, model, spec, {"epoch": epoch})
        if val_m["balanced_accuracy"] > best_score:
            best_score = val_m["balanced_accuracy"]
            save_checkpoint(best_path, model, spec, {"epoch": epoch, "val": val_m})
    (out / "history.json").write_text(json.dumps(history, indent=2))

    # Final, single evaluation of the best-on-validation model on the test split.
    best_model, _, extra = load_checkpoint(best_path, device)
    y_val, p_val = predict_loader(best_model, val_dl, device)
    y_test, p_test = predict_loader(best_model, test_dl, device)
    val_m, test_m = compute_metrics(y_val, p_val), compute_metrics(y_test, p_test)
    (out / "metrics_val.json").write_text(json.dumps(val_m, indent=2))
    (out / "metrics_test.json").write_text(json.dumps(test_m, indent=2))
    print(f"\nbest epoch {extra.get('epoch')} (by val balanced accuracy)")
    print("== validation ==\n" + format_report(val_m))
    print("== test ==\n" + format_report(test_m))
    return {
        "best_checkpoint": str(best_path),
        "best_epoch": extra.get("epoch"),
        "history": history,
        "val": val_m,
        "test": test_m,
    }


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", default=d.metadata, help="CSV (with optional 'split' column)")
    p.add_argument("--image-dir", default=d.image_dir)
    p.add_argument("--output-dir", default=d.output_dir)
    p.add_argument("--arch", default=d.arch, help="any timm model name")
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--warmup-epochs", type=float, default=d.warmup_epochs)
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--balance", choices=["loss", "sampler", "none"], default=d.balance)
    p.add_argument("--balance-power", type=float, default=d.balance_power)
    p.add_argument("--val-frac", type=float, default=d.val_frac)
    p.add_argument("--test-frac", type=float, default=d.test_frac)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    p.add_argument("--max-steps-per-epoch", type=int, default=None)
    p.add_argument("--device", default=d.device, help="auto | cpu | cuda | mps")
    return TrainConfig(**vars(p.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
