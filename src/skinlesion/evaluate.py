"""Evaluate a trained checkpoint on a held-out split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from skinlesion.data import LesionDataset, load_metadata
from skinlesion.metrics import compute_metrics, format_report
from skinlesion.model import load_checkpoint
from skinlesion.transforms import build_transforms


@torch.no_grad()
def predict_loader(
    model: nn.Module, loader: DataLoader, device: torch.device | str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``model`` over ``loader``; return (labels, softmax probabilities)."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--metadata", default=Path("data/ham10000/splits.csv"), type=Path)
    p.add_argument("--image-dir", default=Path("data/ham10000/images"), type=Path)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", default=64, type=int)
    p.add_argument("--num-workers", default=4, type=int)
    p.add_argument("--output", type=Path, help="write metrics JSON here")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, spec, _ = load_checkpoint(args.checkpoint, device)
    df = load_metadata(args.metadata)
    if "split" not in df.columns:
        raise SystemExit(f"{args.metadata} has no 'split' column; run skin-prepare first")
    df = df[df["split"] == args.split]
    ds = LesionDataset(df, args.image_dir, build_transforms(False, spec.image_size))
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
    y, probs = predict_loader(model, loader, device)
    metrics = compute_metrics(y, probs, spec.classes)
    print(f"[{args.split}] {args.checkpoint}")
    print(format_report(metrics))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
