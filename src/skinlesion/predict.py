"""Inference: class probabilities for a single dermoscopic image.

RESEARCH / EDUCATION ONLY - NOT A MEDICAL DEVICE. See the README.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from skinlesion.constants import CLASS_NAMES, DISCLAIMER
from skinlesion.model import load_checkpoint
from skinlesion.transforms import build_transforms


class Predictor:
    """Loads a checkpoint once and returns ``{class: probability}`` per image."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model, self.spec, self.extra = load_checkpoint(checkpoint, self.device)
        self.transform = build_transforms(False, self.spec.image_size)

    @torch.no_grad()
    def predict(self, image: Image.Image | str | Path) -> dict[str, float]:
        if not isinstance(image, Image.Image):
            with Image.open(image) as im:
                image = im.convert("RGB")
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x).float(), dim=1)[0].cpu()
        return {c: float(p) for c, p in zip(self.spec.classes, probs, strict=True)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = p.parse_args(argv)

    predictor = Predictor(args.checkpoint)
    results = {str(path): predictor.predict(path) for path in args.images}
    if args.json:
        print(json.dumps({"disclaimer": DISCLAIMER, "predictions": results}, indent=2))
        return
    print(f"WARNING: {DISCLAIMER}\n")
    for path, probs in results.items():
        print(path)
        for c, prob in sorted(probs.items(), key=lambda kv: -kv[1]):
            print(f"  {prob:6.1%}  {c:<6} {CLASS_NAMES[c]}")


if __name__ == "__main__":
    main()
