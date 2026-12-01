"""Model construction and checkpoint I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

from skinlesion.constants import CLASSES


@dataclass
class ModelSpec:
    """Everything needed to rebuild a trained model for inference."""

    arch: str = "mobilenetv3_large_100"
    num_classes: int = len(CLASSES)
    image_size: int = 224
    classes: list[str] = field(default_factory=lambda: list(CLASSES))
    drop_rate: float = 0.2


def build_model(spec: ModelSpec, pretrained: bool = True) -> nn.Module:
    """Create a timm backbone with a fresh `num_classes` classification head."""
    model = timm.create_model(
        spec.arch,
        pretrained=pretrained,
        num_classes=spec.num_classes,
        drop_rate=spec.drop_rate,
    )
    # Zero-init the new head so training starts from uniform predictions
    # (loss = ln K) instead of large random logits, which destabilises
    # fine-tuning with heavily class-weighted loss.
    head = model.get_classifier()
    if isinstance(head, nn.Linear):
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    return model


def save_checkpoint(
    path: str | Path, model: nn.Module, spec: ModelSpec, extra: dict[str, Any] | None = None
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"spec": asdict(spec), "state_dict": model.state_dict(), "extra": extra or {}},
        path,
    )


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, ModelSpec, dict[str, Any]]:
    """Load a checkpoint written by :func:`save_checkpoint` (model in eval mode)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    spec = ModelSpec(**ckpt["spec"])
    model = build_model(spec, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, spec, ckpt.get("extra", {})
