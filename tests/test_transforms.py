import pytest
import torch
from PIL import Image

from skinlesion.transforms import build_transforms


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("size", [64, 224])
@pytest.mark.parametrize("wh", [(600, 450), (300, 400), (50, 40)])
def test_transform_output_shape(train, size, wh):
    img = Image.new("RGB", wh, color=(180, 120, 90))
    x = build_transforms(train, size)(img)
    assert isinstance(x, torch.Tensor)
    assert x.shape == (3, size, size)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()


def test_eval_transform_is_deterministic():
    img = Image.effect_noise((120, 90), 50).convert("RGB")
    tf = build_transforms(False, 64)
    assert torch.equal(tf(img), tf(img))
