import json

import numpy as np
import pytest
import torch
from PIL import Image

from skinlesion.constants import CLASSES
from skinlesion.metrics import compute_metrics
from skinlesion.model import ModelSpec, build_model, load_checkpoint, save_checkpoint
from skinlesion.predict import Predictor
from skinlesion.train import TrainConfig, train

# Tiny, randomly initialised backbone so tests are fast and need no downloads.
TINY_ARCH = "mobilenetv3_small_050"
TINY_SIZE = 64


@pytest.fixture(scope="module")
def trained(smoke_data, tmp_path_factory):
    csv_path, image_dir = smoke_data
    out = tmp_path_factory.mktemp("run")
    cfg = TrainConfig(
        metadata=str(csv_path),
        image_dir=str(image_dir),
        output_dir=str(out),
        arch=TINY_ARCH,
        pretrained=False,
        image_size=TINY_SIZE,
        epochs=1,
        batch_size=8,
        max_steps_per_epoch=1,
        num_workers=0,
        device="cpu",
        seed=0,
    )
    return out, train(cfg)


def test_one_step_training_runs_end_to_end(trained):
    out, result = trained
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    assert len(result["history"]) == 1
    assert np.isfinite(result["history"][0]["train_loss"])
    test_m = json.loads((out / "metrics_test.json").read_text())
    assert 0.0 <= test_m["balanced_accuracy"] <= 1.0
    assert "melanoma" in test_m and len(test_m["confusion_matrix"]["matrix"]) == len(CLASSES)


@pytest.mark.parametrize("balance", ["sampler", "none"])
def test_other_balance_strategies(smoke_data, tmp_path, balance):
    csv_path, image_dir = smoke_data
    cfg = TrainConfig(
        metadata=str(csv_path),
        image_dir=str(image_dir),
        output_dir=str(tmp_path),
        arch=TINY_ARCH,
        pretrained=False,
        image_size=TINY_SIZE,
        epochs=1,
        batch_size=8,
        max_steps_per_epoch=1,
        num_workers=0,
        device="cpu",
        balance=balance,
    )
    assert np.isfinite(train(cfg)["history"][0]["train_loss"])


def test_training_step_updates_weights():
    spec = ModelSpec(arch=TINY_ARCH, image_size=TINY_SIZE)
    model = build_model(spec, pretrained=False)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = torch.randn(4, 3, TINY_SIZE, TINY_SIZE), torch.tensor([0, 1, 4, 5])
    torch.nn.functional.cross_entropy(model(x), y).backward()
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


def test_predict_returns_probability_vector(trained, smoke_data):
    out, _ = trained
    _, image_dir = smoke_data
    predictor = Predictor(out / "best.pt")
    for src in [next(image_dir.glob("*.jpg")), Image.new("RGB", (640, 480), (200, 150, 120))]:
        probs = predictor.predict(src)
        assert list(probs) == CLASSES
        values = np.array(list(probs.values()))
        assert np.all(values >= 0) and np.all(values <= 1)
        assert values.sum() == pytest.approx(1.0, abs=1e-5)


def test_checkpoint_roundtrip(tmp_path):
    spec = ModelSpec(arch=TINY_ARCH, image_size=TINY_SIZE)
    model = build_model(spec, pretrained=False).eval()
    save_checkpoint(tmp_path / "m.pt", model, spec)
    loaded, spec2, _ = load_checkpoint(tmp_path / "m.pt")
    assert spec2 == spec
    x = torch.randn(2, 3, TINY_SIZE, TINY_SIZE)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))


def test_metrics_on_known_predictions():
    y = np.array([0, 1, 2, 3, 4, 4, 5, 6])
    probs = np.eye(7)[[0, 1, 2, 3, 4, 5, 5, 6]]  # one melanoma missed (predicted nv)
    m = compute_metrics(y, probs)
    assert m["melanoma"]["sensitivity"] == pytest.approx(0.5)
    assert m["melanoma"]["fn"] == 1
    assert m["balanced_accuracy"] == pytest.approx((6 + 0.5) / 7)
    assert m["confusion_matrix"]["matrix"][4][5] == 1
