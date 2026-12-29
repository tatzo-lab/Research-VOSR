import io

import torch
from PIL import Image

from src.dataset import bicubic_upsample, decode_image, degrade, make_pair, to_model_tensor
from src.dataset.samples import chart_values


def test_degrade_size_and_mode():
    gt = Image.new("RGB", (384, 384), (120, 30, 200))
    lr = degrade(gt)
    assert lr.size == (96, 96) and lr.mode == "RGB"


def test_make_pair_synthetic_is_deterministic():
    a, b = make_pair("chart"), make_pair("chart")
    assert a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()
    assert len(chart_values()) == 8


def test_tensor_range_and_shape():
    x = to_model_tensor(Image.new("RGB", (8, 6), (255, 0, 128)), "cpu")
    assert x.shape == (1, 3, 6, 8)
    assert torch.isclose(x.max(), torch.tensor(1.0)) and torch.isclose(x.min(), torch.tensor(-1.0))


def test_decode_and_upsample():
    buf = io.BytesIO()
    Image.new("RGB", (10, 7)).save(buf, format="PNG")
    assert bicubic_upsample(decode_image(buf.getvalue()), 4).size == (40, 28)
