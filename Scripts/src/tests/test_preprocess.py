from PIL import Image

from src.model.preprocess import dinov2_view


def test_dinov2_view_size():
    assert dinov2_view(Image.new("RGB", (384, 200)), 448).size == (448, 448)
