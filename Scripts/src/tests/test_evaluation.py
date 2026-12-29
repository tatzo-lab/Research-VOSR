import math

import numpy as np
from PIL import Image

from src.evaluation import psnr_y, ssim_y


def test_identical_images():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    assert math.isinf(psnr_y(img, img)) and abs(ssim_y(img, img) - 1.0) < 1e-9


def test_psnr_known_value():
    a = Image.new("RGB", (16, 16), (100, 100, 100))
    b = Image.new("RGB", (16, 16), (110, 110, 110))
    y = abs(np.asarray(a.convert("YCbCr"))[0, 0, 0].astype(float) - np.asarray(b.convert("YCbCr"))[0, 0, 0])
    assert abs(psnr_y(a, b) - 20 * math.log10(255 / y)) < 1e-6
