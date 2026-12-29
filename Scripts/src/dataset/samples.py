"""実験の入力を作る。写真は scikit-image の CC0／パブリックドメインの画像、文字と図表は自作。"""
import io
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GT_SIZE, SCALE, JPEG_Q = 384, 4, 40
PHOTOS = ("astronaut", "rocket", "hubble", "coffee")
SYNTHETIC = ("text", "chart")


def center_crop(img: Image.Image, size: int) -> Image.Image:
    left, top = (img.width - size) // 2, (img.height - size) // 2
    return img.crop((left, top, left + size, top + size))


def degrade(gt: Image.Image, scale: int = SCALE, quality: int = JPEG_Q) -> Image.Image:
    """1/scale に bicubic 縮小し、JPEG（品質 quality）で圧縮する。"""
    lr = gt.resize((gt.width // scale, gt.height // scale), Image.BICUBIC)
    buf = io.BytesIO()
    lr.save(buf, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _font(size: int) -> ImageFont.FreeTypeFont:
    import matplotlib

    path = pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    return ImageFont.truetype(str(path), size)


def text_image(size: int = GT_SIZE) -> Image.Image:
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    y = 12
    for px in (28, 20, 16, 13, 11):
        d.text((12, y), f"{px}px  Super-resolution 0123456789", fill="black", font=_font(px))
        y += px + 14
    d.text((12, y + 4), "LOT 7F-2291  EXP 2027/03  QTY 48", fill=(30, 30, 120), font=_font(15))
    return img


def chart_image(size: int = GT_SIZE) -> Image.Image:
    vals = np.random.default_rng(0).integers(40, 290, 8)
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    for k in range(1, 6):
        d.line((40, 340 - k * 55, 360, 340 - k * 55), fill=(200, 200, 200), width=1)
    d.line((40, 340, 360, 340), fill="black", width=2)
    d.line((40, 340, 40, 30), fill="black", width=2)
    for i, v in enumerate(vals):
        x = 55 + i * 38
        d.rectangle((x, 340 - v, x + 24, 340), fill=(60, 110, 180))
        d.text((x + 2, 345), f"Q{i + 1}", fill="black", font=_font(12))
        d.text((x - 2, 325 - v), str(int(v)), fill="black", font=_font(11))
    return img


def chart_values() -> list:
    return [int(v) for v in np.random.default_rng(0).integers(40, 290, 8)]


def ground_truth(name: str) -> Image.Image:
    if name == "text":
        return text_image()
    if name == "chart":
        return chart_image()
    from skimage import data

    return center_crop(Image.fromarray(getattr(data, name if name != "hubble" else "hubble_deep_field")()).convert("RGB"), GT_SIZE)


def make_pair(name: str):
    gt = ground_truth(name)
    return gt, degrade(gt)
