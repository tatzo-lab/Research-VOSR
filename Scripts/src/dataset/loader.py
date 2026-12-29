"""入力の読み込み、デコード、拡大、テンソル化。"""
import io

import numpy as np
import torch
from PIL import Image


def decode_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def bicubic_upsample(lr: Image.Image, scale: int) -> Image.Image:
    """公式実装と同じく、入力を出力サイズまで bicubic で拡大する。"""
    return lr.resize((lr.width * scale, lr.height * scale), Image.BICUBIC)


def to_model_tensor(img: Image.Image, device: str) -> torch.Tensor:
    """[-1, 1] の (1, 3, H, W) テンソルにする。"""
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x.unsqueeze(0) * 2.0 - 1.0).to(device)
