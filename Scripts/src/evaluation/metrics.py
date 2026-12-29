"""指標。論文と同じく PSNR と SSIM は YCbCr の Y チャンネルで計算する。"""
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _y(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("YCbCr"))[..., 0].astype(np.float64)


def psnr_y(pred: Image.Image, gt: Image.Image) -> float:
    return float(peak_signal_noise_ratio(_y(gt), _y(pred), data_range=255))


def ssim_y(pred: Image.Image, gt: Image.Image) -> float:
    return float(structural_similarity(_y(gt), _y(pred), data_range=255))
