"""論文の2つの条件を作る。入力の潜在（VAE に通したもの）と DINOv2 の特徴。"""
import torch
from PIL import Image


def dinov2_view(img: Image.Image, size: int = 448) -> Image.Image:
    """DINOv2 に渡す前の画像（公式実装は 448px に bicubic で揃える）。モデル不要。"""
    return img.resize((size, size), Image.BICUBIC)


@torch.no_grad()
def build_conditions(bundle, lq: torch.Tensor):
    """c_str = E(I_LR)（拡大済み入力の VAE 潜在）と c_sem = V(I_LR)（DINOv2 の中間層の特徴）。"""
    off, args = bundle.official, bundle.args
    c_str, mean, std = off.encode_dispatch(bundle.vae, lq, args, bundle.device)
    c_sem = off.get_venc_features(bundle.venc, lq, args)
    return c_str, c_sem, (mean, std)
