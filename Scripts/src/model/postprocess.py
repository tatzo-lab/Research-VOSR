"""デコードと色合わせ（公式実装の wavelet 補正）。"""
import torch
from PIL import Image


@torch.no_grad()
def decode(bundle, latent, stats) -> torch.Tensor:
    mean, std = stats
    return bundle.official.decode_dispatch(bundle.vae, latent, bundle.args, mean, std, bundle.light_decoder)


def to_image(bundle, sr: torch.Tensor, reference: Image.Image) -> Image.Image:
    """[-1,1] のテンソルを画像にし、低周波の色を拡大済み入力に合わせる。"""
    x = (sr[0].float().cpu() * 0.5 + 0.5).clamp(0, 1)
    img = Image.fromarray((x.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
    return bundle.official.wavelet_color_fix(img, reference)
