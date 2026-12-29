"""推論の本体。式(2)の復元向けガイダンスは公式の sample_multistep_fm が実装している。"""
import torch
from PIL import Image

from ..dataset.loader import bicubic_upsample, to_model_tensor
from ..schemas.common import InferParams
from .postprocess import decode, to_image
from .preprocess import build_conditions


class VOSRUpscaler:
    def __init__(self, bundle):
        self.bundle = bundle

    @torch.no_grad()
    def upscale(self, lr: Image.Image, params: InferParams) -> Image.Image:
        b = self.bundle
        ref = bicubic_upsample(lr, params.upscale)
        lq = to_model_tensor(ref, b.device)
        c_str, c_sem, stats = build_conditions(b, lq)
        # cfg_scale を省いたときは公式スクリプトの既定値（2.0）を使う
        b.vosr.cfg_scale = 2.0 if params.cfg_scale is None else params.cfg_scale
        torch.manual_seed(params.seed)
        torch.cuda.manual_seed_all(params.seed)
        if b.multi_step:
            latent = b.vosr.sample_multistep_fm(b.dit, c_str, n_steps=params.steps or 25, venc_fea=c_sem)
        else:
            latent = b.vosr.sample_onestep(b.dit, c_str, n_steps=params.steps or 1, venc_fea=c_sem)
        return to_image(b, decode(b, latent, stats), ref)
