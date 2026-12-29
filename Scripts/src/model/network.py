"""公式実装（cswry/VOSR）のモジュールを使ってモデルを組み立てる。"""
import contextlib
import dataclasses
import importlib
import json
import os
import sys
import types
from typing import Any, Optional

import torch

MULTI_STEP = {"VOSR_0.5B_ms"}


@contextlib.contextmanager
def _in_repo(repo_dir: str):
    """公式実装は相対パス（preset/ckpts/...）で重みを探すので、読み込みの間だけ移動する。"""
    repo_dir, prev = os.path.abspath(repo_dir), os.getcwd()
    os.chdir(repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    try:
        yield
    finally:
        os.chdir(prev)


@dataclasses.dataclass
class VOSRBundle:
    name: str
    multi_step: bool
    args: Any
    vae: Any
    light_decoder: Optional[Any]
    venc: Any
    dit: Any
    vosr: Any
    official: Any  # 公式の推論スクリプトのモジュール（関数を借りる）
    device: str
    missing_keys: list
    unexpected_keys: list


def load_vosr(name: str, repo_dir: str, device: str = "cuda") -> VOSRBundle:
    multi = name in MULTI_STEP
    with _in_repo(repo_dir):
        off = importlib.import_module("inference_vosr" if multi else "inference_vosr_onestep")
        from models.light_decoder import LightDecoder
        from models.lightningdit import LightningDiT
        from vosr import VOSR

        ckpt = os.path.join("preset/ckpts", name)
        args = types.SimpleNamespace(**json.load(open(os.path.join(ckpt, "args.json"))))
        if not multi and getattr(args, "auxiliary_time_cond", None) is None:
            args.auxiliary_time_cond = True  # 公式スクリプトと同じ既定値
        args.posterior_mode = True
        args.vae_tile_size = None

        if args.ae_type == "qwen":
            from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
            vae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
        else:
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
        vae.to(device).eval()

        light_decoder = None
        if args.ae_type == "sd2":
            sd = torch.load(off.SD2_LWDECODER_PATH, map_location="cpu")
            cfg = sd["config"]
            light_decoder = LightDecoder(in_channels=cfg["in_channels"], out_channels=cfg["out_channels"],
                                         block_out_channels=tuple(cfg["block_out_channels"]),
                                         layers_per_block=cfg["layers_per_block"])
            light_decoder.load_state_dict(sd["model_state_dict"])
            light_decoder.to(device).eval()

        venc = off.load_dinov2(args, device)

        base = 4 if args.ae_type == "sd2" else 16
        dit = LightningDiT(
            input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=2 * base,
            out_channels=base, hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio,
            auxiliary_time_cond=False if multi else args.auxiliary_time_cond,
            use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
            use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
            num_fused_layers=len(args.layer_dinov2b_list),
        )
        from safetensors.torch import load_file
        res = dit.load_state_dict(load_file(os.path.join(ckpt, "checkpoints/ema_model.safetensors")), strict=False)
        dit.to(device).eval()
        dit.forward = dit.forward_flexible

        vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio, cfg_scale=args.cfg_scale,
                    interp_type=args.interp_type, accelerator=off._inference_accelerator_stub(),
                    t_start=getattr(args, "t_start", 0.0), t_end=getattr(args, "t_end", 1.0), args=args)
    return VOSRBundle(name, multi, args, vae, light_decoder, venc, dit, vosr, off, device,
                      list(res.missing_keys), list(res.unexpected_keys))


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())
