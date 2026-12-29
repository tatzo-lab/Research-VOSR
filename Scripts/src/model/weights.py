"""公式実装が読み込む重みを、公式実装の preset/ckpts/ に取得する。"""
import os

HF_REPO = "CSWRY/VOSR"
HF_FILES = [
    "VOSR_0.5B_ms/args.json", "VOSR_0.5B_ms/checkpoints/ema_model.safetensors",
    "VOSR_0.5B_os/args.json", "VOSR_0.5B_os/checkpoints/ema_model.safetensors",
    "VOSR_1.4B_os/args.json", "VOSR_1.4B_os/checkpoints/ema_model.safetensors",
    "stable-diffusion-2-1-base/vae/config.json",
    "stable-diffusion-2-1-base/vae/diffusion_pytorch_model.safetensors",
    "Qwen-Image-vae-2d/config.json", "Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors",
    "sd21_lwdecoder.pth",
]
DINOV2 = ["dinov2_vitb14", "dinov2_vitl14"]


def ckpt_dir(repo_dir: str) -> str:
    """公式実装が重みを探す場所（preset/ckpts）の絶対パスを返す。"""
    return os.path.join(os.path.abspath(repo_dir), "preset", "ckpts")


def download_weights(repo_dir: str) -> list:
    """重みを Hugging Face から、DINOv2 を torch.hub から取得し、保存したパスを返す。"""
    import torch
    from huggingface_hub import hf_hub_download

    root = ckpt_dir(repo_dir)
    paths = [hf_hub_download(HF_REPO, f, local_dir=root) for f in HF_FILES]
    torch.hub.set_dir(os.path.join(root, "torch_cache"))
    for name in DINOV2:
        torch.hub.load("facebookresearch/dinov2", name)
    return paths
