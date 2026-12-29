"""推論の実体を組み立てる。別モデルに差し替えるときはここと model/ を書き換える。"""
import os
import pathlib


def build_pipeline(model: str = None):
    from ..model import VOSRUpscaler, load_vosr

    model = model or os.environ.get("VOSR_API_MODEL", "VOSR_0.5B_os")
    return VOSRUpscaler(load_vosr(model, os.environ.get("VOSR_REPO", str(pathlib.Path(__file__).resolve().parents[3] / "VOSR"))))
