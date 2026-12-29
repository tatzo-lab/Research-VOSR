"""動作実験（動作確認）：写真4枚を3つのモデルで4倍にし、比較図を書き出す。"""
import gc
import json
import os
import pathlib

import torch

from src.dataset import PHOTOS, make_pair
from src.model import VOSRUpscaler, count_params, load_vosr
from src.reporting import grid
from src.schemas import InferParams

HERE = pathlib.Path(__file__).resolve().parent
REPO = os.environ.get("VOSR_REPO", str(HERE.parent / "VOSR"))
EXP, IMG = HERE / "exp" / "demo", HERE.parent / "docs" / "images"
MODELS = ["VOSR_0.5B_ms", "VOSR_0.5B_os", "VOSR_1.4B_os"]


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    pairs = {n: make_pair(n) for n in PHOTOS}
    outs, info = {m: {} for m in MODELS}, {}
    for m in MODELS:
        bundle = load_vosr(m, REPO)
        info[m] = {"dit_params": count_params(bundle.dit), "missing_keys": len(bundle.missing_keys),
                   "unexpected_keys": len(bundle.unexpected_keys)}
        up = VOSRUpscaler(bundle)
        for n, (gt, lr) in pairs.items():
            sr = up.upscale(lr, InferParams(model=m))
            sr.save(EXP / f"{m}_{n}.png")
            outs[m][n] = sr
        del bundle, up
        gc.collect()
        torch.cuda.empty_cache()
    fig = grid([[pairs[n][1]] + [outs[m][n] for m in MODELS] + [pairs[n][0]] for n in PHOTOS],
               ["input 96px", "0.5B 25-step", "0.5B 1-step", "1.4B 1-step", "ground truth"])
    fig.save(IMG / "demo_grid.png")
    (EXP / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
