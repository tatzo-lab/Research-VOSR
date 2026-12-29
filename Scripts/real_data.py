"""動作実験（論文にないデータ）：文字と棒グラフの画像で3つのモデルを比べ、25ステップのモデルでは cfg_scale を変える。"""
import gc
import os
import pathlib

import torch

from src.dataset import SYNTHETIC, make_pair
from src.evaluation import psnr_y, ssim_y
from src.model import VOSRUpscaler, load_vosr
from src.reporting import grid, markdown_table
from src.schemas import InferParams

HERE = pathlib.Path(__file__).resolve().parent
REPO = os.environ.get("VOSR_REPO", str(HERE.parent / "VOSR"))
EXP, IMG = HERE / "exp" / "real_data", HERE.parent / "docs" / "images"
CONDS = [("VOSR_0.5B_ms", -0.5), ("VOSR_0.5B_ms", 0.5), ("VOSR_0.5B_ms", 2.0),
         ("VOSR_0.5B_os", None), ("VOSR_1.4B_os", None)]
TEXT_CROP = (0, 80, 384, 270)    # 16px 以下の3行と紺色の行
CHART_CROP = (40, 0, 384, 384)


def label(model, cfg):
    short = {"VOSR_0.5B_ms": "0.5B 25-step", "VOSR_0.5B_os": "0.5B 1-step", "VOSR_1.4B_os": "1.4B 1-step"}[model]
    return short + (f" s={cfg}" if cfg is not None else "")


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    pairs = {n: make_pair(n) for n in SYNTHETIC}
    outs, rows = {}, []
    for model in dict.fromkeys(m for m, _ in CONDS):
        up = VOSRUpscaler(load_vosr(model, REPO))
        for m, cfg in CONDS:
            if m != model:
                continue
            for n, (gt, lr) in pairs.items():
                sr = up.upscale(lr, InferParams(model=m, cfg_scale=cfg))
                sr.save(EXP / f"{label(m, cfg).replace(' ', '_')}_{n}.png")
                outs[(m, cfg, n)] = sr
                rows.append([label(m, cfg), n, f"{psnr_y(sr, gt):.2f}", f"{ssim_y(sr, gt):.3f}"])
        del up
        gc.collect()
        torch.cuda.empty_cache()
    for n, (gt, lr) in pairs.items():
        bi = lr.resize(gt.size, 3)
        rows.append(["bicubic", n, f"{psnr_y(bi, gt):.2f}", f"{ssim_y(bi, gt):.3f}"])
    labels = ["input 96px"] + [label(m, c) for m, c in CONDS] + ["ground truth"]
    for n, crop in (("text", TEXT_CROP), ("chart", CHART_CROP)):
        gt, lr = pairs[n]
        row = [lr] + [outs[(m, c, n)] for m, c in CONDS] + [gt]
        for name, idx in (("cfg", [0, 1, 2, 3, 6]), ("models", [0, 3, 4, 5, 6])):
            grid([[row[i] for i in idx]], [labels[i] for i in idx], cell=384, crop=crop).save(IMG / f"real_{n}_{name}.png")
    table = markdown_table(["condition", "image", "PSNR(Y)", "SSIM(Y)"], rows)
    (EXP / "table.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
