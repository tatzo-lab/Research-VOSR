"""メモリと推論速度：入力サイズを変えて、3つのモデルの時間と GPU のピークメモリーを測定する。
条件ごとに子プロセスで実行し、メモリー不足で止まった条件も記録して残りを続ける。"""
import io
import json
import os
import pathlib
import subprocess
import sys

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
EXP, IMG = HERE / "exp" / "benchmark", HERE.parent / "docs" / "images"
REPO = os.environ.get("VOSR_REPO", str(HERE.parent / "VOSR"))
MODELS = ["VOSR_0.5B_ms", "VOSR_0.5B_os", "VOSR_1.4B_os"]
SIZES = [64, 128, 256, 512]  # 入力の一辺。出力は4倍
REPRESENTATIVE = 128
TIMEOUT = 900  # 1条件の上限（秒）


def bench_input(size: int) -> Image.Image:
    """rocket の中央を正方形に切り、size まで bicubic で縮小して JPEG（品質40）で圧縮する。"""
    from skimage import data
    from src.dataset.samples import center_crop

    img = Image.fromarray(data.rocket()).convert("RGB")
    img = center_crop(img, min(img.size)).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=40)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def child(model: str, size: int):
    import torch

    from src.evaluation import measure
    from src.model import VOSRUpscaler, load_vosr
    from src.schemas import InferParams

    up = VOSRUpscaler(load_vosr(model, REPO))
    lr = bench_input(size)
    try:
        repeat = 3 if size <= 128 else 1  # 入力 256px 以上は1回測定する
        out, sec, mem = measure(lambda: up.upscale(lr, InferParams(model=model)), warmup=1, repeat=repeat)
        if size == REPRESENTATIVE:
            lr.save(EXP / "input.png")
            out.save(EXP / f"{model}_output.png")
        res = {"model": model, "input": size, "output": size * 4, "seconds": sec, "peak_mem_gib": mem, "repeat": repeat, "status": "ok"}
    except torch.OutOfMemoryError:
        res = {"model": model, "input": size, "output": size * 4, "status": "out of memory"}
    print("RESULT " + json.dumps(res), flush=True)


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    log = EXP / "results.jsonl"
    log.write_text("")
    for m in MODELS:
        for s in SIZES:
            try:
                p = subprocess.run([sys.executable, __file__, "--child", m, str(s)], capture_output=True,
                                   text=True, cwd=HERE, timeout=TIMEOUT)
                lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                res = json.loads(lines[-1][7:]) if lines else {"model": m, "input": s, "output": s * 4,
                                                              "status": f"failed (exit {p.returncode})"}
            except subprocess.TimeoutExpired:
                res = {"model": m, "input": s, "output": s * 4, "status": f"timeout ({TIMEOUT}s)"}
            with log.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print(res, flush=True)
    from src.reporting import grid, markdown_table

    rows = []
    for r in map(json.loads, log.read_text().splitlines()):
        ok = r["status"] == "ok"
        rows.append([r["model"], f"{r['input']}→{r['output']}", f"{r['seconds']:.3f}" if ok else "-",
                     f"{r['peak_mem_gib']:.2f}" if ok else "-", r["status"]])
    table = markdown_table(["model", "px (in→out)", "seconds", "peak GPU GiB", "status"], rows)
    (EXP / "table.md").write_text(table)
    print(table)
    imgs = [Image.open(EXP / "input.png")] + [Image.open(EXP / f"{m}_output.png") for m in MODELS]
    grid([imgs], ["input 128px", "0.5B 25-step", "0.5B 1-step", "1.4B 1-step"], cell=512).save(IMG / "benchmark_io.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], int(sys.argv[3]))
    else:
        main()
