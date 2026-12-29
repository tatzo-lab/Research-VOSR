import io

import numpy as np
from PIL import Image

from src.dataset import decode_image, make_pair
from src.schemas import InferParams


def test_infer_matches_experiment_code(client, upscaler):
    """同じバイト列から、API と実験コードが同じ画素を返す（指標ではなく出力そのもので比べる）。"""
    _, lr = make_pair("text")
    buf = io.BytesIO()
    lr.save(buf, format="PNG")
    data = buf.getvalue()
    api = np.asarray(Image.open(io.BytesIO(client.post("/infer", files={"file": ("t.png", data, "image/png")}).content)))
    local = np.asarray(upscaler.upscale(decode_image(data), InferParams(model="VOSR_0.5B_os")))
    assert api.shape == local.shape == (384, 384, 3)
    assert np.abs(api.astype(int) - local.astype(int)).max() <= 1
