"""比較図。小さい画像は最近傍で拡大して、画素の粗さが見えるようにする。"""
import pathlib
from typing import List, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    import matplotlib

    return ImageFont.truetype(str(pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)


def grid(rows: Sequence[Sequence[Image.Image]], labels: Sequence[str], cell: int = 384,
         row_labels: Optional[List[str]] = None, crop: Optional[tuple] = None,
         base: int = 384) -> Image.Image:
    """rows[i][j] を幅 cell に揃えて並べ、上端に列の見出しを付ける。
    crop=(l, t, r, b) は base px の正解画像での座標で、各画像の大きさに合わせて換算する。"""
    aspect = 1.0 if crop is None else (crop[3] - crop[1]) / (crop[2] - crop[0])
    ch = int(round(cell * aspect))
    head, side = 30, (110 if row_labels else 0)
    out = Image.new("RGB", (side + cell * len(labels), head + ch * len(rows)), "white")
    d = ImageDraw.Draw(out)
    for j, lab in enumerate(labels):
        d.text((side + j * cell + 6, 6), lab, fill="black", font=_font(18))
    for i, row in enumerate(rows):
        if row_labels:
            d.text((6, head + i * ch + ch // 2 - 10), row_labels[i], fill="black", font=_font(16))
        for j, im in enumerate(row):
            if crop is not None:
                s = im.width / base
                im = im.crop(tuple(int(round(c * s)) for c in crop))
            im = im.resize((cell, ch), Image.NEAREST if im.width < cell else Image.LANCZOS)
            out.paste(im, (side + j * cell, head + i * ch))
    return out
