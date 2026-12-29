from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ...dataset.loader import decode_image
from ...reporting.figures import grid
from ._image import png_response

router = APIRouter()


@router.post("/visualize")
async def visualize(files: List[UploadFile] = File(...), labels: str = Form("")):
    """画像を横に並べた比較図を返す。labels はカンマ区切り。"""
    imgs = [decode_image(await f.read()) for f in files]
    names = [s for s in labels.split(",")] if labels else [f.filename or "" for f in files]
    if len(names) != len(imgs):
        raise HTTPException(status_code=422, detail="labels の数が画像の数と違います")
    return png_response(grid([imgs], names, cell=256))
