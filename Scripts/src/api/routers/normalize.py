from fastapi import APIRouter, File, Query, UploadFile

from ...dataset.loader import bicubic_upsample
from ._image import png_response, read_image

router = APIRouter()


@router.post("/normalize")
async def normalize(file: UploadFile = File(...), upscale: int = Query(4, ge=1, le=8)):
    """モデルに渡す前の、bicubic で拡大した入力を返す。"""
    return png_response(bicubic_upsample(await read_image(file), upscale))
