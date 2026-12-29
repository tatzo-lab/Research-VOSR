from fastapi import APIRouter, File, Query, UploadFile

from ...dataset.loader import bicubic_upsample
from ...model.preprocess import dinov2_view
from ._image import png_response, read_image

router = APIRouter()


@router.post("/preprocess")
async def preprocess(file: UploadFile = File(...), upscale: int = Query(4, ge=1, le=8),
                     size: int = Query(448, ge=14, le=1024)):
    """DINOv2 が見る画像（拡大した入力を size px に揃えたもの）を返す。"""
    return png_response(dinov2_view(bicubic_upsample(await read_image(file), upscale), size))
