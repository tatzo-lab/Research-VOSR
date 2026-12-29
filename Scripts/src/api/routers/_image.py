from fastapi import HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image

from ...dataset.loader import decode_image
from ...reporting.encode import png_bytes

MAX_SIDE = 512


async def read_image(file: UploadFile) -> Image.Image:
    try:
        img = decode_image(await file.read())
    except Exception:
        raise HTTPException(status_code=422, detail="画像として読めません")
    if max(img.size) > MAX_SIDE:
        raise HTTPException(status_code=422, detail=f"入力の一辺は {MAX_SIDE}px までです")
    return img


def png_response(img: Image.Image) -> Response:
    return Response(png_bytes(img), media_type="image/png",
                    headers={"X-Width": str(img.width), "X-Height": str(img.height)})
