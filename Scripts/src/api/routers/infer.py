from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from ...schemas import InferParams
from ._image import png_response, read_image

router = APIRouter()


@router.post("/infer")
async def infer(request: Request, file: UploadFile = File(...), upscale: int = Query(4, ge=1, le=8),
                cfg_scale: Optional[float] = Query(None, ge=-5, le=5), steps: Optional[int] = Query(None, ge=1, le=100),
                seed: int = Query(42)):
    up = request.app.state.upscaler
    lr = await read_image(file)
    params = InferParams(model=up.bundle.name, upscale=upscale, cfg_scale=cfg_scale, steps=steps, seed=seed)
    if cfg_scale is not None and not up.bundle.multi_step:
        raise HTTPException(status_code=422, detail="cfg_scale は25ステップのモデルで指定できます")
    return png_response(up.upscale(lr, params))
