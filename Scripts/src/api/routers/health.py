from fastapi import APIRouter, Request

from ...schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    up = request.app.state.upscaler
    return HealthResponse(status="ok", model=up.bundle.name, device=up.bundle.device)
