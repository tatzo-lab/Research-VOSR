"""FastAPI の組み立てとライフサイクル。モデルは起動時に1回だけ読み込む。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .routers import health, infer, normalize, preprocess, visualize


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "upscaler", None) is None:
        from .deps import build_pipeline

        app.state.upscaler = build_pipeline()
    yield


def create_app(upscaler=None) -> FastAPI:
    app = FastAPI(title="VOSR super-resolution", lifespan=lifespan)
    app.state.upscaler = upscaler
    for r in (health, normalize, preprocess, infer, visualize):
        app.include_router(r.router)
    return app


app = create_app()
