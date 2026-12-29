import os
import pathlib

import pytest

MODEL = "VOSR_0.5B_os"


@pytest.fixture(scope="session")
def upscaler():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU が必要です")
    from src.model import VOSRUpscaler, load_vosr

    return VOSRUpscaler(load_vosr(MODEL, os.environ.get("VOSR_REPO", str(pathlib.Path(__file__).resolve().parents[3] / "VOSR"))))


@pytest.fixture(scope="session")
def client(upscaler):
    from fastapi.testclient import TestClient

    from src.api.app import create_app

    with TestClient(create_app(upscaler)) as c:
        yield c
