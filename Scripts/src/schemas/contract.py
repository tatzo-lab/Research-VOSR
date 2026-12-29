"""API の外部契約。内部の RunResult とは連動させない。"""
from typing import List

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str


class VisualizeRequestInfo(BaseModel):
    labels: List[str]
