"""実験スクリプトの設定と結果（内部用）。"""
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image

from .common import InferParams


@dataclass
class RunConfig:
    name: str
    params: InferParams = field(default_factory=InferParams)


@dataclass
class RunResult:
    name: str
    output: Optional[Image.Image]
    seconds: Optional[float] = None
    peak_mem_gib: Optional[float] = None
    status: str = "ok"
