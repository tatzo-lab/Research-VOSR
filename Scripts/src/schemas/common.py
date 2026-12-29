"""全層が使う型とプロトコル。何にも依存しない。"""
from typing import Literal, Optional, Protocol

from PIL import Image
from pydantic import BaseModel, Field

ModelName = Literal["VOSR_0.5B_ms", "VOSR_0.5B_os", "VOSR_1.4B_os"]


class InferParams(BaseModel):
    """推論の指定。実験側は RunConfig.params に、API 側はクエリパラメータとして受ける。"""

    model: ModelName = "VOSR_0.5B_os"
    upscale: int = Field(4, ge=1, le=8)
    cfg_scale: Optional[float] = None  # None なら args.json と公式スクリプトの既定値に従う
    steps: Optional[int] = Field(None, ge=1, le=100)  # None なら25ステップのモデルは25、1ステップのモデルは1
    seed: int = 42


class Upscaler(Protocol):
    """推論の最小の形。evaluation と api/routers はこの型を使う。"""

    def upscale(self, lr: Image.Image, params: InferParams) -> Image.Image: ...
