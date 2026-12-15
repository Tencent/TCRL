from typing import Optional

from pydantic import field_validator
from typing_extensions import Literal

from .._models import BaseModel
from .._paths import to_client_path

__all__ = ["LoadWeightsResponse"]


class LoadWeightsResponse(BaseModel):
    path: Optional[str] = None
    """A tcrl URI for model weights at a specific step"""

    type: Optional[Literal["load_weights"]] = None

    @field_validator("path")
    @classmethod
    def _use_client_scheme(cls, value: str | None) -> str | None:
        return None if value is None else to_client_path(value)
