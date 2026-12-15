from typing import Optional

from pydantic import field_validator
from typing_extensions import Literal

from .._models import BaseModel
from .._paths import to_client_path

__all__: list[str] = ["SaveWeightsForSamplerResponse"]


class SaveWeightsForSamplerResponseInternal(BaseModel):
    path: str | None = None
    """A tcrl URI for model weights for sampling at a specific step"""
    sampling_session_id: str | None = None
    """The generated sampling session ID"""

    type: Optional[Literal["save_weights_for_sampler"]] = None

    @field_validator("path")
    @classmethod
    def _use_client_scheme(cls, value: str | None) -> str | None:
        return None if value is None else to_client_path(value)


class SaveWeightsForSamplerResponse(BaseModel):
    path: str
    """A tcrl URI for model weights for sampling at a specific step"""

    type: Optional[Literal["save_weights_for_sampler"]] = None

    @field_validator("path")
    @classmethod
    def _use_client_scheme(cls, value: str) -> str:
        return to_client_path(value)
