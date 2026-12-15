from pydantic import field_validator

from .._models import BaseModel
from .._paths import to_client_path

__all__ = ["GetSamplerResponse"]


class GetSamplerResponse(BaseModel):
    # The sampler ID (sampling_session_id)
    sampler_id: str

    # The base model name
    base_model: str

    # Optional model path
    model_path: str | None = None

    @field_validator("model_path")
    @classmethod
    def _use_client_scheme(cls, value: str | None) -> str | None:
        return None if value is None else to_client_path(value)
