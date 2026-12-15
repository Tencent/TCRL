from typing import Optional

from pydantic import field_validator
from typing_extensions import Literal

from .._compat import PYDANTIC_V2, ConfigDict
from .._models import StrictBase
from .._paths import to_server_path
from .model_id import ModelID

__all__ = ["SaveWeightsForSamplerRequest"]


class SaveWeightsForSamplerRequest(StrictBase):
    model_id: ModelID

    path: Optional[str] = None
    """A file/directory name for the weights"""

    sampling_session_seq_id: Optional[int] = None

    seq_id: Optional[int] = None

    ttl_seconds: Optional[int] = None
    """TTL in seconds for this checkpoint (None = never expires)"""

    type: Literal["save_weights_for_sampler"] = "save_weights_for_sampler"

    @field_validator("path")
    @classmethod
    def _use_server_scheme(cls, value: Optional[str]) -> Optional[str]:
        # Accept `tcrl://` paths for convenience, but send `tinker://` to the service.
        return None if value is None else to_server_path(value)

    if PYDANTIC_V2:
        # allow fields with a `model_` prefix
        model_config = ConfigDict(protected_namespaces=tuple())
