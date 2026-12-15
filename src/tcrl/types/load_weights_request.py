from typing import Optional

from pydantic import field_validator
from typing_extensions import Literal

from .._compat import PYDANTIC_V2, ConfigDict
from .._models import StrictBase
from .._paths import to_server_path
from .model_id import ModelID

__all__ = ["LoadWeightsRequest"]


class LoadWeightsRequest(StrictBase):
    model_id: ModelID

    path: str
    """A tcrl URI for model weights at a specific step"""

    optimizer: bool
    """Whether to load optimizer state along with model weights"""

    seq_id: Optional[int] = None

    type: Literal["load_weights"] = "load_weights"

    @field_validator("path")
    @classmethod
    def _use_server_scheme(cls, value: str) -> str:
        # The service only understands `tinker://` paths.
        return to_server_path(value)

    if PYDANTIC_V2:
        # allow fields with a `model_` prefix
        model_config = ConfigDict(protected_namespaces=tuple())
