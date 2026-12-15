from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, Field, field_validator

from .._models import BaseModel
from .._paths import CLIENT_PATH_SCHEME, to_client_path

__all__ = ["Checkpoint", "CheckpointType"]

CheckpointType = Literal["training", "sampler"]


class Checkpoint(BaseModel):
    checkpoint_id: str
    """The checkpoint ID"""

    checkpoint_type: CheckpointType
    """The type of checkpoint (training or sampler)"""

    time: datetime
    """The time when the checkpoint was created"""

    tcrl_path: str = Field(validation_alias=AliasChoices("tinker_path", "tcrl_path"))
    """The tcrl path to the checkpoint (also accepted from the service as `tinker_path`)"""

    size_bytes: int | None = None
    """The size of the checkpoint in bytes"""

    public: bool = False
    """Whether the checkpoint is publicly accessible"""

    expires_at: datetime | None = None
    """When this checkpoint expires (None = never expires)"""

    @field_validator("tcrl_path")
    @classmethod
    def _use_client_scheme(cls, value: str) -> str:
        # The service reports `tinker://` paths; show them as `tcrl://` instead.
        return to_client_path(value)


class ParsedCheckpointTcrlPath(BaseModel):
    tcrl_path: str
    """The tcrl path to the checkpoint"""

    training_run_id: str
    """The training run ID"""

    checkpoint_type: CheckpointType
    """The type of checkpoint (training or sampler)"""

    checkpoint_id: str
    """The checkpoint ID"""

    @classmethod
    def from_tcrl_path(cls, tcrl_path: str) -> "ParsedCheckpointTcrlPath":
        """Parse a tcrl path to an instance of ParsedCheckpointTcrlPath

        Both the public `tcrl://` scheme and the backend `tinker://` scheme are
        accepted, so paths copied directly from the service also parse.
        """
        tcrl_path = to_client_path(tcrl_path)
        if not tcrl_path.startswith(CLIENT_PATH_SCHEME):
            raise ValueError(f"Invalid tcrl path: {tcrl_path}")
        parts = tcrl_path[len(CLIENT_PATH_SCHEME) :].split("/")
        if len(parts) != 3:
            raise ValueError(f"Invalid tcrl path: {tcrl_path}")
        if parts[1] not in ["weights", "sampler_weights"]:
            raise ValueError(f"Invalid tcrl path: {tcrl_path}")
        checkpoint_type = "training" if parts[1] == "weights" else "sampler"
        return cls(
            tcrl_path=tcrl_path,
            training_run_id=parts[0],
            checkpoint_type=checkpoint_type,
            checkpoint_id="/".join(parts[1:]),
        )
