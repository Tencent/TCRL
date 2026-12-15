from enum import StrEnum, auto

__all__ = ["RequestErrorCategory"]

# Enum member names mirror the values used on the wire.
# pylint: disable=invalid-name


class RequestErrorCategory(StrEnum):
    Unknown = auto()
    Server = auto()
    User = auto()
