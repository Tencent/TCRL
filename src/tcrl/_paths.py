"""Checkpoint path scheme translation.

The backend service emits and accepts paths using the ``tinker://`` scheme,
for example ``tinker://<run-id>:train:0/sampler_weights/test-sampler``.

The SDK presents the very same paths with the ``tcrl://`` scheme so that
everything a user sees (CLI output, response objects, copied paths) stays
consistent with the product name, and translates them back to ``tinker://``
right before a request is sent to the service.
"""

from __future__ import annotations

__all__ = [
    "CLIENT_PATH_SCHEME",
    "SERVER_PATH_SCHEME",
    "to_client_path",
    "to_server_path",
]

CLIENT_PATH_SCHEME = "tcrl://"
"""Path scheme exposed to SDK users."""

SERVER_PATH_SCHEME = "tinker://"
"""Path scheme used by the backend service."""


def to_client_path(path: str) -> str:
    """Rewrite a backend path so that it uses the client-facing scheme.

    Paths that already use the client scheme (or any other value) are returned
    unchanged, which makes this safe to apply to user supplied input as well.
    """
    if path.startswith(SERVER_PATH_SCHEME):
        return CLIENT_PATH_SCHEME + path[len(SERVER_PATH_SCHEME) :]
    return path


def to_server_path(path: str) -> str:
    """Rewrite a client-facing path so that the backend understands it.

    Paths that already use the server scheme (or any other value) are returned
    unchanged; this makes the translation idempotent and lets non-path values
    such as checkpoint names pass through untouched.
    """
    if path.startswith(CLIENT_PATH_SCHEME):
        return SERVER_PATH_SCHEME + path[len(CLIENT_PATH_SCHEME) :]
    return path
