from __future__ import annotations

from typing import Any

from typing_extensions import override

from ._proxy import LazyProxy


class ResourcesProxy(LazyProxy[Any]):
    """A proxy for the `tcrl.resources` module.

    This is used so that we can lazily import `tcrl.resources` only when
    needed *and* so that users can just import `tcrl` and reference `tcrl.resources`
    """

    @override
    def __load__(self) -> Any:
        import importlib

        mod = importlib.import_module("tcrl.resources")
        return mod


resources = ResourcesProxy().__as_proxied__()
