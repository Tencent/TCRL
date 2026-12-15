from importlib.metadata import PackageNotFoundError, version

__title__ = "tcrl"
try:
    # Distribution name on PyPI differs from the import package name.
    __version__ = version("tencent-tcrl")
except PackageNotFoundError:
    # Fallback for installs made before the distribution rename.
    __version__ = version(__title__)
