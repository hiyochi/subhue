from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("subhue")
except PackageNotFoundError:
    __version__ = "0.0.0"

SCHEMA_VERSION = "1.0.0"
