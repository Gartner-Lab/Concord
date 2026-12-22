"""Learning primitives and optional data and neighborhood utilities."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from .loss import *
from .model import *
from .sampler import *
from .trainer import Trainer
from .. import logger as logger

if _TYPE_CHECKING:
    from .anndataset import *
    from .chunkloader import *
    from .dataloader import *
    from .knn import *

# Preserve the original re-exports, including star imports, while keeping
# direct model, mask, sampler and trainer imports usable without Scanpy.
_DEFERRED = {
    "anndataset": ("AnnDataset", "Dataset", "issparse", "pd"),
    "chunkloader": ("ChunkLoader",),
    "dataloader": ("AnnDataCollator", "BatchSampler", "DataLoader", "DataLoaderManager",
                   "RandomSampler", "default_collate", "get_adata_basis", "os", "sc"),
    "knn": ("Neighborhood", "NearestNeighbors", "PKG_ROOT"),
}
_ORIGIN = {name: module for module, names in _DEFERRED.items() for name in names}
__all__ = sorted({k for k in globals() if not k.startswith("_")} | set(_ORIGIN) | set(_DEFERRED))


def __getattr__(name):
    if name in _DEFERRED:
        return _import_module("." + name, __name__)
    if name not in _ORIGIN:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module("." + _ORIGIN[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
