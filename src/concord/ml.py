"""Short name for the public learning API."""

from typing import TYPE_CHECKING as _TYPE_CHECKING
from . import model as _model

if _TYPE_CHECKING:
    from .model import *

__all__ = _model.__all__


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_model, name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
