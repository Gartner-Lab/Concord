__version__ = "1.1.0"
import logging
import sys
from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

PKG_LOGGER_NAME = __name__                # "concord"
logger = logging.getLogger(PKG_LOGGER_NAME)

if not logger.handlers:                   # configure only once
    logger.setLevel(logging.INFO)         # default = verbose
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(name)s - %(levelname)s - %(message)s",
            datefmt="%H:%M:%S"
        )
    )
    logger.addHandler(handler)
    logger.propagate = False              


def set_verbose_mode(verbose: bool = True):
    """
    Toggle INFO/DEBUG messages for the whole package.

    Parameters
    ----------
    verbose : bool
        True  → log level INFO (default)  
        False → log level WARNING
    """
    level = logging.INFO if verbose else logging.WARNING
    logger.setLevel(level)
    for h in logger.handlers:
        h.setLevel(level)
        

def lazy_import(module_name, install_instructions=None):
    """
    Lazily import a module. If the module is not installed, log an error or raise an ImportError.

    Parameters:
    - module_name (str): The name of the module to import.
    - install_instructions (str): Optional string to provide install instructions if the module is not found.

    Returns:
    - module: The imported module, if found.
    """
    try:
        return __import__(module_name)
    except ImportError:
        message = f"'{module_name}' is required but not installed."
        if install_instructions:
            message += f" Please install it with: {install_instructions}"
        raise ImportError(message)
        
# Accessing the training primitives does not require the AnnData or plotting stack.
if _TYPE_CHECKING:
    from . import ml, pl, ul, bm, sm, model, plotting, utils, benchmarking, simulation
    from .concord import Concord as Concord

_MODULES = ("ml", "pl", "ul", "bm", "sm", "model", "plotting", "utils",
            "benchmarking", "simulation", "concord")
__all__ = sorted({k for k in globals() if not k.startswith("_")} | set(_MODULES) | {"Concord"})


def __getattr__(name):
    if name == "Concord":
        from .concord import Concord
        value = Concord
    elif name in _MODULES:
        value = _import_module("." + name, __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
