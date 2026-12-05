"""The v1 public entry point for the existing shared-parameter BPD engine.

Importing this namespace is lightweight. Accessing the engine loads the
original ``mechinterp.bpd`` module and its optional PyTorch dependency.
"""

from importlib import import_module
from types import ModuleType

__all__ = ["load_legacy"]


def load_legacy() -> ModuleType:
    """Return the existing BPD module with its original class identities."""
    return import_module("mechinterp.bpd")


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(load_legacy(), name)
