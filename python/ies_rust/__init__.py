"""Rust-backed discrete and continuous search kernels."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._native import (
    Cnn,
    GrayImages,
    Images,
    MetalTransformerES,
    Mqar,
    NumericCnn,
    RealSearch,
    Search,
    pack,
    unpack,
)

if TYPE_CHECKING:
    from . import nn as nn
    from . import optim as optim


def __getattr__(name: str):
    """Expose ies_rust.nn and ies_rust.optim without importing Torch at startup."""
    if name not in {"nn", "optim"}:
        raise AttributeError(name)
    try:
        return import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "numpy"}:
            raise
        raise ModuleNotFoundError(
            "Install the nn extra with uv sync --locked --extra nn"
        ) from exc


__all__ = [
    "Cnn",
    "GrayImages",
    "Images",
    "MetalTransformerES",
    "Mqar",
    "NumericCnn",
    "RealSearch",
    "Search",
    "pack",
    "unpack",
]
