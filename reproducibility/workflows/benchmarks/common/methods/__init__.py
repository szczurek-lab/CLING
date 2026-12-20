"""Model adapters used by the controlled benchmarks."""

from .base import MethodAdapter, MethodResult
from .cling import ClingAdapter
from .mofa import MofaAdapter
from .muvi import MuviAdapter
from .pca import PcaAdapter
from .sofa import SofaAdapter

METHOD_REGISTRY = {
    "cling": ClingAdapter,
    "mofa": MofaAdapter,
    "muvi": MuviAdapter,
    "pca": PcaAdapter,
    "sofa": SofaAdapter,
}


def get_adapter(name: str) -> MethodAdapter:
    """Instantiate a method by its benchmark key."""
    if name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method {name!r}. Available methods are {sorted(METHOD_REGISTRY)}.")
    return METHOD_REGISTRY[name](name)


__all__ = ["MethodAdapter", "MethodResult", "get_adapter"]
