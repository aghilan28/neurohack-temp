"""Semantic adapters and AdapterRegistry."""

from __future__ import annotations

from .base import AdapterRegistry, BaseDatasetAdapter, MappingProposal, SemanticMapping
from .default_adapters import (
    ArrayEEGAdapter,
    ContainerEEGAdapter,
    TabularFeatureAdapter,
    create_default_adapter_registry,
)

__all__ = [
    "AdapterRegistry",
    "ArrayEEGAdapter",
    "BaseDatasetAdapter",
    "ContainerEEGAdapter",
    "MappingProposal",
    "SemanticMapping",
    "TabularFeatureAdapter",
    "create_default_adapter_registry",
]
