"""Base feature extractor interface, registry, and validation status contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.contracts import EEGDataset, RepresentationType

from .exceptions import FeatureExtractionError


class FeatureValidationStatus(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_EVALUATED = "NOT_EVALUATED"


class FeatureValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: FeatureValidationStatus
    checks: dict[str, str]
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    usable: bool = True


class ExtractorMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    extractor_id: str
    supported_representations: tuple[RepresentationType, ...]
    requires_sfreq: bool
    requires_channels: bool = False
    learns_from_data: bool = False  # True only for fold-fitted transforms (deferred to Phase 6)
    description: str = ""


class ExtractedFeatures(BaseModel):
    """Raw output of a single deterministic extractor before matrix assembly."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    extractor_id: str
    matrix: np.ndarray  # (n_samples, n_features)
    feature_names: tuple[str, ...]
    families: tuple[str, ...] = ()
    params: dict[str, Any] = {}
    learns_from_data: bool = False


class BaseFeatureExtractor(ABC):
    """Abstract base class for deterministic per-sample feature extractors."""

    metadata: ExtractorMetadata

    @abstractmethod
    def extract(
        self,
        dataset: EEGDataset,
        config: Optional[dict[str, Any]] = None,
    ) -> ExtractedFeatures:
        """Extract deterministic per-sample features from ``dataset`` (never receives labels)."""

    def check_compatibility(self, dataset: EEGDataset) -> None:
        if dataset.representation_type not in self.metadata.supported_representations:
            raise FeatureExtractionError(
                f"Extractor {self.metadata.extractor_id!r} does not support "
                f"{dataset.representation_type.value}",
                context={"extractor": self.metadata.extractor_id, "rep": dataset.representation_type.value},
            )
        if self.metadata.requires_sfreq and dataset.sampling_frequency.value is None:
            raise FeatureExtractionError(
                f"Extractor {self.metadata.extractor_id!r} requires known/declared sampling_frequency"
            )


class FeatureExtractorRegistry:
    """Registry for deterministic feature extractors."""

    def __init__(self) -> None:
        self._extractors: dict[str, BaseFeatureExtractor] = {}

    def register(self, extractor: BaseFeatureExtractor) -> None:
        eid = extractor.metadata.extractor_id
        if not eid:
            raise ValueError("Extractor must define a non-empty extractor_id")
        if eid in self._extractors:
            raise ValueError(f"Duplicate feature extractor registration: {eid!r}")
        self._extractors[eid] = extractor

    def get(self, extractor_id: str) -> BaseFeatureExtractor:
        if extractor_id not in self._extractors:
            raise FeatureExtractionError(f"Feature extractor not registered: {extractor_id!r}")
        return self._extractors[extractor_id]

    def list_extractors(self) -> tuple[str, ...]:
        return tuple(sorted(self._extractors.keys()))
