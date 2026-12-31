"""Public API for Phase 5 Feature Engineering & Representation Engine."""

from __future__ import annotations

from .base import (
    BaseFeatureExtractor,
    ExtractedFeatures,
    ExtractorMetadata,
    FeatureExtractorRegistry,
    FeatureValidationResult,
    FeatureValidationStatus,
)
from .covariance import (
    CovarianceConfig,
    CovarianceExtractor,
    CovarianceResult,
    SPDValidationStatus,
)
from .engine import FeatureEngine, create_default_feature_registry
from .exceptions import (
    CovarianceValidationError,
    FeatureEngineeringError,
    FeatureExtractionError,
    FeatureValidationError,
    TensorPreparationError,
)
from .frequency_domain import FrequencyDomainExtractor, PSDConfig
from .matrix import build_feature_dataset
from .tensor import TensorConfig, TensorPreparer, TensorResult
from .time_domain import TimeDomainExtractor
from .validation import validate_feature_dataset

__all__ = [
    "BaseFeatureExtractor",
    "CovarianceConfig",
    "CovarianceExtractor",
    "CovarianceResult",
    "CovarianceValidationError",
    "ExtractedFeatures",
    "ExtractorMetadata",
    "FeatureEngine",
    "FeatureEngineeringError",
    "FeatureExtractionError",
    "FeatureExtractorRegistry",
    "FeatureValidationError",
    "FeatureValidationResult",
    "FeatureValidationStatus",
    "FrequencyDomainExtractor",
    "PSDConfig",
    "SPDValidationStatus",
    "TensorConfig",
    "TensorPreparer",
    "TensorPreparationError",
    "TensorResult",
    "TimeDomainExtractor",
    "build_feature_dataset",
    "create_default_feature_registry",
    "validate_feature_dataset",
]
