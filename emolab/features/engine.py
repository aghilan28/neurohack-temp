"""High-level FeatureEngine unifying tabular, covariance/SPD, tensor, and pre-extracted paths."""

from __future__ import annotations

from typing import Any, Optional

from emolab.config import EmolabConfig
from emolab.contracts import EEGDataset, RepresentationType
from emolab.tracking import config_fingerprint

from .base import ExtractedFeatures, FeatureExtractorRegistry, FeatureValidationResult
from .covariance import CovarianceConfig, CovarianceExtractor, CovarianceResult
from .frequency_domain import FrequencyDomainExtractor
from .matrix import build_feature_dataset
from .tensor import TensorConfig, TensorPreparer, TensorResult
from .time_domain import TimeDomainExtractor
from .validation import validate_feature_dataset


def create_default_feature_registry() -> FeatureExtractorRegistry:
    reg = FeatureExtractorRegistry()
    reg.register(TimeDomainExtractor())
    reg.register(FrequencyDomainExtractor())
    return reg


class FeatureEngine:
    """Orchestrates deterministic Phase 5 representation paths without global learned fitting."""

    def __init__(self, registry: Optional[FeatureExtractorRegistry] = None) -> None:
        self.registry = registry or create_default_feature_registry()
        self.covariance = CovarianceExtractor()
        self.tensor_preparer = TensorPreparer()

    def extract_tabular(
        self,
        dataset: EEGDataset,
        *,
        extractor_ids: tuple[str, ...] = ("time_domain", "frequency_domain"),
        config: Optional[EmolabConfig] = None,
        extractor_configs: Optional[dict[str, dict[str, Any]]] = None,
    ) -> tuple[EEGDataset, FeatureValidationResult]:
        """Path A: Extract tabular features or validate pre-extracted features."""
        if dataset.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES:
            return dataset, validate_feature_dataset(dataset)

        ext_cfgs = dict(extractor_configs or {})
        if config is not None and "frequency_domain" not in ext_cfgs:
            ext_cfgs["frequency_domain"] = {"bands_hz": config.features.bands_hz}

        outputs: list[ExtractedFeatures] = []
        for eid in extractor_ids:
            ext = self.registry.get(eid)
            outputs.append(ext.extract(dataset, ext_cfgs.get(eid)))

        cfg_fp = config_fingerprint(config) if config else ""
        feat_ds = build_feature_dataset(dataset, tuple(outputs), config_fingerprint_hex=cfg_fp)
        return feat_ds, validate_feature_dataset(feat_ds)

    def extract_covariance(
        self,
        dataset: EEGDataset,
        *,
        config: Optional[CovarianceConfig] = None,
    ) -> CovarianceResult:
        """Path B: Compute validated per-sample SPD covariance matrices."""
        return self.covariance.extract(dataset, config=config)

    def prepare_tensor(
        self,
        dataset: EEGDataset,
        *,
        config: Optional[TensorConfig] = None,
    ) -> TensorResult:
        """Path C: Prepare explicitly shaped raw EEG tensors."""
        return self.tensor_preparer.prepare(dataset, config=config)
