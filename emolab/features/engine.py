"""High-level FeatureEngine unifying tabular, covariance/SPD, tensor, and pre-extracted paths."""

from __future__ import annotations

from typing import Any, Optional

from emolab.config import EmolabConfig, get_logger
from emolab.contracts import EEGDataset, RepresentationType
from emolab.tracking import config_fingerprint

from .base import ExtractedFeatures, FeatureExtractorRegistry, FeatureValidationResult
from .covariance import CovarianceConfig, CovarianceExtractor, CovarianceResult
from .exceptions import FeatureExtractionError
from .frequency_domain import FrequencyDomainExtractor
from .matrix import build_feature_dataset
from .tensor import TensorConfig, TensorPreparer, TensorResult
from .time_domain import TimeDomainExtractor
from .validation import validate_feature_dataset

_logger = get_logger(__name__)


def _filter_extracted_by_families(ef: ExtractedFeatures, families: tuple[str, ...]) -> ExtractedFeatures:
    """Filter ExtractedFeatures columns to match configured FeatureConfig.families."""
    fam_set = set(families)
    keep_idx: list[int] = []
    for idx, name in enumerate(ef.feature_names):
        if "__hjorth_" in name and "hjorth" in fam_set:
            keep_idx.append(idx)
        elif any(k in name for k in ("__mean", "__std", "__skew", "__kurt", "__rms", "__ptp", "__zcr")) and "moments" in fam_set:
            keep_idx.append(idx)
        elif "__rbp_" in name and "rbp" in fam_set:
            keep_idx.append(idx)
        elif "__de_" in name and "de" in fam_set:
            keep_idx.append(idx)
        elif "__spec_ent" in name and "spec_ent" in fam_set:
            keep_idx.append(idx)
        elif "__ratio_" in name and "ratios" in fam_set:
            keep_idx.append(idx)
    if not keep_idx or len(keep_idx) == len(ef.feature_names):
        return ef
    return ExtractedFeatures(
        extractor_id=ef.extractor_id,
        matrix=ef.matrix[:, keep_idx],
        feature_names=tuple(ef.feature_names[i] for i in keep_idx),
        params=ef.params,
        learns_from_data=ef.learns_from_data,
    )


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
        eff_extractors = list(extractor_ids)
        selected_families: Optional[tuple[str, ...]] = None
        if config is not None:
            selected_families = config.features.families
            time_fams = {"hjorth", "moments"}
            freq_fams = {"rbp", "de", "spec_ent", "ratios"}
            eff_extractors = []
            if any(f in time_fams for f in selected_families) and "time_domain" in self.registry.list_extractors():
                eff_extractors.append("time_domain")
            if any(f in freq_fams for f in selected_families) and "frequency_domain" in self.registry.list_extractors():
                eff_extractors.append("frequency_domain")
            if not eff_extractors:
                raise FeatureExtractionError(f"No extractors matched configured families={selected_families}")
            if "frequency_domain" not in ext_cfgs:
                ext_cfgs["frequency_domain"] = {"bands_hz": config.features.bands_hz}

        outputs: list[ExtractedFeatures] = []
        for eid in eff_extractors:
            ext = self.registry.get(eid)
            ef = ext.extract(dataset, ext_cfgs.get(eid))
            if selected_families is not None:
                ef = _filter_extracted_by_families(ef, selected_families)
            outputs.append(ef)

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
