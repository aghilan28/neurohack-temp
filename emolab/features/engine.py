"""High-level FeatureEngine unifying tabular, covariance/SPD, tensor, and pre-extracted paths."""

from __future__ import annotations

from typing import Any, Optional

from emolab.config import EmolabConfig, get_logger
from emolab.contracts import EEGDataset, RepresentationType
from emolab.tracking import config_fingerprint

from .asymmetry import HemisphericAsymmetryExtractor
from .base import ExtractedFeatures, FeatureExtractorRegistry, FeatureValidationResult
from .covariance import CovarianceConfig, CovarianceExtractor, CovarianceResult
from .exceptions import FeatureExtractionError
from .frequency_domain import FrequencyDomainExtractor
from .matrix import build_feature_dataset
from .spectral_ratios import SpectralRatioExtractor
from .tensor import TensorConfig, TensorPreparer, TensorResult
from .time_domain import TimeDomainExtractor
from .validation import validate_feature_dataset

_logger = get_logger(__name__)


def _filter_extracted_by_families(ef: ExtractedFeatures, families: tuple[str, ...]) -> ExtractedFeatures:
    """Filter ExtractedFeatures columns structurally using ``ef.families`` (ACC-07)."""
    fam_set = set(families)
    # Allow 'rbp' alias to match 'log_power' and 'rel_power' as well
    if "log_power" in fam_set or "rel_power" in fam_set:
        fam_set |= {"rbp"}
    if ef.families and len(ef.families) == len(ef.feature_names):
        keep_idx = [i for i, f in enumerate(ef.families) if f in fam_set]
    else:
        keep_idx = []
    if not keep_idx:
        if ef.matrix.shape[1] == 0:
            return ef
        raise FeatureExtractionError(
            f"No columns of {ef.extractor_id!r} match families={families}; "
            f"available={sorted(set(ef.families))}"
        )
    if len(keep_idx) == len(ef.feature_names):
        return ef
    return ExtractedFeatures(
        extractor_id=ef.extractor_id,
        matrix=ef.matrix[:, keep_idx],
        feature_names=tuple(ef.feature_names[i] for i in keep_idx),
        families=tuple(ef.families[i] for i in keep_idx) if ef.families else (),
        params=ef.params,
        learns_from_data=ef.learns_from_data,
    )


def create_default_feature_registry() -> FeatureExtractorRegistry:
    reg = FeatureExtractorRegistry()
    reg.register(TimeDomainExtractor())
    reg.register(FrequencyDomainExtractor())
    reg.register(HemisphericAsymmetryExtractor())
    reg.register(SpectralRatioExtractor())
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
            freq_fams = {"rbp", "log_power", "rel_power", "de", "spec_ent"}
            asym_fams = {"dasm", "rasm"}
            ratio_fams = {"ratios"}
            eff_extractors = []
            if any(f in time_fams for f in selected_families) and "time_domain" in self.registry.list_extractors():
                eff_extractors.append("time_domain")
            if any(f in freq_fams for f in selected_families) and "frequency_domain" in self.registry.list_extractors():
                eff_extractors.append("frequency_domain")
            if any(f in asym_fams for f in selected_families) and "hemispheric_asymmetry" in self.registry.list_extractors():
                eff_extractors.append("hemispheric_asymmetry")
            if any(f in ratio_fams for f in selected_families) and "spectral_ratios" in self.registry.list_extractors():
                eff_extractors.append("spectral_ratios")
            if not eff_extractors:
                raise FeatureExtractionError(f"No extractors matched configured families={selected_families}")
            if "time_domain" not in ext_cfgs:
                ext_cfgs["time_domain"] = dict(config.features.time)
            if "frequency_domain" not in ext_cfgs:
                ext_cfgs["frequency_domain"] = {"bands_hz": config.features.bands_hz, **config.features.freq}
            if "hemispheric_asymmetry" not in ext_cfgs:
                ext_cfgs["hemispheric_asymmetry"] = {"bands_hz": config.features.bands_hz}
            if "spectral_ratios" not in ext_cfgs:
                ext_cfgs["spectral_ratios"] = {"bands_hz": config.features.bands_hz}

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
