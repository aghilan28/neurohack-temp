"""High-level FeatureEngine unifying tabular, covariance/SPD, tensor, and pre-extracted paths."""

from __future__ import annotations

from dataclasses import replace as _dc_replace
from typing import Any, Optional

import numpy as np

from emolab.config import EmolabConfig, get_logger
from emolab.contracts import EEGDataset, RepresentationType
from emolab.tracking import config_fingerprint

from .asymmetry import HemisphericAsymmetryExtractor
from .base import ExtractedFeatures, FeatureExtractorRegistry, FeatureValidationResult
from .covariance import CovarianceConfig, CovarianceExtractor, CovarianceResult
from .exceptions import FeatureExtractionError
from .frequency_domain import FrequencyDomainExtractor, PSDConfig
from .matrix import build_feature_dataset
from .psd_cache import compute_psd_cache
from .spectral_ratios import SpectralRatioExtractor
from .tensor import TensorConfig, TensorPreparer, TensorResult
from .time_domain import TimeDomainExtractor
from .validation import validate_feature_dataset

_logger = get_logger(__name__)

_ANALYTIC_DUPLICATE_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"abs_power", "de"}), "de = 1.151293*log10_power + const (exact affine copy)"),
    (frozenset({"rbp", "de"}), "rbp includes log10 abs_power which is an exact affine copy of de"),
    (frozenset({"log_power", "de"}), "de = 1.151293*log10_power + const (exact affine copy)"),
    (frozenset({"rel_power", "abs_power"}), "rel_power = abs_power - log(total_power) (near-collinear)"),
    (frozenset({"ratios", "abs_power"}), "ratio_b1_b2 = logP_b1 - logP_b2 (exact linear combination)"),
    (frozenset({"ratios", "rbp"}), "ratios are exact log-differences of rbp band powers"),
    (frozenset({"dasm", "abs_power"}), "dasm = logP_right - logP_left (exact linear combination)"),
    (frozenset({"dasm", "rbp"}), "dasm is an exact linear combination of rbp band powers"),
)


def assert_no_analytic_duplicates(families: tuple[str, ...]) -> None:
    """Fail loudly when mathematically redundant feature families are requested together (ACC2-02)."""
    fam_set = set(families)
    for group, why in _ANALYTIC_DUPLICATE_GROUPS:
        present = group & fam_set
        if len(present) > 1:
            raise FeatureExtractionError(f"Redundant feature families {sorted(present)}: {why}")


def validate_band_filter_compatibility(
    bands_hz: dict[str, tuple[float, float]],
    prep_band_hz: Optional[tuple[float, float]],
    sfreq_hz: Optional[float],
) -> None:
    """Ensure every configured feature band fits inside the Nyquist limit and preprocessing passband."""
    nyq = (float(sfreq_hz) / 2.0) if sfreq_hz is not None else None
    for bname, (lo, hi) in bands_hz.items():
        if lo < 0 or hi <= lo:
            raise FeatureExtractionError(f"Invalid frequency band {bname!r}=({lo}, {hi}); require 0 <= low < high")
        if nyq is not None and hi > nyq:
            raise FeatureExtractionError(
                f"Feature band {bname!r}=({lo}, {hi}) Hz exceeds Nyquist={nyq} Hz"
            )
        if prep_band_hz is not None:
            bp_lo, bp_hi = float(prep_band_hz[0]), float(prep_band_hz[1])
            if lo < bp_lo or hi > bp_hi:
                raise FeatureExtractionError(
                    f"Feature band {bname!r}=({lo}, {hi}) Hz is incompatible with preprocessing band_hz=({bp_lo}, {bp_hi}) Hz"
                )


def _subset_dataset_slice(dataset: EEGDataset, lo: int, hi: int) -> EEGDataset:
    sl = slice(lo, hi)
    return _dc_replace(
        dataset,
        data=dataset.data[sl],
        samples=dataset.samples[sl] if dataset.samples else (),
        windows=dataset.windows[sl] if dataset.windows else (),
        labels=dataset.labels[sl] if dataset.labels is not None else None,
    )


def _filter_extracted_by_families(ef: ExtractedFeatures, families: tuple[str, ...]) -> ExtractedFeatures:
    """Filter ExtractedFeatures columns structurally using ``ef.families`` (ACC-07)."""
    fam_set = set(families)
    # Allow 'rbp' alias to match 'log_power' (clean non-redundant band power)
    if "rbp" in fam_set:
        fam_set |= {"log_power"}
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
        chunk_windows: int = 2048,
    ) -> tuple[EEGDataset, FeatureValidationResult]:
        """Path A: Extract tabular features or validate pre-extracted features (chunked for bounded RAM)."""
        if dataset.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES:
            return dataset, validate_feature_dataset(dataset)

        ext_cfgs = {k: dict(v) for k, v in (extractor_configs or {}).items()}
        eff_extractors = list(extractor_ids)
        selected_families: Optional[tuple[str, ...]] = None
        if config is not None:
            selected_families = config.features.families
            if not getattr(config.features, "allow_redundant_families", False):
                assert_no_analytic_duplicates(selected_families)
            if getattr(config.features, "enforce_band_filter_alignment", False):
                sf_val = (
                    float(dataset.sampling_frequency.value)
                    if dataset.sampling_frequency.value is not None
                    else config.signal.sfreq_hz
                )
                validate_band_filter_compatibility(
                    config.features.bands_hz,
                    config.preprocessing.band_hz,
                    sf_val,
                )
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
                freq_cfg = {"bands_hz": config.features.bands_hz, **config.features.freq}
                if "power_representation" not in freq_cfg:
                    has_de = "de" in selected_families
                    has_pow = any(f in {"rbp", "log_power", "rel_power"} for f in selected_families)
                    if has_de and not has_pow:
                        freq_cfg["power_representation"] = "de"
                    elif has_pow and not has_de:
                        freq_cfg["power_representation"] = "log_power"
                ext_cfgs["frequency_domain"] = freq_cfg
            if "hemispheric_asymmetry" not in ext_cfgs:
                ext_cfgs["hemispheric_asymmetry"] = {"bands_hz": config.features.bands_hz}
            if "spectral_ratios" not in ext_cfgs:
                ext_cfgs["spectral_ratios"] = {"bands_hz": config.features.bands_hz}

        spectral_eids = {"frequency_domain", "hemispheric_asymmetry", "spectral_ratios"}
        use_shared_psd = (
            any(eid in spectral_eids for eid in eff_extractors)
            and dataset.sampling_frequency.value is not None
            and dataset.data.shape[-1] >= 4
        )

        def _run_chunk(sub_ds: EEGDataset) -> list[ExtractedFeatures]:
            chunk_cfgs = {eid: dict(ext_cfgs.get(eid, {})) for eid in eff_extractors}
            if use_shared_psd:
                arr = np.asarray(sub_ds.data, dtype=np.float64)
                if sub_ds.representation_type == RepresentationType.CONTINUOUS_EEG:
                    arr = arr[None, :, :]
                psd_raw = chunk_cfgs.get("frequency_domain", {}).get("psd", {})
                psd_cfg = PSDConfig.model_validate(psd_raw)
                nperseg = min(psd_cfg.nperseg or min(256, arr.shape[-1]), arr.shape[-1])
                noverlap = psd_cfg.noverlap if psd_cfg.noverlap is not None else nperseg // 2
                if nperseg >= 4 and noverlap < nperseg:
                    cache = compute_psd_cache(arr, float(sub_ds.sampling_frequency.value), psd_cfg)
                    for eid in eff_extractors:
                        if eid in spectral_eids:
                            chunk_cfgs[eid]["_psd_cache"] = cache
            chunk_outs: list[ExtractedFeatures] = []
            for eid in eff_extractors:
                ext = self.registry.get(eid)
                ef = ext.extract(sub_ds, chunk_cfgs.get(eid))
                if selected_families is not None:
                    ef = _filter_extracted_by_families(ef, selected_families)
                chunk_outs.append(ef)
            return chunk_outs

        n_ep = dataset.data.shape[0] if dataset.representation_type == RepresentationType.EPOCHED_EEG else 1
        if dataset.representation_type == RepresentationType.EPOCHED_EEG and chunk_windows > 0 and n_ep > chunk_windows:
            per_ext_chunks: list[list[ExtractedFeatures]] = [[] for _ in eff_extractors]
            for lo in range(0, n_ep, chunk_windows):
                hi = min(lo + chunk_windows, n_ep)
                sub_ds = _subset_dataset_slice(dataset, lo, hi)
                for idx, ef in enumerate(_run_chunk(sub_ds)):
                    per_ext_chunks[idx].append(ef)
            outputs = [
                ExtractedFeatures(
                    extractor_id=chunks[0].extractor_id,
                    matrix=np.vstack([c.matrix for c in chunks]),
                    feature_names=chunks[0].feature_names,
                    families=chunks[0].families,
                    params=chunks[0].params,
                    learns_from_data=chunks[0].learns_from_data,
                )
                for chunks in per_ext_chunks
            ]
        else:
            outputs = _run_chunk(dataset)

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
