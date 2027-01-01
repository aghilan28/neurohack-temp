"""High-level PreprocessingEngine orchestrating policy, transforms, QC, and windowing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from emolab.config import EmolabConfig, get_logger
from emolab.contracts import (
    EEGDataset,
    Field,
    FieldState,
    OperationStatus,
    PreprocessingState,
    PreprocessingStepRecord,
    ProvenanceRecord,
    RepresentationType,
)
from emolab.tracking import build_provenance_record, config_fingerprint, hash_array, short_id

from .exceptions import PolicyError
from .filtering import apply_filter
from .policy import PreprocessingPlan, PreprocessingProfile, plan_preprocessing
from .qc import QCReport, QualityControlEngine
from .referencing import apply_reference
from .resampling import apply_resampling
from .units import convert_units
from .validation import validate_for_preprocessing
from .windowing import WindowingConfig, WindowingEngine


_logger = get_logger(__name__)


@dataclass(frozen=True)
class PreprocessingResult:
    dataset: EEGDataset
    plan: PreprocessingPlan
    qc_report: Optional[QCReport]
    provenance: ProvenanceRecord


class PreprocessingEngine:
    """Representation-aware Phase 4 preprocessing orchestrator."""

    def validate(self, dataset: EEGDataset) -> None:
        validate_for_preprocessing(dataset)

    def plan(
        self,
        dataset: EEGDataset,
        config: Optional[EmolabConfig] = None,
        *,
        profile: PreprocessingProfile = PreprocessingProfile.P1_STANDARD_CONFIGURED,
        target_unit: Optional[str] = None,
        target_sfreq: Optional[float] = None,
    ) -> PreprocessingPlan:
        return plan_preprocessing(
            dataset, config, profile=profile, target_unit=target_unit, target_sfreq=target_sfreq
        )

    def run_qc(self, dataset: EEGDataset, qc_engine: Optional[QualityControlEngine] = None) -> QCReport:
        return (qc_engine or QualityControlEngine()).evaluate(dataset)

    def window(self, dataset: EEGDataset, cfg: WindowingConfig) -> EEGDataset:
        return WindowingEngine().segment(dataset, cfg).dataset

    def run_continuous(
        self,
        dataset: EEGDataset,
        config: Optional[EmolabConfig] = None,
        *,
        profile: PreprocessingProfile = PreprocessingProfile.P1_STANDARD_CONFIGURED,
        target_unit: Optional[str] = None,
        target_sfreq: Optional[float] = None,
    ) -> PreprocessingResult:
        """Units -> bandpass -> notch -> resample -> reference on CONTINUOUS_EEG only (ACC-06)."""
        if dataset.representation_type != RepresentationType.CONTINUOUS_EEG:
            raise PolicyError(
                f"run_continuous requires continuous_eeg, got {dataset.representation_type.value}; filter before epoching"
            )
        return self.run(
            dataset,
            config,
            profile=profile,
            target_unit=target_unit,
            target_sfreq=target_sfreq,
            window_cfg=None,
        )

    def run(
        self,
        dataset: EEGDataset,
        config: Optional[EmolabConfig] = None,
        *,
        profile: PreprocessingProfile = PreprocessingProfile.P1_STANDARD_CONFIGURED,
        target_unit: Optional[str] = None,
        target_sfreq: Optional[float] = None,
        window_cfg: Optional[WindowingConfig] = None,
    ) -> PreprocessingResult:
        validate_for_preprocessing(dataset)
        plan = self.plan(
            dataset, config, profile=profile, target_unit=target_unit, target_sfreq=target_sfreq
        )
        if not plan.can_execute:
            raise PolicyError(
                f"Preprocessing plan blocked: {list(plan.blocking_reasons)}",
                context={"reasons": list(plan.blocking_reasons)},
            )

        cur_data = dataset.data
        cur_sfreq = dataset.sampling_frequency
        cur_units = dataset.units
        ps = dataset.preprocessing_state
        steps = list(ps.steps)
        bp_st, hp_st, lp_st = ps.bandpass_status, ps.highpass_status, ps.lowpass_status
        notch_st, ref_st, ref_scheme = ps.notch_status, ps.reference_status, ps.reference_scheme
        resamp_st = ps.resampling_status
        history: list[str] = list(dataset.provenance.transformation_history) if dataset.provenance else []

        def _add_step(op: str, params: dict, before_sf: float | None = None, after_sf: float | None = None) -> None:
            steps.append(PreprocessingStepRecord(
                operation=op,
                status=OperationStatus.PERFORMED,
                order=len(steps),
                params=params,
                before_sfreq=before_sf,
                after_sfreq=after_sf,
                source="emolab.prep",
                provenance_hash=hash_array(cur_data),
            ))
            history.append(op)

        if dataset.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES and profile != PreprocessingProfile.P0_PRESERVE_VALIDATE:
            prep_cfg = config.preprocessing if config else None
            sig_cfg = config.signal if config else None

            if target_unit is not None:
                if cur_units.state not in {FieldState.KNOWN, FieldState.DECLARED} or not cur_units.value:
                    raise PolicyError(
                        f"Cannot convert or verify units against target_unit={target_unit!r}: "
                        f"dataset units are {cur_units.state.value}",
                        context={"target_unit": target_unit, "unit_state": cur_units.state.value},
                    )
                if cur_units.value != target_unit:
                    u_res = convert_units(cur_data, cur_units, target_unit)
                    if u_res.converted:
                        cur_data = u_res.data
                        cur_units = Field.declared(u_res.target_unit, source="unit_conversion")
                        _add_step("unit_conversion", {"from": u_res.source_unit, "to": u_res.target_unit, "factor": u_res.scale_factor})

            eff_target_sfreq = target_sfreq or (prep_cfg.resample_hz if prep_cfg else None)
            filter_after_resample = bool(prep_cfg.filter_after_resample) if prep_cfg else False

            if filter_after_resample and eff_target_sfreq is not None:
                rs_res = apply_resampling(cur_data, dataset.representation_type, cur_sfreq, target_sfreq=eff_target_sfreq)
                if rs_res.resampled:
                    cur_data = rs_res.data
                    cur_sfreq = Field.declared(rs_res.target_sfreq, source="resampling")
                    resamp_st = OperationStatus.PERFORMED
                    _add_step("resample", {"target_sfreq": rs_res.target_sfreq}, rs_res.original_sfreq, rs_res.target_sfreq)

            if prep_cfg and prep_cfg.band_hz is not None and bp_st != OperationStatus.PERFORMED:
                _logger.info("Preprocessing: bandpass %s Hz on shape=%s", prep_cfg.band_hz, cur_data.shape)
                f_res = apply_filter(
                    cur_data, dataset.representation_type, cur_sfreq,
                    operation="bandpass", low_hz=prep_cfg.band_hz[0], high_hz=prep_cfg.band_hz[1],
                )
                cur_data = f_res.data
                bp_st = OperationStatus.PERFORMED
                _add_step("bandpass", f_res.params)

            notch_hz = (prep_cfg.notch_hz if prep_cfg and prep_cfg.notch_hz else None) or (sig_cfg.powerline_hz if sig_cfg else None)
            if notch_hz is not None and notch_st != OperationStatus.PERFORMED:
                _logger.info("Preprocessing: notch %.1f Hz on shape=%s", notch_hz, cur_data.shape)
                n_res = apply_filter(
                    cur_data, dataset.representation_type, cur_sfreq,
                    operation="notch", freq_hz=notch_hz,
                )
                cur_data = n_res.data
                notch_st = OperationStatus.PERFORMED
                _add_step("notch", n_res.params)

            if prep_cfg and prep_cfg.reference is not None and ref_st != OperationStatus.PERFORMED:
                _logger.info("Preprocessing: reference=%s on shape=%s", prep_cfg.reference, cur_data.shape)
                r_res = apply_reference(
                    cur_data, dataset.representation_type, dataset.channels,
                    scheme=prep_cfg.reference,
                )
                cur_data = r_res.data
                ref_st = OperationStatus.PERFORMED
                ref_scheme = r_res.scheme
                _add_step("reference", r_res.params)

            if not filter_after_resample and eff_target_sfreq is not None:
                rs_res = apply_resampling(cur_data, dataset.representation_type, cur_sfreq, target_sfreq=eff_target_sfreq)
                if rs_res.resampled:
                    cur_data = rs_res.data
                    cur_sfreq = Field.declared(rs_res.target_sfreq, source="resampling")
                    resamp_st = OperationStatus.PERFORMED
                    _add_step("resample", {"target_sfreq": rs_res.target_sfreq}, rs_res.original_sfreq, rs_res.target_sfreq)

        new_ps = PreprocessingState(
            original_sfreq=ps.original_sfreq if ps.original_sfreq.value is not None else cur_sfreq,
            current_sfreq=cur_sfreq,
            highpass_status=hp_st,
            lowpass_status=lp_st,
            bandpass_status=bp_st,
            notch_status=notch_st,
            reference_status=ref_st,
            reference_scheme=ref_scheme,
            resampling_status=resamp_st,
            baseline_status=ps.baseline_status,
            artifact_status=ps.artifact_status,
            normalization_status=ps.normalization_status,
            steps=tuple(steps),
        )

        prov = build_provenance_record(
            source_id=dataset.identity.dataset_id,
            component="emolab.prep",
            dataset_id=dataset.identity.dataset_id,
            parent_artifact_id=dataset.provenance.output_id if dataset.provenance else None,
            transformation_history=tuple(history),
            config_fingerprint_hex=config_fingerprint(config) if config else "",
            output_id=short_id("prep", {"ds": dataset.identity.dataset_id, "arr": hash_array(cur_data)}),
        )

        out_ds = EEGDataset(
            identity=dataset.identity,
            representation_type=dataset.representation_type,
            data=cur_data,
            axes=dataset.axes,
            sampling_frequency=cur_sfreq,
            units=cur_units,
            channels=dataset.channels,
            feature_names=dataset.feature_names,
            samples=dataset.samples,
            trials=dataset.trials,
            windows=dataset.windows,
            labels=dataset.labels,
            label_spec=dataset.label_spec,
            preprocessing_state=new_ps,
            provenance=prov,
            metadata=dataset.metadata,
            allow_nonfinite=dataset.allow_nonfinite,
        )

        qc_rep = self.run_qc(out_ds) if (profile == PreprocessingProfile.P2_EXTENDED_QC or (config and config.preprocessing.qc_enabled)) else None

        if window_cfg is not None and out_ds.representation_type == RepresentationType.CONTINUOUS_EEG:
            out_ds = self.window(out_ds, window_cfg)

        return PreprocessingResult(dataset=out_ds, plan=plan, qc_report=qc_rep, provenance=prov)
