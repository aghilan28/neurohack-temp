"""Phase 5 End-to-End Adaptability Pipeline & Dataset Validation Levels (L1-L6)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from emolab.config import EmolabConfig

from .adaptability import (
    DefaultCompatibilityValidator,
    DefaultDiscoveryBoundary,
    InterpretationResult,
    NormalizationResult,
    ResolutionResult,
)
from .adapters.base import SemanticMapping
from .harmonization import (
    IdentityOverride,
    TargetTransformSpec,
    UniversalCanonicalNormalizer,
    UniversalMetadataLabelResolver,
)
from .inspection import DatasetInspectionReport, InspectionMode, inspect_dataset_full
from .mat_interpreter import InterpreterLimits
from .profile import DatasetProfileConfig, ProfileValidationError, load_dataset_profile
from .signal_interpreter import UniversalDatasetInterpreter


class DatasetValidationLevel(str, Enum):
    """Graduated dataset validation levels from file opening (L1) to scientific evaluation (L6)."""

    L1_FILE_COMPATIBILITY = "L1"
    L2_STRUCTURAL_INTERPRETATION = "L2"
    L3_INGESTION_CORRECTNESS = "L3"
    L4_PROCESSING_COMPATIBILITY = "L4"
    L5_MODEL_COMPATIBILITY = "L5"
    L6_SCIENTIFIC_EVALUATION = "L6"


class ValidationEvidenceRecord(BaseModel):
    """Honest, evidence-backed record of validation levels achieved for a dataset."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    level_achieved: Optional[DatasetValidationLevel] = None
    passed_levels: tuple[DatasetValidationLevel, ...] = ()
    failed_level: Optional[DatasetValidationLevel] = None
    profile_schema_version: Optional[str] = None
    real_data: bool = False
    notes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class AdaptabilityIngestionResult:
    """Complete output of the 5-phase adaptability ingestion pipeline."""

    normalization: NormalizationResult
    inspection: DatasetInspectionReport
    interpretation: InterpretationResult
    resolution: ResolutionResult
    validation_evidence: ValidationEvidenceRecord


class AdaptabilityPipeline:
    """Coordinates Phases 1-4 into one profile-governed canonical ingestion workflow."""

    def __init__(self, limits: Optional[InterpreterLimits] = None) -> None:
        self.discovery = DefaultDiscoveryBoundary()
        self.interpreter = UniversalDatasetInterpreter(limits=limits)
        self.resolver = UniversalMetadataLabelResolver()
        self.validator = DefaultCompatibilityValidator()
        self.normalizer = UniversalCanonicalNormalizer()

    def ingest(
        self,
        source: str | Path,
        *,
        profile: Optional[DatasetProfileConfig] = None,
        profile_path: Optional[str | Path] = None,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        overrides: tuple[IdentityOverride, ...] = (),
        target_transform: Optional[TargetTransformSpec] = None,
        channel_policy: str = "strict",
        allow_positional_identity: bool = False,
        require_confirmed_profile: bool = True,
    ) -> AdaptabilityIngestionResult:
        """Execute Discovery -> Inspection -> Profile Gate -> Interpretation -> Harmonization -> EEGDataset."""
        eff_profile = profile
        if eff_profile is None and profile_path is not None:
            eff_profile = load_dataset_profile(profile_path, require_confirmed=require_confirmed_profile)
        elif eff_profile is not None and require_confirmed_profile and (eff_profile.draft or not eff_profile.confirmed_by_user):
            raise ProfileValidationError(
                "DatasetProfileConfig is an unconfirmed draft; review and confirm before ingestion"
            )

        passed: list[DatasetValidationLevel] = []
        disc = self.discovery.discover(source)
        inspection = inspect_dataset_full(
            source,
            mode=InspectionMode.STRUCTURAL,
            include_draft_profile=False,
            discovery=disc,
        )
        passed.append(DatasetValidationLevel.L1_FILE_COMPATIBILITY)

        interp = self.interpreter.interpret(disc, config=config, mapping=mapping, profile=eff_profile)
        passed.append(DatasetValidationLevel.L2_STRUCTURAL_INTERPRETATION)

        resolved = self.resolver.resolve(
            interp,
            config=config,
            mapping=mapping,
            profile=eff_profile,
            overrides=overrides,
            target_transform=target_transform,
            channel_policy=channel_policy,
            allow_positional_identity=allow_positional_identity,
        )
        compat = self.validator.validate(resolved, raise_on_error=True)
        norm = self.normalizer.normalize(resolved, compat)
        if config and config.evaluation.protocol_id in {"P01", "P09"}:
            from emolab.contracts import FieldState
            from .exceptions import CompatibilityValidationError

            if any(s.subject_id.state == FieldState.MISSING for s in norm.dataset.samples):
                raise CompatibilityValidationError(
                    f"Protocol {config.evaluation.protocol_id} requires known subject_id on all samples (L3 withheld)",
                    context={"protocol_id": config.evaluation.protocol_id, "failed_level": "L3"},
                )

        if eff_profile and eff_profile.metadata.metadata_files:
            import pandas as pd
            from .exceptions import MetadataJoinError
            from .harmonization import JoinSpec, execute_metadata_join

            root_dir = Path(disc.root_path) if Path(disc.root_path).is_dir() else Path(disc.root_path).parent
            join_reports: list[dict[str, Any]] = []
            sample_metadata: dict[str, dict[str, Any]] = {}
            for m_rel in eff_profile.metadata.metadata_files:
                m_path = (root_dir / m_rel).resolve()
                if not m_path.is_relative_to(root_dir.resolve()):
                    raise MetadataJoinError(f"Metadata file escapes dataset root: {m_rel!r}")
                if not m_path.exists():
                    raise MetadataJoinError(f"Declared metadata file not found: {m_rel!r}")
                sep = "\t" if m_path.suffix.lower() == ".tsv" else ","
                meta_df = pd.read_csv(m_path, sep=sep)
                if eff_profile.metadata.join_keys:
                    jkey = eff_profile.metadata.join_keys[0]
                    rec_rows = []
                    for s in norm.dataset.samples:
                        val = getattr(s, jkey, None)
                        if val is not None and hasattr(val, "value"):
                            rec_rows.append({jkey: val.value})
                        else:
                            rec_rows.append({jkey: s.sample_id})
                    joined_rows, jrep = execute_metadata_join(
                        rec_rows,
                        meta_df,
                        JoinSpec(
                            recording_key=jkey,
                            metadata_key=jkey,
                            cardinality="one_to_many",
                            allow_unused_metadata=True,
                        ),
                    )
                    join_reports.append({"file": m_rel, **jrep.model_dump(mode="json")})
                    for rec, jrow in zip(norm.dataset.samples, joined_rows):
                        merged = sample_metadata.setdefault(rec.sample_id, {})
                        merged.update({k: v for k, v in jrow.items() if k != jkey})
            if join_reports:
                ds_old = norm.dataset
                ds_with_joins = type(ds_old)(
                    identity=ds_old.identity,
                    representation_type=ds_old.representation_type,
                    data=ds_old.data,
                    axes=ds_old.axes,
                    sampling_frequency=ds_old.sampling_frequency,
                    units=ds_old.units,
                    channels=ds_old.channels,
                    feature_names=ds_old.feature_names,
                    samples=ds_old.samples,
                    labels=ds_old.labels,
                    label_spec=ds_old.label_spec,
                    preprocessing_state=ds_old.preprocessing_state,
                    provenance=ds_old.provenance,
                    metadata={
                        **ds_old.metadata,
                        "metadata_joins": join_reports,
                        "sample_metadata": sample_metadata,
                    },
                    allow_nonfinite=ds_old.allow_nonfinite,
                )
                norm = NormalizationResult(
                    dataset=ds_with_joins,
                    compatibility=norm.compatibility,
                    validation=norm.validation,
                    provenance=norm.provenance,
                )

        # BLK-07: load declared sidecar/label files when present; fail closed on parse error.
        if eff_profile and (eff_profile.files.label_patterns or eff_profile.files.sidecar_patterns):
            import fnmatch
            import json as _json
            import pandas as _pd
            from .exceptions import MappingValidationError

            sidecar_meta: dict[str, Any] = {}
            patterns = (*eff_profile.files.label_patterns, *eff_profile.files.sidecar_patterns)
            for f_entry in disc.files:
                if any(fnmatch.fnmatch(f_entry.relative_path, pat) for pat in patterns):
                    fp = Path(f_entry.path)
                    try:
                        if fp.suffix.lower() == ".json":
                            sidecar_meta[f_entry.relative_path] = _json.loads(fp.read_text(encoding="utf-8"))
                        elif fp.suffix.lower() in {".csv", ".tsv"}:
                            sep = "\t" if fp.suffix.lower() == ".tsv" else ","
                            sidecar_meta[f_entry.relative_path] = _pd.read_csv(fp, sep=sep).to_dict(orient="list")
                    except Exception as exc:
                        raise MappingValidationError(
                            f"Declared sidecar/label file {f_entry.relative_path!r} could not be parsed: {exc}"
                        ) from exc
            if sidecar_meta:
                ds_old = norm.dataset
                ds_sc = type(ds_old)(
                    identity=ds_old.identity,
                    representation_type=ds_old.representation_type,
                    data=ds_old.data,
                    axes=ds_old.axes,
                    sampling_frequency=ds_old.sampling_frequency,
                    units=ds_old.units,
                    channels=ds_old.channels,
                    feature_names=ds_old.feature_names,
                    samples=ds_old.samples,
                    labels=ds_old.labels,
                    label_spec=ds_old.label_spec,
                    preprocessing_state=ds_old.preprocessing_state,
                    provenance=ds_old.provenance,
                    metadata={**ds_old.metadata, "sidecar_labels": sidecar_meta},
                    allow_nonfinite=ds_old.allow_nonfinite,
                )
                norm = NormalizationResult(
                    dataset=ds_sc,
                    compatibility=norm.compatibility,
                    validation=norm.validation,
                    provenance=norm.provenance,
                )

        passed.append(DatasetValidationLevel.L3_INGESTION_CORRECTNESS)

        evidence = ValidationEvidenceRecord(
            dataset_id=norm.dataset.identity.dataset_id,
            level_achieved=DatasetValidationLevel.L3_INGESTION_CORRECTNESS,
            passed_levels=tuple(passed),
            profile_schema_version=eff_profile.schema_version if eff_profile else None,
            real_data=False,
            notes=interp.structural_notes,
        )
        return AdaptabilityIngestionResult(
            normalization=norm,
            inspection=inspection,
            interpretation=interp,
            resolution=resolved,
            validation_evidence=evidence,
        )

    def advance_validation_level(
        self,
        evidence: ValidationEvidenceRecord,
        level: DatasetValidationLevel,
        *,
        real_data: Optional[bool] = None,
        note: Optional[str] = None,
    ) -> ValidationEvidenceRecord:
        """Advance ``ValidationEvidenceRecord`` after a downstream stage (L4/L5/L6) succeeds."""
        passed = tuple(dict.fromkeys([*evidence.passed_levels, level]))
        notes = (*evidence.notes, note) if note else evidence.notes
        return evidence.model_copy(
            update={
                "level_achieved": level,
                "passed_levels": passed,
                "real_data": evidence.real_data if real_data is None else real_data,
                "notes": notes,
            }
        )
