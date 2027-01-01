"""Phase 5 End-to-End Adaptability Pipeline & Dataset Validation Levels (L1-L6)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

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
        inspection = inspect_dataset_full(source, mode=InspectionMode.STRUCTURAL, include_draft_profile=False)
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
