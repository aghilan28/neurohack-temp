"""Versioned YAML Dataset Profile schema, strict validation, and draft profile generation."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from .readers import create_default_reader_registry

if TYPE_CHECKING:
    from .inspection import DatasetInspectionReport

PROFILE_SCHEMA_VERSION = "1.0.0"
SUPPORTED_PROFILE_SCHEMA_VERSIONS = ("1.0.0",)


class ProfileValidationError(ValueError):
    """Raised when a YAML dataset profile is invalid, unsafe, or unconfirmed."""


class EvidenceStatus(str, Enum):
    OBSERVED = "observed"
    INFERRED = "inferred"
    UNRESOLVED = "unresolved"
    USER_CONFIGURED = "user_configured"


class _StrictProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _validate_safe_relative_pattern(pattern: str) -> str:
    p = pattern.strip()
    if not p:
        raise ProfileValidationError("File pattern must not be empty")
    if p.startswith("/") or p.startswith("\\") or re.match(r"^[A-Za-z]:", p):
        raise ProfileValidationError(f"Unsafe absolute path pattern rejected: {pattern!r}")
    if ".." in Path(p.replace("\\", "/")).parts:
        raise ProfileValidationError(f"Unsafe parent-traversal ('..') pattern rejected: {pattern!r}")
    return p


class DatasetInfoSection(_StrictProfileModel):
    dataset_id: str = "unspecified"
    name: str = ""
    version: str = ""
    description: str = ""
    schema_version: str = PROFILE_SCHEMA_VERSION


class FileRolesSection(_StrictProfileModel):
    signal_patterns: tuple[str, ...] = ()
    metadata_patterns: tuple[str, ...] = ()
    label_patterns: tuple[str, ...] = ()
    event_patterns: tuple[str, ...] = ()
    sidecar_patterns: tuple[str, ...] = ()
    auxiliary_patterns: tuple[str, ...] = ()
    ignored_patterns: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_patterns(self) -> "FileRolesSection":
        for field_name in (
            "signal_patterns",
            "metadata_patterns",
            "label_patterns",
            "event_patterns",
            "sidecar_patterns",
            "auxiliary_patterns",
            "ignored_patterns",
        ):
            for pat in getattr(self, field_name):
                _validate_safe_relative_pattern(pat)
        return self


class SignalsSection(_StrictProfileModel):
    reader_id: Optional[str] = None
    adapter_id: Optional[str] = None
    data_path: Optional[str] = None
    nested_field_path: Optional[str] = None

    @field_validator("reader_id")
    @classmethod
    def _check_reader(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            known = create_default_reader_registry().list_readers()
            if v not in known:
                raise ProfileValidationError(f"Unknown reader_id {v!r}; supported={list(known)}")
        return v

    @field_validator("data_path")
    @classmethod
    def _check_data_path(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return _validate_safe_relative_pattern(v)
        return v


class StructureSection(_StrictProfileModel):
    representation: Optional[str] = None  # continuous_eeg | epoched_eeg | pre_extracted_features
    organization: Optional[str] = None  # single_file | multi_subject | multi_session | mixed

    @field_validator("representation")
    @classmethod
    def _check_rep(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"continuous_eeg", "epoched_eeg", "pre_extracted_features"}:
            raise ProfileValidationError(f"Invalid structure.representation: {v!r}")
        return v

    @field_validator("organization")
    @classmethod
    def _check_org(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"single_file", "multi_subject", "multi_session", "mixed"}:
            raise ProfileValidationError(f"Invalid structure.organization: {v!r}")
        return v
    @classmethod
    def _check_rep(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"continuous_eeg", "epoched_eeg", "pre_extracted_features"}:
            raise ProfileValidationError(f"Invalid structure.representation: {v!r}")
        return v


class AxesSection(_StrictProfileModel):
    order: tuple[str, ...] = ()


class SamplingSection(_StrictProfileModel):
    sfreq_hz: Optional[float] = Field(default=None, gt=0.0)
    source: Optional[str] = None
    units: Optional[str] = None


class ChannelsSection(_StrictProfileModel):
    names: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    count: Optional[int] = Field(default=None, ge=1)


class IdentitiesSection(_StrictProfileModel):
    subject_source: Optional[str] = None
    session_source: Optional[str] = None
    trial_source: Optional[str] = None
    stimulus_source: Optional[str] = None
    group_source: Optional[str] = None
    filename_regex: Optional[str] = None


class MetadataSection(_StrictProfileModel):
    metadata_files: tuple[str, ...] = ()
    join_keys: tuple[str, ...] = ()

    @field_validator("metadata_files")
    @classmethod
    def _check_meta_files(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_validate_safe_relative_pattern(p) for p in v)


class LabelsSection(_StrictProfileModel):
    source: Optional[str] = None
    field_or_column: Optional[str] = None
    label_type: Optional[str] = None  # discrete | continuous_rating | annotations
    class_mapping: dict[str, int] = Field(default_factory=dict)
    rating_dimensions: tuple[str, ...] = ()
    missing_policy: str = "error"

    @field_validator("label_type")
    @classmethod
    def _check_label_type(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"discrete", "continuous_rating", "annotations"}:
            raise ProfileValidationError(f"Invalid labels.label_type: {v!r}")
        return v


class TrialsSection(_StrictProfileModel):
    trial_dimension: Optional[str] = None
    variable_length: Optional[bool] = None


class PreprocessingHistorySection(_StrictProfileModel):
    filtered: Optional[bool] = None
    notch_applied: Optional[bool] = None
    resampled: Optional[bool] = None
    referenced: Optional[str] = None
    baseline_corrected: Optional[bool] = None
    artifact_processed: Optional[bool] = None
    notes: tuple[str, ...] = ()


class ChannelPolicySection(_StrictProfileModel):
    selected_channels: tuple[str, ...] = ()
    channel_order: tuple[str, ...] = ()
    channel_types: dict[str, str] = Field(default_factory=dict)


class TargetsSection(_StrictProfileModel):
    target_names: tuple[str, ...] = ()
    binarize_threshold: Optional[float] = None


class DatasetProfileConfig(_StrictProfileModel):
    """Strict versioned YAML Dataset Profile describing how NeuroVision should interpret a dataset."""

    schema_version: str = PROFILE_SCHEMA_VERSION
    draft: bool = True
    confirmed_by_user: bool = False
    evidence: dict[str, EvidenceStatus] = Field(default_factory=dict)

    dataset: DatasetInfoSection = Field(default_factory=DatasetInfoSection)
    files: FileRolesSection = Field(default_factory=FileRolesSection)
    signals: SignalsSection = Field(default_factory=SignalsSection)
    structure: StructureSection = Field(default_factory=StructureSection)
    axes: AxesSection = Field(default_factory=AxesSection)
    sampling: SamplingSection = Field(default_factory=SamplingSection)
    channels: ChannelsSection = Field(default_factory=ChannelsSection)
    identities: IdentitiesSection = Field(default_factory=IdentitiesSection)
    metadata: MetadataSection = Field(default_factory=MetadataSection)
    labels: LabelsSection = Field(default_factory=LabelsSection)
    trials: TrialsSection = Field(default_factory=TrialsSection)
    preprocessing: PreprocessingHistorySection = Field(default_factory=PreprocessingHistorySection)
    channel_policy: ChannelPolicySection = Field(default_factory=ChannelPolicySection)
    targets: TargetsSection = Field(default_factory=TargetsSection)

    @model_validator(mode="after")
    def _validate_schema_version(self) -> "DatasetProfileConfig":
        if self.schema_version not in SUPPORTED_PROFILE_SCHEMA_VERSIONS:
            raise ProfileValidationError(
                f"Unsupported profile schema_version {self.schema_version!r}; "
                f"supported={list(SUPPORTED_PROFILE_SCHEMA_VERSIONS)}"
            )
        return self


def validate_dataset_profile(raw: dict[str, Any] | str | Path) -> DatasetProfileConfig:
    """Validate a raw dict or YAML string/path into a ``DatasetProfileConfig``."""
    if isinstance(raw, Path):
        data = yaml.safe_load(raw.read_text(encoding="utf-8"))
    elif isinstance(raw, str):
        data = yaml.safe_load(raw)
    else:
        data = raw
    if not isinstance(data, dict):
        raise ProfileValidationError("Dataset profile must deserialize to a mapping/dictionary")
    if "schema_version" not in data:
        raise ProfileValidationError("Dataset profile requires explicit 'schema_version'")
    try:
        return DatasetProfileConfig.model_validate(data)
    except ProfileValidationError:
        raise
    except Exception as exc:
        raise ProfileValidationError(f"Invalid dataset profile: {exc}") from exc


def load_dataset_profile(
    path: str | Path,
    *,
    require_confirmed: bool = False,
) -> DatasetProfileConfig:
    """Load and validate a YAML dataset profile; optionally enforce user confirmation."""
    p = Path(path)
    if not p.exists():
        raise ProfileValidationError(f"Dataset profile not found: {p}")
    profile = validate_dataset_profile(p)
    if require_confirmed and (profile.draft or not profile.confirmed_by_user):
        raise ProfileValidationError(
            f"Dataset profile {p} is still an unconfirmed draft (draft={profile.draft}, "
            f"confirmed_by_user={profile.confirmed_by_user}); review and confirm before ingestion"
        )
    if require_confirmed:
        if profile.evidence.get("axes.order") == EvidenceStatus.UNRESOLVED and not profile.axes.order:
            raise ProfileValidationError(f"Profile {p} has unresolved 'axes.order'")
        if profile.evidence.get("structure.representation") == EvidenceStatus.UNRESOLVED and not profile.structure.representation:
            raise ProfileValidationError(f"Profile {p} has unresolved 'structure.representation'")
        if (
            profile.evidence.get("sampling.sfreq_hz") == EvidenceStatus.UNRESOLVED
            and profile.sampling.sfreq_hz is None
            and profile.structure.representation != "pre_extracted_features"
        ):
            raise ProfileValidationError(f"Profile {p} has unresolved 'sampling.sfreq_hz'")
    return profile


def save_dataset_profile(profile: DatasetProfileConfig, path: str | Path) -> Path:
    """Serialize a ``DatasetProfileConfig`` deterministically to YAML."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = profile.model_dump(mode="json")
    target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def generate_draft_profile(report: "DatasetInspectionReport") -> DatasetProfileConfig:
    """Deterministically build a draft ``DatasetProfileConfig`` from inspection evidence."""
    evidence: dict[str, EvidenceStatus] = {}
    summary = report.dataset_summary
    sig_info = report.signal_characteristics
    ch_info = report.channel_info
    sf_info = report.sampling_info
    lbl_info = report.label_and_rating_info
    id_info = report.identity_and_metadata_info
    roles = report.file_role_classifications

    # Representation
    rep_cands = sig_info.get("representation_candidates", [])
    rep: Optional[str] = None
    axes_order: tuple[str, ...] = ()
    if len(rep_cands) == 1 and rep_cands[0] in {"continuous_eeg", "epoched_eeg", "pre_extracted_features"}:
        rep = rep_cands[0]
        evidence["structure.representation"] = EvidenceStatus.INFERRED
        if rep == "continuous_eeg":
            axes_order = ("channels", "time")
        elif rep == "epoched_eeg":
            axes_order = ("trials", "channels", "time")
        else:
            axes_order = ("samples", "features")
        evidence["axes.order"] = EvidenceStatus.INFERRED
    else:
        evidence["structure.representation"] = EvidenceStatus.UNRESOLVED
        evidence["axes.order"] = EvidenceStatus.UNRESOLVED

    # Sampling frequency & units
    sfreqs = sf_info.get("observed_sfreqs_hz", [])
    sfreq_val: Optional[float] = float(sfreqs[0]) if len(sfreqs) == 1 else None
    evidence["sampling.sfreq_hz"] = EvidenceStatus.OBSERVED if sfreq_val is not None else EvidenceStatus.UNRESOLVED
    units_obs = sf_info.get("observed_units", [])
    units_val: Optional[str] = str(units_obs[0]) if len(units_obs) == 1 else None
    evidence["sampling.units"] = EvidenceStatus.OBSERVED if units_val is not None else EvidenceStatus.UNRESOLVED

    # Channels
    ch_counts = ch_info.get("observed_counts", [])
    ch_count_val: Optional[int] = int(ch_counts[0]) if len(ch_counts) == 1 else None
    ch_names_obs = tuple(ch_info.get("observed_names", ()))
    evidence["channels"] = EvidenceStatus.OBSERVED if ch_names_obs else EvidenceStatus.UNRESOLVED

    # Labels
    cand_lbl_fields = lbl_info.get("candidate_label_fields", [])
    lbl_col = str(cand_lbl_fields[0]) if len(cand_lbl_fields) == 1 else None
    evidence["labels.field_or_column"] = EvidenceStatus.INFERRED if lbl_col else EvidenceStatus.UNRESOLVED

    # Identities & metadata
    meta_files = tuple(roles.get("metadata_table", ()))
    cand_subj = id_info.get("candidate_subject_fields", [])
    subj_src = str(cand_subj[0]) if len(cand_subj) == 1 else None
    evidence["identities.subject_source"] = EvidenceStatus.INFERRED if subj_src else EvidenceStatus.UNRESOLVED

    ds_name = Path(summary.get("dataset_root", "dataset")).name or "dataset"
    return DatasetProfileConfig(
        schema_version=PROFILE_SCHEMA_VERSION,
        draft=True,
        confirmed_by_user=False,
        evidence=evidence,
        dataset=DatasetInfoSection(
            dataset_id=ds_name,
            name=ds_name,
            schema_version=PROFILE_SCHEMA_VERSION,
        ),
        files=FileRolesSection(
            signal_patterns=tuple(roles.get("raw_eeg", ())) + tuple(roles.get("preprocessed_eeg", ())),
            metadata_patterns=meta_files,
            label_patterns=tuple(roles.get("labels_or_ratings", ())),
            event_patterns=tuple(roles.get("events_or_annotations", ())),
            sidecar_patterns=tuple(roles.get("sidecar", ())),
            auxiliary_patterns=tuple(roles.get("auxiliary_physiological", ())),
            ignored_patterns=tuple(roles.get("documentation", ())),
        ),
        signals=SignalsSection(),
        structure=StructureSection(
            representation=rep,
            organization="single_file" if summary.get("file_count", 0) == 1 else "mixed",
        ),
        axes=AxesSection(order=axes_order),
        sampling=SamplingSection(
            sfreq_hz=sfreq_val,
            source="header" if sfreq_val is not None else None,
            units=units_val,
        ),
        channels=ChannelsSection(
            names=ch_names_obs,
            count=ch_count_val,
        ),
        identities=IdentitiesSection(subject_source=subj_src),
        metadata=MetadataSection(metadata_files=meta_files),
        labels=LabelsSection(field_or_column=lbl_col),
    )
