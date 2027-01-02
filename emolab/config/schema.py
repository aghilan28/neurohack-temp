"""Typed, strict configuration schemas for emolab."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from emolab.contracts import MissingLabelPolicy, RepresentationType, TaskType
from .settings import ProjectSettings


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class DatasetConfig(_StrictModel):
    path: Optional[Path] = None
    dataset_id: str = "unspecified"
    representation: Optional[RepresentationType] = None
    adapter_id: Optional[str] = None
    array_key: Optional[str] = None
    label_key: Optional[str] = None
    subject_key: Optional[str] = None
    session_key: Optional[str] = None
    trial_key: Optional[str] = None
    stimulus_key: Optional[str] = None
    group_key: Optional[str] = None
    sidecar_path: Optional[str] = None
    require_labels: bool = False
    expected_subjects: Optional[int] = Field(default=None, ge=1)


class MetadataConfig(_StrictModel):
    subject_field: Optional[str] = None
    session_field: Optional[str] = None
    trial_field: Optional[str] = None
    stimulus_field: Optional[str] = None
    group_field: Optional[str] = None
    sample_field: Optional[str] = None
    window_field: Optional[str] = None
    feature_columns: tuple[str, ...] = ()


class LabelConfig(_StrictModel):
    target_field: Optional[str] = None
    task_type: TaskType = TaskType.MULTICLASS_CLASSIFICATION
    mapping: dict[str, int] = Field(default_factory=dict)
    class_names: tuple[str, ...] = ()
    missing_policy: MissingLabelPolicy = MissingLabelPolicy.ERROR

    @model_validator(mode="after")
    def _validate_labels(self) -> "LabelConfig":
        if self.class_names and self.mapping:
            max_id = len(self.class_names) - 1
            for raw_k, cid in self.mapping.items():
                if cid < 0 or cid > max_id:
                    raise ConfigError(
                        f"Label mapping '{raw_k}' -> {cid} out of range for class_names (0..{max_id})"
                    )
        if self.task_type == TaskType.MULTICLASS_CLASSIFICATION and self.class_names:
            if len(self.class_names) < 3:
                raise ConfigError(
                    f"multiclass_classification requires at least 3 class_names, got {self.class_names}"
                )
            if self.mapping:
                mapped_ids = set(self.mapping.values())
                expected_ids = set(range(len(self.class_names)))
                if mapped_ids != expected_ids:
                    raise ConfigError(
                        f"multiclass_classification mapping values {sorted(mapped_ids)} must cover all class_ids {sorted(expected_ids)}"
                    )
        return self


class SignalConfig(_StrictModel):
    sfreq_hz: Optional[float] = Field(default=None, gt=0.0)
    units: Optional[str] = None
    channels: tuple[str, ...] = ()
    powerline_hz: Optional[float] = Field(default=50.0, gt=0.0)


class PreprocessingConfig(_StrictModel):
    policy: str = "conditional"  # conditional | skip | force_raw
    band_hz: Optional[tuple[float, float]] = None
    notch_hz: Optional[float] = Field(default=None, gt=0.0)
    reference: Optional[str] = None
    resample_hz: Optional[float] = Field(default=None, gt=0.0)
    qc_enabled: bool = True
    qc: dict[str, Any] = Field(default_factory=dict)
    filter_after_resample: bool = False

    @model_validator(mode="after")
    def _validate_band(self) -> "PreprocessingConfig":
        if self.band_hz is not None:
            lo, hi = self.band_hz
            if lo <= 0 or hi <= lo:
                raise ConfigError(f"Invalid preprocessing band_hz={self.band_hz}; require 0 < low < high")
        return self


class SubjectNormConfig(_StrictModel):
    mode: str = "none"  # none | zscore | robust | baseline_logratio | causal
    causal_prefix_windows: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_norm_mode(self) -> "SubjectNormConfig":
        allowed = {"none", "zscore", "robust", "baseline_logratio", "causal"}
        if self.mode not in allowed:
            raise ConfigError(f"Unsupported subject_normalization.mode={self.mode!r}; allowed={sorted(allowed)}")
        return self


class FeatureConfig(_StrictModel):
    families: tuple[str, ...] = ("rbp", "spec_ent", "hjorth", "moments")
    allow_redundant_families: bool = False
    bands_hz: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 45.0),
        }
    )
    window_sec: float = Field(default=4.0, gt=0.0)
    overlap: float = Field(default=0.5, ge=0.0, lt=1.0)
    representation: str = "tabular"
    subject_normalization: SubjectNormConfig = Field(default_factory=SubjectNormConfig)
    freq: dict[str, Any] = Field(default_factory=dict)
    time: dict[str, Any] = Field(default_factory=dict)
    reduce_dim: Optional[int] = Field(default=None, ge=1)
    whiten: bool = False
    enforce_band_filter_alignment: bool = False

    @model_validator(mode="after")
    def _validate_features(self) -> "FeatureConfig":
        allowed_families = {
            "rbp", "log_power", "rel_power", "de", "hjorth", "spec_ent", "ratios", "moments", "dasm", "rasm",
        }
        bad_fam = [f for f in self.families if f not in allowed_families]
        if bad_fam:
            raise ConfigError(f"Unsupported feature families: {bad_fam}; allowed={sorted(allowed_families)}")
        if not self.families:
            raise ConfigError("features.families cannot be empty")
        allowed_reps = {"tabular", "covariance", "tensor", "fusion"}
        if self.representation not in allowed_reps:
            raise ConfigError(f"Unsupported features.representation={self.representation!r}; allowed={sorted(allowed_reps)}")
        return self


class EvaluationConfig(_StrictModel):
    protocol_id: Optional[str] = None
    group_key: Optional[str] = None
    n_splits: int = Field(default=5, ge=2)
    seed: int = Field(default=42, ge=0)
    aggregation_mode: str = "mean_proba"  # none | mean_proba | median_proba | vote | mean_feature
    aggregation_reducer: str = "mean_stats"  # mean_stats | mean
    aggregation_min_windows: int = Field(default=1, ge=1)
    headline_unit: str = "trial"  # window | trial
    required_protocols: tuple[str, ...] = ()
    claim_gate: str = "standard"  # standard | strict
    p09_stimulus_folds: Optional[int] = Field(default=None, ge=1)
    workers: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_evaluation(self) -> "EvaluationConfig":
        allowed_modes = {"none", "mean_proba", "median_proba", "vote", "mean_feature"}
        if self.aggregation_mode not in allowed_modes:
            raise ConfigError(
                f"Unsupported evaluation.aggregation_mode={self.aggregation_mode!r}; allowed={sorted(allowed_modes)}"
            )
        allowed_reducers = {"mean_stats", "mean"}
        if self.aggregation_reducer not in allowed_reducers:
            raise ConfigError(
                f"Unsupported evaluation.aggregation_reducer={self.aggregation_reducer!r}; allowed={sorted(allowed_reducers)}"
            )
        if self.p09_stimulus_folds is not None:
            import warnings as _warn

            _warn.warn(
                "evaluation.p09_stimulus_folds is deprecated and ignored — P09 is exhaustive (n_subj x n_stim folds).",
                DeprecationWarning,
                stacklevel=2,
            )
        return self


class ModelConfig(_StrictModel):
    model_id: str = "L1"
    params: dict[str, Any] = Field(default_factory=dict)
    max_train_seconds: float = Field(default=60.0, gt=0.0)
    device: str = "cpu"

    @model_validator(mode="after")
    def _validate_model_cfg(self) -> "ModelConfig":
        if self.device not in {"cpu", "cuda", "auto"}:
            raise ConfigError(f"Unsupported model.device={self.device!r}; allowed=('cpu', 'cuda', 'auto')")
        return self


class CacheConfig(_StrictModel):
    enabled: bool = True
    dir: Path = Path(".cache/emolab")


class CheckpointConfig(_StrictModel):
    enabled: bool = True
    save_every_folds: int = Field(default=100, ge=1)
    resume: bool = True


class OutputConfig(_StrictModel):
    runs_dir: Optional[Path] = None
    save_predictions: bool = True
    submission_format: Optional[str] = None
    refit_on_all_data: bool = False


class EmolabConfig(_StrictModel):
    """Complete validated configuration object for emolab."""

    project: ProjectSettings = Field(default_factory=ProjectSettings)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    metadata: MetadataConfig = Field(default_factory=MetadataConfig)
    labels: LabelConfig = Field(default_factory=LabelConfig)
    signal: SignalConfig = Field(default_factory=SignalConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _validate_cross_sections(self) -> "EmolabConfig":
        if self.dataset.representation == RepresentationType.PRE_EXTRACTED_FEATURES:
            if self.preprocessing.policy == "force_raw":
                raise ConfigError(
                    "Contradictory config: pre_extracted_features cannot use preprocessing.policy='force_raw'"
                )
        if self.signal.sfreq_hz is not None and self.preprocessing.band_hz is not None:
            nyq = self.signal.sfreq_hz / 2.0
            _, hi = self.preprocessing.band_hz
            if hi >= nyq:
                raise ConfigError(
                    f"preprocessing.band_hz high={hi} Hz must be < Nyquist ({nyq} Hz)"
                )
        return self
