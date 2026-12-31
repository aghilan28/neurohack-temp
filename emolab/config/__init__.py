"""Centralised project configuration and logging setup."""

from __future__ import annotations

from .loader import load_config, serialize_config
from .logging import configure_logging, get_logger
from .schema import (
    ConfigError,
    DatasetConfig,
    EmolabConfig,
    EvaluationConfig,
    FeatureConfig,
    LabelConfig,
    MetadataConfig,
    ModelConfig,
    OutputConfig,
    PreprocessingConfig,
    SignalConfig,
)
from .settings import ProjectSettings, get_settings

__all__ = [
    "ConfigError",
    "DatasetConfig",
    "EmolabConfig",
    "EvaluationConfig",
    "FeatureConfig",
    "LabelConfig",
    "MetadataConfig",
    "ModelConfig",
    "OutputConfig",
    "PreprocessingConfig",
    "ProjectSettings",
    "SignalConfig",
    "configure_logging",
    "get_logger",
    "get_settings",
    "load_config",
    "serialize_config",
]
