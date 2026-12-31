"""Configuration loading, override precedence, and deterministic serialization."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml
from pydantic import ValidationError

from .schema import ConfigError, EmolabConfig

_SECRET_KEY_TOKENS = ("secret", "token", "password", "api_key", "private_key")


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = _deep_merge(dict(merged[k]), v)
        else:
            merged[k] = v
    return merged


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k in sorted(val.keys(), key=str):
            k_str = str(k)
            if any(tok in k_str.lower() for tok in _SECRET_KEY_TOKENS):
                continue
            out[k_str] = _sanitize_value(val[k])
        return out
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(x) for x in val]
    return val


def serialize_config(cfg: EmolabConfig) -> dict[str, Any]:
    """Convert an ``EmolabConfig`` into a deterministic, secret-free JSON-able dict."""
    raw = cfg.model_dump(mode="python")
    return _sanitize_value(raw)


def load_config(
    yaml_path: Optional[str | Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    require_dataset_path: bool = False,
) -> EmolabConfig:
    """Load and validate configuration with precedence: overrides > YAML > defaults."""
    data: dict[str, Any] = {}
    if yaml_path is not None:
        path = Path(yaml_path)
        if not path.exists():
            raise ConfigError(f"Configuration file not found: {path}")
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, Mapping):
            raise ConfigError(f"YAML root must be a mapping, got {type(loaded).__name__}")
        data = dict(loaded)

    if overrides:
        data = _deep_merge(data, overrides)

    try:
        cfg = EmolabConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc

    if require_dataset_path:
        if cfg.dataset.path is None or not cfg.dataset.path.exists():
            raise ConfigError(f"dataset.path does not exist: {cfg.dataset.path}")

    return cfg
