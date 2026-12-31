"""Centralised project configuration conventions for emolab."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class ProjectSettings(BaseModel):
    """Immutable project paths and baseline environment defaults."""

    root_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    runs_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "runs")
    docs_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "docs")
    wheelhouse_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "wheelhouse")
    default_powerline_hz: float = 50.0  # IIT Madras / India grid default; override per dataset
    default_band_hz: tuple[float, float] = (0.5, 45.0)
    log_level: str = "INFO"


def get_settings() -> ProjectSettings:
    """Return the default ``ProjectSettings`` instance."""
    return ProjectSettings()
