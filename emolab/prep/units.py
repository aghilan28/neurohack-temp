"""Explicit physical unit validation and conversion (never guesses units)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emolab.contracts import Field, FieldState

from .exceptions import UnitConversionError

# Scale factors relative to Volts (V)
_TO_VOLTS: dict[str, float] = {
    "v": 1.0,
    "volt": 1.0,
    "volts": 1.0,
    "mv": 1e-3,
    "millivolt": 1e-3,
    "millivolts": 1e-3,
    "uv": 1e-6,
    "µv": 1e-6,
    "microvolt": 1e-6,
    "microvolts": 1e-6,
}

_CANONICAL_UNIT: dict[str, str] = {
    "v": "V",
    "volt": "V",
    "volts": "V",
    "mv": "mV",
    "millivolt": "mV",
    "millivolts": "mV",
    "uv": "uV",
    "µv": "uV",
    "microvolt": "uV",
    "microvolts": "uV",
}


@dataclass(frozen=True)
class UnitConversionResult:
    data: np.ndarray
    source_unit: str
    target_unit: str
    scale_factor: float
    converted: bool


def convert_units(
    data: np.ndarray,
    source_unit: Field[str],
    target_unit: str,
) -> UnitConversionResult:
    """Convert ``data`` from a known/declared ``source_unit`` to ``target_unit``.

    Raises ``UnitConversionError`` if ``source_unit`` is unknown/missing or
    either unit is unsupported. Never guesses units from amplitude.
    """
    if source_unit.state not in {FieldState.KNOWN, FieldState.DECLARED} or not source_unit.value:
        raise UnitConversionError(
            f"Cannot convert units: source unit state is '{source_unit.state.value}'",
            context={"state": source_unit.state.value},
        )

    src_key = source_unit.value.strip().lower()
    tgt_key = target_unit.strip().lower()
    if src_key not in _TO_VOLTS:
        raise UnitConversionError(f"Unsupported source unit: {source_unit.value!r}")
    if tgt_key not in _TO_VOLTS:
        raise UnitConversionError(f"Unsupported target unit: {target_unit!r}")

    src_canon = _CANONICAL_UNIT[src_key]
    tgt_canon = _CANONICAL_UNIT[tgt_key]
    if src_canon == tgt_canon:
        return UnitConversionResult(
            data=data,
            source_unit=src_canon,
            target_unit=tgt_canon,
            scale_factor=1.0,
            converted=False,
        )

    factor = _TO_VOLTS[src_key] / _TO_VOLTS[tgt_key]
    out = np.asarray(data, dtype=np.float64) * factor
    return UnitConversionResult(
        data=out,
        source_unit=src_canon,
        target_unit=tgt_canon,
        scale_factor=factor,
        converted=True,
    )
