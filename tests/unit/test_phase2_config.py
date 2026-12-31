"""Phase 2 unit tests for emolab.config."""

from __future__ import annotations

import pytest

from emolab.config import ConfigError, EmolabConfig, load_config, serialize_config
from emolab.contracts import RepresentationType


def test_load_config_yaml_and_cli_override_precedence(tmp_path):
    yml = tmp_path / "run.yaml"
    yml.write_text(
        "dataset:\n  dataset_id: deap_synth\n  representation: continuous_eeg\n"
        "signal:\n  sfreq_hz: 128.0\n  powerline_hz: 50.0\n"
        "evaluation:\n  seed: 7\n  n_splits: 5\n",
        encoding="utf-8",
    )
    cfg = load_config(yml, overrides={"evaluation": {"seed": 99}})
    assert isinstance(cfg, EmolabConfig)
    assert cfg.dataset.dataset_id == "deap_synth"
    assert cfg.signal.sfreq_hz == 128.0
    assert cfg.evaluation.seed == 99  # CLI override wins over YAML
    assert cfg.evaluation.n_splits == 5  # YAML preserved


def test_config_rejects_invalid_and_contradictory_settings(tmp_path):
    # Unknown key rejected
    bad_yml = tmp_path / "bad.yaml"
    bad_yml.write_text("unknown_top_key: 123\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_yml)

    # Nyquist violation rejected
    with pytest.raises(ConfigError):
        load_config(overrides={
            "signal": {"sfreq_hz": 100.0},
            "preprocessing": {"band_hz": [1.0, 50.0]},
        })

    # Pre-extracted features + force_raw rejected
    with pytest.raises(ConfigError):
        load_config(overrides={
            "dataset": {"representation": RepresentationType.PRE_EXTRACTED_FEATURES.value},
            "preprocessing": {"policy": "force_raw"},
        })

    # Label mapping out of range rejected
    with pytest.raises(ConfigError):
        load_config(overrides={
            "labels": {"class_names": ["neg", "pos"], "mapping": {"a": 5}},
        })


def test_config_serialization_deterministic_and_secret_free():
    cfg1 = load_config(overrides={"model": {"params": {"C": 1.0, "api_key": "SHOULD_NOT_APPEAR"}}})
    cfg2 = load_config(overrides={"model": {"params": {"C": 1.0}}})
    s1 = serialize_config(cfg1)
    s2 = serialize_config(cfg2)
    assert "api_key" not in s1["model"]["params"]
    assert s1 == s2
