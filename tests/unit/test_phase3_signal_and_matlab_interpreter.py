"""Phase 3 tests: MATLAB/HDF5 structural interpreter, axis handling, and variable-length trials."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from emolab.contracts import Field, RepresentationType
from emolab.ingest import (
    DatasetProfileConfig,
    InterpretationError,
    InterpreterLimits,
    MalformedDatasetError,
    MatInterpreter,
    SignalValidationStatus,
    UniversalDatasetInterpreter,
    discover_dataset,
    discover_dynamic_trial_fields,
    extract_trials_from_container,
    interpret_axes,
    validate_signal_structure,
)
from emolab.tracking import full_sha256_file


def test_mat_v5_nested_struct_cells_and_dynamic_trials(tmp_path: Path):
    t1 = np.arange(20, dtype=np.float64).reshape(2, 10)
    t2 = np.arange(30, dtype=np.float64).reshape(2, 15)
    t10 = np.arange(24, dtype=np.float64).reshape(2, 12)
    cell_trials = np.empty((1, 2), dtype=object)
    cell_trials[0, 0] = t1
    cell_trials[0, 1] = t2

    mat_p = tmp_path / "nested_v5.mat"
    savemat(
        mat_p,
        {
            "DREAMER_like": {
                "EEG": {
                    "stimuli": cell_trials,
                    "dyn": {"trial10": t10, "trial2": t2, "trial1": t1},
                    "labels": np.array(["sad  ", "happy"]),
                }
            }
        },
    )
    before_sha = full_sha256_file(mat_p)

    interp = MatInterpreter()
    stim = interp.resolve_path(mat_p, "DREAMER_like.EEG.stimuli")
    assert isinstance(stim, list) and len(stim) == 2
    assert np.array_equal(stim[0], t1)
    assert np.array_equal(stim[1], t2)

    dyn = interp.resolve_path(mat_p, "DREAMER_like.EEG.dyn")
    assert discover_dynamic_trial_fields(list(dyn.keys())) == ("trial1", "trial2", "trial10")

    lbls = interp.resolve_path(mat_p, "DREAMER_like.EEG.labels")
    assert lbls == ["sad", "happy"]

    with pytest.raises(InterpretationError, match="Missing MATLAB|not found in struct wrapper"):
        interp.resolve_path(mat_p, "DREAMER_like.EEG.missing_field")

    # Source file untouched
    assert full_sha256_file(mat_p) == before_sha


def test_hdf5_mat73_references_null_and_limits(tmp_path: Path):
    h5_p = tmp_path / "v73_refs.h5"
    t0 = np.ones((3, 10), dtype=np.float64) * 1.5
    t1 = np.ones((3, 17), dtype=np.float64) * 2.5

    with h5py.File(h5_p, "w") as hf:
        refs_grp = hf.create_group("refs")
        d0 = refs_grp.create_dataset("t0", data=t0)
        d1 = refs_grp.create_dataset("t1", data=t1)
        eeg = hf.create_group("EEG")
        ref_ds = eeg.create_dataset("stimuli", (2,), dtype=h5py.ref_dtype)
        ref_ds[0] = d0.ref
        ref_ds[1] = d1.ref
        eeg.create_dataset("null_ref", (1,), dtype=h5py.ref_dtype)
        # null_ds[0] left as null reference

    interp = MatInterpreter()
    trials = interp.resolve_path(h5_p, "EEG.stimuli")
    assert len(trials) == 2
    assert np.array_equal(trials[0], t0)
    assert np.array_equal(trials[1], t1)

    with pytest.raises(InterpretationError, match="Null HDF5 object reference"):
        interp.resolve_path(h5_p, "EEG.null_ref")

    # Resource limits enforced
    with pytest.raises(InterpretationError, match="max_references|max_nodes"):
        interp.resolve_path(h5_p, "EEG.stimuli", limits=InterpreterLimits(max_references=1))
    with pytest.raises(InterpretationError, match="max_depth"):
        interp.resolve_path(h5_p, "EEG.stimuli", limits=InterpreterLimits(max_depth=1))

    # Missing file raises MalformedDatasetError
    with pytest.raises(MalformedDatasetError):
        interp.resolve_path(tmp_path / "missing.h5", "EEG.stimuli")


def test_axis_interpretation_and_ambiguity_rejection():
    arr_tc = np.arange(12, dtype=np.float64).reshape(4, 3)  # (time, channels)
    out_2d, rec_2d = interpret_axes(arr_tc, ("time", "channels"))
    assert out_2d.shape == (3, 4)
    assert rec_2d.permutation == (1, 0)
    assert np.array_equal(out_2d, arr_tc.T)

    arr_3d = np.arange(24, dtype=np.float64).reshape(2, 4, 3)  # (trials, time, channels)
    out_3d, rec_3d = interpret_axes(arr_3d, ("trials", "time", "channels"))
    assert out_3d.shape == (2, 3, 4)
    assert rec_3d.permutation == (0, 2, 1)

    # Ambiguous (no axes declared) rejected
    with pytest.raises(InterpretationError, match="Ambiguous signal orientation"):
        interpret_axes(arr_tc, None)

    # Dimension mismatch rejected
    with pytest.raises(InterpretationError, match="Axis count mismatch"):
        interpret_axes(arr_tc, ("trials", "channels", "time"))


def test_variable_length_trials_and_universal_interpreter(tmp_path: Path):
    t1 = np.ones((2, 10), dtype=np.float64)
    t2 = np.ones((2, 19), dtype=np.float64) * 2.0
    cells = np.empty((1, 2), dtype=object)
    cells[0, 0] = t1
    cells[0, 1] = t2

    mat_p = tmp_path / "varlen.mat"
    savemat(mat_p, {"EEG": {"trials": cells}})

    prof = DatasetProfileConfig.model_validate({
        "schema_version": "1.0.0",
        "draft": False,
        "confirmed_by_user": True,
        "signals": {"nested_field_path": "EEG.trials"},
        "structure": {"representation": "epoched_eeg"},
        "axes": {"order": ("channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
    })
    disc = discover_dataset(mat_p)
    res = UniversalDatasetInterpreter().interpret(disc, profile=prof)
    tc = res.metadata["trial_collections"]["varlen.mat"]
    assert tc.has_variable_lengths is True
    assert tc.sample_lengths == (10, 19)
    assert tc.trials[0].to_canonical_dataset().data.shape == (2, 10)
    assert tc.trials[1].to_canonical_dataset().data.shape == (2, 19)

    # Inconsistent channel count across trials fails validation
    bad_tc = extract_trials_from_container(
        [np.ones((2, 10)), np.ones((3, 10))],
        source_path=str(mat_p),
        source_field="EEG.trials",
        declared_axes=("channels", "time"),
    )
    assert bad_tc.validate().status == SignalValidationStatus.INVALID

    # Signal validation distinguishes valid vs invalid
    rep_valid = validate_signal_structure(
        np.ones((2, 16)),
        expected_representation=RepresentationType.CONTINUOUS_EEG,
        sampling_frequency=Field.known(128.0),
        units=Field.known("uV"),
    )
    assert rep_valid.status == SignalValidationStatus.VALID
