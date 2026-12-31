"""Phase 3 unit tests for ReaderRegistry and all physical file readers."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from emolab.ingest import (
    FoundationContainerReader,
    ReaderNotFoundError,
    ReaderRegistry,
    UnsupportedFormatError,
    create_default_reader_registry,
)


def test_reader_registry_duplicate_and_missing():
    reg = ReaderRegistry()
    reg.register(FoundationContainerReader())
    with pytest.raises(ValueError):
        reg.register(FoundationContainerReader())
    with pytest.raises(ReaderNotFoundError):
        reg.get("nonexistent_reader")


def test_foundation_reader_edf_fif_set(eeg_fixture_paths):
    reg = create_default_reader_registry()
    for fname in ("valid.edf", "valid_raw.fif", "valid.set"):
        reader, _ = reg.select_for_file(eeg_fixture_paths[fname])
        payload = reader.read(eeg_fixture_paths[fname])
        assert payload.parse_ok is True
        assert payload.data is not None
        assert payload.sampling_frequency.value > 0
        assert len(payload.checksum_sha256) == 64

    with pytest.raises(UnsupportedFormatError):
        reg.select_for_file(eeg_fixture_paths["unsupported.eeg"])


def test_npy_npz_csv_mat_hdf5_readers(tmp_path):
    reg = create_default_reader_registry()

    # NPY
    npy_p = tmp_path / "arr.npy"
    np.save(npy_p, np.ones((2, 10), dtype=np.float64), allow_pickle=False)
    r_npy, _ = reg.select_for_file(npy_p)
    p_npy = r_npy.read(npy_p)
    assert p_npy.data.shape == (2, 10)

    # NPZ
    npz_p = tmp_path / "arch.npz"
    np.savez(npz_p, eeg=np.zeros((3, 4, 8)), labels=np.array([0, 1, 0]))
    r_npz, _ = reg.select_for_file(npz_p)
    p_npz = r_npz.read(npz_p, options={"array_key": "eeg"})
    assert p_npz.data.shape == (3, 4, 8)
    assert "labels" in p_npz.array_inventory

    # CSV
    csv_p = tmp_path / "feats.csv"
    csv_p.write_text("subject_id,f1,f2,emotion\nS1,0.5,1.2,happy\nS2,0.1,0.8,sad\n", encoding="utf-8")
    r_csv, _ = reg.select_for_file(csv_p)
    p_csv = r_csv.read(csv_p)
    assert p_csv.column_names == ("subject_id", "f1", "f2", "emotion")

    # MAT v5
    mat_p = tmp_path / "eeg_v5.mat"
    savemat(mat_p, {"X": np.ones((2, 16), dtype=np.float64)})
    r_mat, _ = reg.select_for_file(mat_p)
    p_mat = r_mat.read(mat_p, options={"variable_key": "X"})
    assert p_mat.data.shape == (2, 16)

    # HDF5
    h5_p = tmp_path / "eeg.h5"
    with h5py.File(h5_p, "w") as hf:
        hf.create_dataset("signals/raw", data=np.zeros((4, 32), dtype=np.float32))
    r_h5, _ = reg.select_for_file(h5_p)
    p_h5_insp = r_h5.inspect(h5_p)
    assert "signals/raw" in p_h5_insp.array_inventory
    assert p_h5_insp.data is None
    p_h5 = r_h5.read(h5_p, options={"dataset_path": "signals/raw"})
    assert p_h5.data.shape == (4, 32)
