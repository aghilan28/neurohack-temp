"""Work Package B6: Functional verification of foundation.provenance."""

from __future__ import annotations

import numpy as np
import pytest

from foundation.provenance.provenance import (
    canonical_json,
    content_id,
    full_sha256,
    hash_array,
    hash_obj,
    read_json,
    sha256_of_file,
    write_json,
)


def test_provenance_deterministic_hashing():
    h1 = hash_obj({"a": 1, "b": [2, 3], "nested": {"x": 10, "y": 20}})
    h2 = hash_obj({"nested": {"y": 20, "x": 10}, "b": [2, 3], "a": 1})
    assert h1 == h2
    assert len(h1) == 16  # 16-char hex prefix per _DIGEST_CHARS = 16
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'

    arr_c = np.ascontiguousarray(np.arange(12, dtype=np.float64).reshape(3, 4))
    arr_f = np.asfortranarray(arr_c)
    assert hash_array(arr_c) == hash_array(arr_f)
    assert content_id("run", {"seed": 0}) == content_id("run", {"seed": 0})


def test_provenance_json_io_and_file_hashing(tmp_path):
    target = tmp_path / "sub" / "artifact.json"
    payload = {"z": 1, "a": [1, 2, 3]}
    checksum1 = write_json(str(target), payload)
    checksum2 = sha256_of_file(str(target))
    assert checksum1 == checksum2
    assert len(checksum1) == 64
    assert checksum1 == full_sha256(target.read_bytes())
    assert read_json(str(target)) == payload


def test_provenance_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        sha256_of_file(str(tmp_path / "nonexistent.json"))
    with pytest.raises(FileNotFoundError):
        read_json(str(tmp_path / "nonexistent.json"))
