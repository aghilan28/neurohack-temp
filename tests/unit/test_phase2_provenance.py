"""Phase 2 unit tests for emolab.tracking minimum provenance interfaces."""

from __future__ import annotations

from emolab.config import load_config
from emolab.tracking import (
    artifact_ref,
    build_provenance_record,
    config_fingerprint,
    dataset_fingerprint,
    full_sha256_bytes,
    full_sha256_file,
    short_id,
)


def test_provenance_full_sha256_vs_short_id(tmp_path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"neurohack-2027")
    file_hash = full_sha256_file(f)
    bytes_hash = full_sha256_bytes(b"neurohack-2027")
    assert file_hash == bytes_hash
    assert len(file_hash) == 64

    sid = short_id("ds", {"name": "synth"})
    assert sid.startswith("ds+")
    assert len(sid.split("+")[1]) == 16  # explicitly 16-char shortened ID, not 64-char SHA-256
    assert artifact_ref("art", {"k": 1}) == short_id("art", {"k": 1})


def test_config_and_dataset_fingerprints_deterministic():
    c1 = load_config(overrides={"evaluation": {"seed": 42}})
    c2 = load_config(overrides={"evaluation": {"seed": 42}})
    c3 = load_config(overrides={"evaluation": {"seed": 43}})
    fp1 = config_fingerprint(c1)
    fp2 = config_fingerprint(c2)
    fp3 = config_fingerprint(c3)
    assert len(fp1) == 64
    assert fp1 == fp2
    assert fp1 != fp3
    assert dataset_fingerprint({"id": "a"}) != dataset_fingerprint({"id": "b"})


def test_build_provenance_record_parent_child(tmp_path):
    f = tmp_path / "raw.bin"
    f.write_bytes(b"abc")
    parent = build_provenance_record(
        source_id="src_01",
        component="emolab.ingest",
        source_path=str(f),
        source_sha256=full_sha256_file(f),
        dataset_id="ds_01",
        output_id=short_id("ds", {"id": "ds_01"}),
    )
    child = build_provenance_record(
        source_id="src_01",
        component="emolab.prep",
        dataset_id="ds_01",
        parent_artifact_id=parent.output_id,
        transformation_history=("bandpass",),
    )
    assert child.parent_artifact_id == parent.output_id
    assert len(parent.source_sha256 or "") == 64
