"""Phase 3 unit tests for semantic adapters and security/pickle rejection."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import RepresentationType
from emolab.ingest import (
    AdapterNotFoundError,
    AdapterRegistry,
    MappingValidationError,
    SemanticMapping,
    UnsafeDatasetError,
    create_default_adapter_registry,
    create_default_reader_registry,
)


def test_unsafe_pickle_object_array_rejected(tmp_path):
    obj_p = tmp_path / "unsafe.npy"
    np.save(obj_p, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
    reg = create_default_reader_registry()
    reader, _ = reg.select_for_file(obj_p)
    with pytest.raises(UnsafeDatasetError):
        reader.read(obj_p)


def test_adapter_registry_and_unknown_label_rejection(tmp_path):
    csv_p = tmp_path / "feats.csv"
    csv_p.write_text("subject,trial,f1,f2,emotion\nS1,T1,1.0,2.0,happy\nS1,T2,1.5,2.5,surprise\n", encoding="utf-8")

    r_reg = create_default_reader_registry()
    reader, _ = r_reg.select_for_file(csv_p)
    payload = reader.read(csv_p)

    a_reg = create_default_adapter_registry()
    adapter = a_reg.select(payload)
    prop = adapter.inspect_mapping(payload)
    assert prop.requires_confirmation is True

    # Unknown label "surprise" must fail MappingValidationError
    bad_map = SemanticMapping(
        subject_field="subject",
        trial_field="trial",
        label_field="emotion",
        label_mapping={"happy": 0},
        class_names=("happy",),
    )
    with pytest.raises(MappingValidationError):
        adapter.adapt(payload, bad_map)

    # Valid mapping succeeds and preserves original labels
    good_map = SemanticMapping(
        subject_field="subject",
        trial_field="trial",
        label_field="emotion",
        label_mapping={"happy": 0, "surprise": 1},
        class_names=("happy", "surprise"),
    )
    ds = adapter.adapt(payload, good_map)
    assert ds.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES
    assert ds.data.shape == (2, 2)
    assert ds.label_spec is not None and ds.label_spec.class_names == ("happy", "surprise")

    with pytest.raises(AdapterNotFoundError):
        AdapterRegistry().select(payload)
