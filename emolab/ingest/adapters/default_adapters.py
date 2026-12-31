"""Default semantic adapters for container EEG, tabular features, and array EEG."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from emolab.config import EmolabConfig
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    LabelSpec,
    PreprocessingState,
    RepresentationType,
    SampleRef,
    TaskType,
)

from ..exceptions import MappingValidationError
from ..payload import RawPayload
from .base import AdapterRegistry, BaseDatasetAdapter, MappingProposal, SemanticMapping


class ContainerEEGAdapter(BaseDatasetAdapter):
    """Adapts EDF/EDF+/BDF/BDF+/FIF/SET ``RawPayload`` into ``EEGDataset``."""

    adapter_id = "container_eeg"

    def can_adapt(self, payload: RawPayload) -> bool:
        return payload.physical_format in {"EDF", "EDF+", "BDF", "BDF+", "FIF", "SET"}

    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        return MappingProposal(
            adapter_id=self.adapter_id,
            proposed_representation="continuous_eeg",
            field_mappings={"sampling_frequency": "container_header", "channels": "container_header"},
            unresolved_fields=("labels",) if not payload.annotations else (),
            requires_confirmation=not bool(payload.annotations),
        )

    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        if payload.data is None:
            raise MappingValidationError("RawPayload.data is None; call reader.read() before adapt()")

        ch_names = payload.channel_labels.value or ()
        ch_units = payload.channel_units.value or ()
        channels = tuple(
            ChannelMeta(
                index=i,
                original_label=lab,
                channel_type="eeg",
                unit=Field.known(ch_units[i], source="container_header") if i < len(ch_units) else Field.unknown(),
            )
            for i, lab in enumerate(ch_names)
        )
        sfreq = (
            Field.declared(mapping.sampling_frequency_hz, source="mapping")
            if mapping.sampling_frequency_hz is not None
            else payload.sampling_frequency
        )
        ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(payload.source_path).stem
        ver = payload.checksum_sha256[:16] if payload.checksum_sha256 else "unhashed"

        # Optional supervised labels from annotations or sidecar JSON/CSV
        labels_arr = None
        label_spec = None
        samples: list[SampleRef] = []
        matched: list[dict[str, object]] = []
        sidecar: dict[str, object] = {}
        if mapping.sidecar_path:
            sp = Path(mapping.sidecar_path)
            if not sp.exists():
                raise MappingValidationError(f"Sidecar file not found: {sp}")
            import json as _json
            sidecar = _json.loads(sp.read_text(encoding="utf-8"))
        elif payload.source_path:
            auto_sc = Path(payload.source_path).with_suffix(".json")
            if auto_sc.exists():
                import json as _json
                sidecar = _json.loads(auto_sc.read_text(encoding="utf-8"))

        if "label" in sidecar or "labels" in sidecar:
            raw_lbl = sidecar.get("labels", sidecar.get("label"))
            if isinstance(raw_lbl, list):
                raw_vals = raw_lbl
            else:
                raw_vals = [raw_lbl]
            if mapping.label_mapping:
                unknown = sorted({str(v) for v in raw_vals if str(v) not in mapping.label_mapping})
                if unknown:
                    raise MappingValidationError(f"Unmapped sidecar label values: {unknown}")
                labels_arr = np.array([mapping.label_mapping[str(v)] for v in raw_vals], dtype=np.int64)
                c_names = mapping.class_names or tuple(sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k]))
                label_spec = LabelSpec(
                    target_name=mapping.label_field or "emotion",
                    task_type=TaskType.BINARY_CLASSIFICATION if len(c_names) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
                    original_values=tuple(sorted({str(v) for v in raw_vals})),
                    canonical_mapping=mapping.label_mapping,
                    class_names=c_names,
                    class_ids=tuple(range(len(c_names))),
                    label_source="sidecar",
                )
            else:
                labels_arr = np.asarray(raw_vals)
        elif payload.annotations and mapping.label_mapping:
            norm_anns = []
            for ann in payload.annotations:
                if isinstance(ann, dict):
                    norm_anns.append({
                        "onset_sec": float(ann.get("onset_sec", ann.get("onset", 0.0))),
                        "duration_sec": float(ann.get("duration_sec", ann.get("duration", 0.0))),
                        "description": str(ann.get("description", "")).strip(),
                    })
                elif isinstance(ann, (tuple, list)) and len(ann) >= 3:
                    norm_anns.append({
                        "onset_sec": float(ann[0]),
                        "duration_sec": float(ann[1]),
                        "description": str(ann[2]).strip(),
                    })
            matched = [a for a in norm_anns if a["description"] in mapping.label_mapping]
            if matched:
                n_samp = payload.data.shape[1]
                sf = float(sfreq.value) if sfreq.value else None
                for a in matched:
                    onset = a["onset_sec"]
                    if onset < 0 or (sf is not None and onset * sf > n_samp):
                        raise MappingValidationError(f"Event onset {onset}s out of signal bounds [0, {n_samp / sf if sf else '?'}s]")
                raw_vals = [a["description"] for a in matched]
                c_names = mapping.class_names or tuple(sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k]))
                label_spec = LabelSpec(
                    target_name=mapping.label_field or "event_label",
                    task_type=TaskType.BINARY_CLASSIFICATION if len(c_names) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
                    original_values=tuple(sorted(set(raw_vals))),
                    canonical_mapping=mapping.label_mapping,
                    class_names=c_names,
                    class_ids=tuple(range(len(c_names))),
                    label_source="container_annotations",
                )
                if len(matched) == 1:
                    labels_arr = np.array([mapping.label_mapping[raw_vals[0]]], dtype=np.int64)

        if "subject_id" in sidecar:
            subj_val = str(sidecar["subject_id"])
            samples = [
                SampleRef(
                    sample_id=f"{ds_id}_rec0",
                    subject_id=Field.known(subj_val, source="sidecar"),
                    session_id=Field.known(str(sidecar.get("session_id", "ses1")), source="sidecar") if "session_id" in sidecar else Field.missing("no session_id"),
                    trial_id=Field.known(str(sidecar.get("trial_id", "t0")), source="sidecar") if "trial_id" in sidecar else Field.missing("no trial_id"),
                )
            ]

        has_event_supervision = bool(payload.annotations and mapping.label_mapping and label_spec is not None)
        if mapping.require_labels and labels_arr is None and not has_event_supervision:
            raise MappingValidationError(
                f"Supervised ingestion of {Path(payload.source_path).name} requires usable labels, "
                "mapped container annotations, or a label sidecar"
            )

        meta_dict: dict[str, object] = {"annotations": payload.annotations, "raw_metadata": payload.raw_metadata}
        if has_event_supervision:
            meta_dict["event_annotations"] = matched
            meta_dict["label_mapping_resolved"] = dict(mapping.label_mapping)

        return EEGDataset(
            identity=DatasetIdentity(dataset_id=ds_id, dataset_version=ver, logical_name=Path(payload.source_path).name),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=payload.data,
            axes=("channels", "time"),
            sampling_frequency=sfreq,
            units=Field.declared(mapping.units, source="mapping") if mapping.units else (
                Field.known(ch_units[0], source="container_header") if ch_units else Field.unknown()
            ),
            channels=channels,
            samples=tuple(samples),
            labels=labels_arr,
            label_spec=label_spec,
            preprocessing_state=PreprocessingState(original_sfreq=sfreq, current_sfreq=sfreq),
            provenance=payload.provenance,
            metadata=meta_dict,
        )


def _extract_csv_identity(df: pd.DataFrame, idx: int, col_name: Optional[str], missing_reason: str) -> Field[str]:
    if not col_name or col_name not in df.columns:
        return Field.missing(missing_reason)
    val = df.iloc[idx][col_name]
    if pd.isna(val):
        return Field.missing(f"{col_name} is null/NaN")
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "na"}:
        return Field.missing(f"{col_name} is empty/missing")
    return Field.known(s, source="csv")


class TabularFeatureAdapter(BaseDatasetAdapter):
    """Adapts CSV/TSV tabular ``RawPayload`` into ``PRE_EXTRACTED_FEATURES`` ``EEGDataset``."""

    adapter_id = "tabular_features"

    def can_adapt(self, payload: RawPayload) -> bool:
        return payload.physical_format == "CSV" and payload.tabular_data is not None

    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        num_cols = payload.raw_metadata.get("numeric_columns", ())
        return MappingProposal(
            adapter_id=self.adapter_id,
            proposed_representation="pre_extracted_features",
            field_mappings={},
            unresolved_fields=("feature_columns", "label_field") if not num_cols else ("label_field",),
            requires_confirmation=True,
        )

    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        df = payload.tabular_data
        if df is None:
            raise MappingValidationError("CSV RawPayload has no tabular_data")

        feat_cols = list(mapping.feature_columns)
        exclude = {
            c
            for c in (
                mapping.subject_field,
                mapping.session_field,
                mapping.trial_field,
                mapping.stimulus_field,
                mapping.group_field,
                mapping.label_field,
            )
            if c
        }
        if feat_cols:
            # Case 1: Explicit feature_columns
            if mapping.label_field and mapping.label_field in feat_cols:
                raise MappingValidationError(
                    f"label_field {mapping.label_field!r} cannot be included in feature_columns"
                )
        elif mapping.label_field:
            # Case 2: Explicit label_field
            feat_cols = [c for c in payload.raw_metadata.get("numeric_columns", ()) if c not in exclude]
        elif (
            config is not None
            and config.dataset.representation == RepresentationType.PRE_EXTRACTED_FEATURES
            and not mapping.require_labels
        ):
            # Case 3: Label-less pre-extracted features explicitly declared
            feat_cols = [c for c in payload.raw_metadata.get("numeric_columns", ()) if c not in exclude]
        else:
            # Case 4: Ambiguous mapping
            raise MappingValidationError(
                "Ambiguous CSV feature mapping: specify explicit feature_columns or label_field"
            )
        if not feat_cols:
            raise MappingValidationError("No feature_columns specified or discovered in CSV")

        missing_cols = [c for c in feat_cols if c not in df.columns]
        if missing_cols:
            raise MappingValidationError(f"feature_columns not found in CSV: {missing_cols}")

        X = df[feat_cols].to_numpy(dtype=np.float64)

        labels_arr = None
        label_spec = None
        if mapping.label_field:
            if mapping.label_field not in df.columns:
                raise MappingValidationError(f"label_field {mapping.label_field!r} not found in CSV")
            raw_vals = df[mapping.label_field].tolist()
            if mapping.label_mapping:
                unknown = sorted({str(v) for v in raw_vals if str(v) not in mapping.label_mapping})
                if unknown:
                    raise MappingValidationError(f"Unmapped label values in {mapping.label_field!r}: {unknown}")
                labels_arr = np.array([mapping.label_mapping[str(v)] for v in raw_vals], dtype=np.int64)
                c_names = mapping.class_names or tuple(sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k]))
                c_ids = tuple(range(len(c_names)))
                label_spec = LabelSpec(
                    target_name=mapping.label_field,
                    task_type=TaskType.BINARY_CLASSIFICATION if len(c_names) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
                    original_values=tuple(sorted({str(v) for v in raw_vals})),
                    canonical_mapping=mapping.label_mapping,
                    class_names=c_names,
                    class_ids=c_ids,
                    label_source=mapping.label_field,
                )
            else:
                labels_arr = df[mapping.label_field].to_numpy()

        samples = []
        for idx in range(len(df)):
            subj = _extract_csv_identity(df, idx, mapping.subject_field, "no subject_field")
            sess = _extract_csv_identity(df, idx, mapping.session_field, "no session_field")
            trial = _extract_csv_identity(df, idx, mapping.trial_field, "no trial_field")
            stim = (
                _extract_csv_identity(df, idx, mapping.stimulus_field, "no stimulus_field")
                if mapping.stimulus_field
                else Field.not_applicable("stimulus_id not supplied")
            )
            grp = (
                _extract_csv_identity(df, idx, mapping.group_field, "no group_field")
                if mapping.group_field
                else Field.not_applicable("group_id not supplied")
            )
            samples.append(
                SampleRef(
                    sample_id=f"row_{idx}",
                    subject_id=subj,
                    session_id=sess,
                    trial_id=trial,
                    stimulus_id=stim,
                    group_id=grp,
                )
            )

        ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(payload.source_path).stem
        ver = payload.checksum_sha256[:16] if payload.checksum_sha256 else "unhashed"

        return EEGDataset(
            identity=DatasetIdentity(dataset_id=ds_id, dataset_version=ver, logical_name=Path(payload.source_path).name),
            representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
            data=X,
            axes=("samples", "features"),
            sampling_frequency=Field.not_applicable("pre_extracted_features"),
            feature_names=tuple(feat_cols),
            samples=tuple(samples),
            labels=labels_arr,
            label_spec=label_spec,
            provenance=payload.provenance,
        )


class ArrayEEGAdapter(BaseDatasetAdapter):
    """Adapts NPY/NPZ/MAT/HDF5 array ``RawPayload`` with explicit declarations."""

    adapter_id = "array_eeg"

    def can_adapt(self, payload: RawPayload) -> bool:
        return payload.physical_format in {"NPY", "NPZ", "MAT", "HDF5"}

    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        return MappingProposal(
            adapter_id=self.adapter_id,
            proposed_representation=None,
            unresolved_fields=("representation", "sampling_frequency_hz", "channel_labels"),
            requires_confirmation=True,
            notes=("Array container requires explicit representation and metadata declaration.",),
        )

    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        arr = payload.data
        if arr is None and mapping.array_key:
            arr = payload.named_arrays.get(mapping.array_key)
        if arr is None and not mapping.array_key:
            candidates_3d = [
                k for k, v in payload.named_arrays.items()
                if isinstance(v, np.ndarray) and v.ndim == 3 and np.issubdtype(v.dtype, np.number)
            ]
            if len(candidates_3d) == 1:
                arr = payload.named_arrays[candidates_3d[0]]
            elif len(candidates_3d) > 1:
                raise MappingValidationError(
                    f"Ambiguous array container: multiple 3-D signal candidates {sorted(candidates_3d)} "
                    f"(available keys={sorted(payload.named_arrays.keys())}); set dataset.array_key"
                )
            elif len(payload.named_arrays) == 1:
                arr = next(iter(payload.named_arrays.values()))
        if arr is None:
            raise MappingValidationError(
                f"ArrayEEGAdapter requires payload.data or mapping.array_key "
                f"(available keys={sorted(payload.named_arrays.keys())})"
            )

        rep = config.dataset.representation if config and config.dataset.representation else None
        if rep is None:
            if arr.ndim == 3:
                rep = RepresentationType.EPOCHED_EEG
            else:
                raise MappingValidationError("2D array requires explicit dataset.representation in config")

        # Load optional JSON sidecar
        sidecar: dict[str, object] = {}
        if mapping.sidecar_path:
            sp = Path(mapping.sidecar_path)
            if not sp.exists():
                raise MappingValidationError(f"Sidecar file not found: {sp}")
            import json as _json
            sidecar = _json.loads(sp.read_text(encoding="utf-8"))
        elif payload.source_path:
            auto_sc = Path(payload.source_path).with_suffix(".json")
            if auto_sc.exists():
                import json as _json
                sidecar = _json.loads(auto_sc.read_text(encoding="utf-8"))

        sfreq_val = mapping.sampling_frequency_hz or sidecar.get("sampling_frequency_hz")
        if sfreq_val is None and rep != RepresentationType.PRE_EXTRACTED_FEATURES:
            raise MappingValidationError("sampling_frequency_hz must be explicitly declared for array EEG")

        sfreq = Field.declared(float(sfreq_val), source="mapping") if sfreq_val else Field.not_applicable()
        axes = ("trials", "channels", "time") if rep == RepresentationType.EPOCHED_EEG else (
            ("channels", "time") if rep == RepresentationType.CONTINUOUS_EEG else ("samples", "features")
        )
        ch_labs = mapping.channel_labels or tuple(sidecar.get("channel_labels", ()))
        channels = tuple(ChannelMeta(index=i, original_label=str(lab)) for i, lab in enumerate(ch_labs)) if rep != RepresentationType.PRE_EXTRACTED_FEATURES else ()

        n_obs = 1 if rep == RepresentationType.CONTINUOUS_EEG else int(arr.shape[0])

        def _resolve_seq(key_name: Optional[str], sidecar_key: str) -> Optional[list[object]]:
            if key_name:
                if key_name in payload.named_arrays:
                    seq = np.asarray(payload.named_arrays[key_name]).reshape(-1).tolist()
                    return seq
                if key_name in sidecar:
                    val = sidecar[key_name]
                    return val if isinstance(val, list) else [val]
                raise MappingValidationError(f"Configured array/sidecar key {key_name!r} not found")
            if sidecar_key in sidecar:
                val = sidecar[sidecar_key]
                return val if isinstance(val, list) else [val]
            return None

        # Labels
        labels_arr = None
        label_spec = None
        raw_lbls = _resolve_seq(mapping.label_key, "labels")
        if raw_lbls is not None:
            if len(raw_lbls) != n_obs:
                raise MappingValidationError(
                    f"Label count ({len(raw_lbls)}) does not match observation count ({n_obs})"
                )
            if mapping.label_mapping:
                unknown = sorted({str(v) for v in raw_lbls if str(v) not in mapping.label_mapping})
                if unknown:
                    raise MappingValidationError(f"Unmapped label values: {unknown}")
                labels_arr = np.array([mapping.label_mapping[str(v)] for v in raw_lbls], dtype=np.int64)
                c_names = mapping.class_names or tuple(sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k]))
                label_spec = LabelSpec(
                    target_name=mapping.label_field or mapping.label_key or "emotion",
                    task_type=TaskType.BINARY_CLASSIFICATION if len(c_names) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
                    original_values=tuple(sorted({str(v) for v in raw_lbls})),
                    canonical_mapping=mapping.label_mapping,
                    class_names=c_names,
                    class_ids=tuple(range(len(c_names))),
                    label_source=mapping.label_key or "sidecar",
                )
            else:
                labels_arr = np.asarray(raw_lbls)
                uniq = sorted({int(v) for v in labels_arr.tolist()}) if np.issubdtype(labels_arr.dtype, np.integer) else []
                if uniq:
                    c_names = mapping.class_names or tuple(f"class_{c}" for c in uniq)
                    label_spec = LabelSpec(
                        target_name=mapping.label_field or mapping.label_key or "emotion",
                        task_type=TaskType.BINARY_CLASSIFICATION if len(uniq) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
                        class_names=c_names,
                        class_ids=tuple(uniq),
                        label_source=mapping.label_key or "sidecar",
                    )

        if mapping.require_labels and labels_arr is None:
            raise MappingValidationError(
                f"Supervised ingestion of {Path(payload.source_path).name} requires labels via label_key or sidecar"
            )

        # SampleRef identities
        subj_seq = _resolve_seq(mapping.subject_key, "subject_ids")
        sess_seq = _resolve_seq(mapping.session_key, "session_ids")
        trial_seq = _resolve_seq(mapping.trial_key, "trial_ids")
        stim_seq = _resolve_seq(mapping.stimulus_key, "stimulus_ids")
        grp_seq = _resolve_seq(mapping.group_key, "group_ids")

        for name, seq in [("subject", subj_seq), ("session", sess_seq), ("trial", trial_seq), ("stimulus", stim_seq), ("group", grp_seq)]:
            if seq is not None and len(seq) != n_obs:
                raise MappingValidationError(f"{name} identity length ({len(seq)}) != n_obs ({n_obs})")

        samples: tuple[SampleRef, ...] = ()
        if any(s is not None for s in (subj_seq, sess_seq, trial_seq, stim_seq, grp_seq)) or labels_arr is not None:
            s_list: list[SampleRef] = []
            for idx in range(n_obs):
                subj_f = Field.known(str(subj_seq[idx]), source="array") if subj_seq is not None and subj_seq[idx] is not None else Field.missing("no subject_id")
                sess_f = Field.known(str(sess_seq[idx]), source="array") if sess_seq is not None and sess_seq[idx] is not None else Field.missing("no session_id")
                trial_f = Field.known(str(trial_seq[idx]), source="array") if trial_seq is not None and trial_seq[idx] is not None else Field.known(f"t_{idx}", source="array")
                stim_f = Field.known(str(stim_seq[idx]), source="array") if stim_seq is not None and stim_seq[idx] is not None else Field.not_applicable("stimulus_id not supplied")
                grp_f = Field.known(str(grp_seq[idx]), source="array") if grp_seq is not None and grp_seq[idx] is not None else Field.not_applicable("group_id not supplied")
                s_list.append(SampleRef(
                    sample_id=f"arr_{idx}",
                    subject_id=subj_f,
                    session_id=sess_f,
                    trial_id=trial_f,
                    stimulus_id=stim_f,
                    group_id=grp_f,
                ))
            samples = tuple(s_list)

        ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(payload.source_path).stem
        ver = payload.checksum_sha256[:16] if payload.checksum_sha256 else "unhashed"

        return EEGDataset(
            identity=DatasetIdentity(dataset_id=ds_id, dataset_version=ver, logical_name=Path(payload.source_path).name),
            representation_type=rep,
            data=arr,
            axes=axes,
            sampling_frequency=sfreq,
            units=Field.declared(mapping.units or sidecar.get("units"), source="mapping") if (mapping.units or sidecar.get("units")) else Field.unknown(),
            channels=channels,
            samples=samples,
            labels=labels_arr,
            label_spec=label_spec,
            preprocessing_state=PreprocessingState(original_sfreq=sfreq, current_sfreq=sfreq) if rep != RepresentationType.PRE_EXTRACTED_FEATURES else PreprocessingState(),
            provenance=payload.provenance,
        )


def create_default_adapter_registry() -> AdapterRegistry:
    reg = AdapterRegistry()
    reg.register(ContainerEEGAdapter())
    reg.register(TabularFeatureAdapter())
    reg.register(ArrayEEGAdapter())
    return reg
