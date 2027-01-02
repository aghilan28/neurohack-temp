"""Memory-bounded per-subject streaming, caching, and fold checkpointing (Phase 2)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace as _dc_replace
import gc
import json
import os
import pickle
from pathlib import Path
import re
import tempfile
from typing import Any, Optional

import numpy as np

from emolab.cache import SubjectDiskCache, build_subject_cache_key
from emolab.config import EmolabConfig, get_logger, serialize_config
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    FieldState,
    LabelSpec,
    PreprocessingState,
    ProvenanceRecord,
    RepresentationType,
    SampleRef,
    WindowRef,
)
from emolab.eval.aggregation import aggregate_features
from emolab.features import FeatureEngine
from emolab.features.subject_normalization import SubjectNormalizer
from emolab.ingest import IngestionService, SemanticMapping
from emolab.ingest.discovery import FileRole, discover_dataset
from emolab.ingest.mapping import merge_semantic_mappings, semantic_mapping_from_config
from emolab.prep import PreprocessingEngine, PreprocessingProfile, WindowingConfig, WindowingEngine
from emolab.prep.exceptions import PolicyError
from emolab.prep.qc import QualityControlEngine
from emolab.tracking import full_sha256_file, short_id

_logger = get_logger(__name__)
_CHECKPOINT_PIPELINE_VERSION = "emolab_p2_ckpt_v1"


@dataclass(frozen=True)
class StreamedPreparationResult:
    dataset: EEGDataset
    n_windows_excluded: int
    qc_exclusion_summary: Optional[dict[str, Any]]
    is_input_collapsed: bool
    n_trials_after_aggregation: Optional[int]
    aggregation_dropped_trials: int
    cache_hits: int
    cache_misses: int
    subjects_processed: int
    applied_steps: tuple[str, ...]


def _dataset_to_cache_dict(ds: EEGDataset) -> dict[str, Any]:
    """Serialize EEGDataset to plain Python/NumPy primitives (avoids Pydantic generic Field[T] pickle error)."""
    return {
        "identity": ds.identity.model_dump(mode="python"),
        "representation_type": ds.representation_type.value,
        "data": ds.data,
        "axes": ds.axes,
        "sampling_frequency": ds.sampling_frequency.model_dump(mode="python"),
        "units": ds.units.model_dump(mode="python"),
        "channels": [c.model_dump(mode="python") for c in ds.channels],
        "feature_names": ds.feature_names,
        "samples": [s.model_dump(mode="python") for s in ds.samples],
        "windows": [w.model_dump(mode="python") for w in ds.windows],
        "labels": ds.labels,
        "label_spec": ds.label_spec.model_dump(mode="python") if ds.label_spec is not None else None,
        "preprocessing_state": ds.preprocessing_state.model_dump(mode="python"),
        "provenance": ds.provenance.model_dump(mode="python") if ds.provenance is not None else None,
        "metadata": ds.metadata,
    }


def _cache_dict_to_dataset(d: dict[str, Any]) -> EEGDataset:
    return EEGDataset(
        identity=DatasetIdentity.model_validate(d["identity"]),
        representation_type=RepresentationType(d["representation_type"]),
        data=d["data"],
        axes=tuple(d["axes"]),
        sampling_frequency=Field.model_validate(d["sampling_frequency"]),
        units=Field.model_validate(d["units"]),
        channels=tuple(ChannelMeta.model_validate(c) for c in d["channels"]),
        feature_names=tuple(d["feature_names"]),
        samples=tuple(SampleRef.model_validate(s) for s in d["samples"]),
        windows=tuple(WindowRef.model_validate(w) for w in d["windows"]),
        labels=d["labels"],
        label_spec=LabelSpec.model_validate(d["label_spec"]) if d["label_spec"] is not None else None,
        preprocessing_state=PreprocessingState.model_validate(d["preprocessing_state"]),
        provenance=ProvenanceRecord.model_validate(d["provenance"]) if d["provenance"] is not None else None,
        metadata=d.get("metadata", {}),
    )


def _composite_trial_key(sample: SampleRef) -> str:
    if sample.trial_id.state in {FieldState.KNOWN, FieldState.DECLARED} and sample.trial_id.value:
        s_part = (
            str(sample.subject_id.value)
            if sample.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and sample.subject_id.value
            else "nosubj"
        )
        sess_part = (
            str(sample.session_id.value)
            if sample.session_id.state in {FieldState.KNOWN, FieldState.DECLARED} and sample.session_id.value
            else "nosess"
        )
        return f"{s_part}::{sess_part}::{sample.trial_id.value}"
    return str(sample.sample_id)


def _subject_key_from_path(path: Path) -> str:
    m = re.search(r"(sub-[A-Za-z0-9]+)", str(path))
    return m.group(1) if m else path.stem


def _prefix_dataset_identities(ds: EEGDataset, f_idx: int, stem: str) -> EEGDataset:
    prefix = f"f{f_idx - 1}_{stem}::"
    prefixed_samples = tuple(
        SampleRef(
            sample_id=f"{prefix}{s.sample_id}",
            subject_id=s.subject_id,
            session_id=s.session_id,
            trial_id=s.trial_id,
            stimulus_id=s.stimulus_id,
            window_id=(
                Field(
                    state=s.window_id.state,
                    value=f"{prefix}{s.window_id.value}",
                    source=s.window_id.source,
                    reason=s.window_id.reason,
                )
                if s.window_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.window_id.value is not None
                else s.window_id
            ),
            group_id=s.group_id,
        )
        for s in ds.samples
    )
    prefixed_windows = tuple(
        WindowRef(
            window_id=f"{prefix}{w.window_id}",
            parent_recording_id=w.parent_recording_id,
            start_sample=w.start_sample,
            end_sample=w.end_sample,
        )
        for w in ds.windows
    )
    return _dc_replace(ds, samples=prefixed_samples, windows=prefixed_windows)


def stream_prepare_directory(
    source: str | Path,
    config: EmolabConfig,
    *,
    ingest_svc: IngestionService,
    prep_eng: PreprocessingEngine,
    feat_eng: FeatureEngine,
    req_rep: str,
    mapping: Optional[SemanticMapping] = None,
) -> Optional[StreamedPreparationResult]:
    """Stream-process multi-file continuous EEG directories with bounded RAM and split-independent caching.

    Returns ``None`` when ``source`` is a single file or non-continuous-EEG dataset so the
    caller falls back to the standard in-memory path.
    """
    src_path = Path(source)
    if not src_path.exists() or src_path.is_file():
        return None
    disc = discover_dataset(src_path)
    raw_cands = [
        f for f in disc.candidate_data_files
        if f.role in {FileRole.RAW_EEG, FileRole.PREPROCESSED_EEG}
    ]
    if len(raw_cands) <= 1:
        return None

    base_map = semantic_mapping_from_config(config)
    eff_map = merge_semantic_mappings(base_map, mapping)
    eff_adapter_id = config.dataset.adapter_id
    declared_rep = config.dataset.representation

    cache_enabled = bool(config.cache.enabled)
    disk_cache = SubjectDiskCache(config.cache.dir) if cache_enabled else None
    ser_cfg = serialize_config(config)
    prep_cfg_dict = ser_cfg.get("preprocessing", {})
    sig_cfg_dict = ser_cfg.get("signal", {})
    feat_cfg_dict = {
        k: v for k, v in ser_cfg.get("features", {}).items() if k != "subject_normalization"
    }
    lbl_cfg_dict = ser_cfg.get("labels", {})

    collapse_tabular = (
        req_rep == "tabular"
        and config.evaluation.aggregation_mode == "mean_feature"
    )
    total_files = len(raw_cands)
    eff_workers = min(int(config.evaluation.workers), os.cpu_count() or 1, total_files)

    def _process_one(f_idx: int, cand_path: str, role: Any) -> dict[str, Any]:
        p = Path(cand_path)
        subj_id = _subject_key_from_path(p)
        src_sha = full_sha256_file(p)
        cache_hits = 0
        cache_misses = 0

        feat_key = None
        win_key = None
        if disk_cache is not None:
            win_key = build_subject_cache_key(
                stage="windowed_prep",
                dataset_id=config.dataset.dataset_id,
                subject_id=subj_id,
                source_sha256=src_sha,
                preprocessing_config=prep_cfg_dict,
                signal_config=sig_cfg_dict,
                window_sec=config.features.window_sec,
                overlap=config.features.overlap,
                label_config=lbl_cfg_dict,
            )
            if req_rep == "tabular":
                feat_key = build_subject_cache_key(
                    stage="tabular_features",
                    dataset_id=config.dataset.dataset_id,
                    subject_id=subj_id,
                    source_sha256=src_sha,
                    preprocessing_config=prep_cfg_dict,
                    signal_config=sig_cfg_dict,
                    window_sec=config.features.window_sec,
                    overlap=config.features.overlap,
                    feature_config=feat_cfg_dict,
                    label_config=lbl_cfg_dict,
                )

        cached_feat = disk_cache.get(feat_key) if (disk_cache is not None and feat_key is not None) else None
        if cached_feat is not None:
            cache_hits += 1
            feat_ds_dict, subj_excl, subj_qc_summary, applied_steps = cached_feat
            feat_ds = _cache_dict_to_dataset(feat_ds_dict)
            _logger.info("[%d/%d] Cache HIT (features) for %s", f_idx, total_files, p.name)
        else:
            cached_win = disk_cache.get(win_key) if (disk_cache is not None and win_key is not None) else None
            if cached_win is not None:
                cache_hits += 1
                w_ds_dict, subj_excl, subj_qc_summary, applied_steps = cached_win
                w_ds = _cache_dict_to_dataset(w_ds_dict)
                _logger.info("[%d/%d] Cache HIT (windowed_prep) for %s", f_idx, total_files, p.name)
            else:
                cache_misses += 1
                _logger.info("[%d/%d] Streaming ingest + prep for %s", f_idx, total_files, p.name)
                rdr, _ = ingest_svc.readers.select_for_file(cand_path)
                pld = rdr.read(cand_path)
                adp = ingest_svc.adapters.select(pld, adapter_id=eff_adapter_id, role=role)
                ds_raw = adp.adapt(pld, eff_map, config=config)
                del pld

                if ds_raw.representation_type != RepresentationType.CONTINUOUS_EEG:
                    raise PolicyError(f"Expected continuous_eeg for streaming file {p.name}, got {ds_raw.representation_type.value}")

                prep_res = prep_eng.run_continuous(
                    ds_raw,
                    config,
                    profile=PreprocessingProfile.P1_STANDARD_CONFIGURED,
                    target_unit=config.signal.units,
                    target_sfreq=config.preprocessing.resample_hz,
                )
                del ds_raw
                applied_steps = tuple(prep_res.provenance.transformation_history)
                win_cfg = WindowingConfig(window_sec=config.features.window_sec, overlap=config.features.overlap)
                if prep_res.dataset.metadata.get("event_annotations") and prep_res.dataset.metadata.get("label_mapping_resolved"):
                    w_ds = WindowingEngine().segment_by_annotations(
                        prep_res.dataset,
                        win_cfg,
                        prep_res.dataset.metadata["event_annotations"],
                        prep_res.dataset.metadata["label_mapping_resolved"],
                    ).dataset
                else:
                    w_ds = WindowingEngine().segment(prep_res.dataset, win_cfg).dataset
                del prep_res

                subj_excl = 0
                subj_qc_summary: Optional[dict[str, Any]] = None
                if config.preprocessing.qc_enabled and w_ds.representation_type == RepresentationType.EPOCHED_EEG:
                    qc_cfg = dict(config.preprocessing.qc or {})
                    qc_eng = QualityControlEngine(**qc_cfg) if qc_cfg else QualityControlEngine()
                    qc_res = qc_eng.evaluate(w_ds)
                    if qc_res.exclusions and qc_cfg.get("exclusion_policy", "none") == "exclude":
                        bad_ids = {
                            str(wid)
                            for exc in qc_res.exclusions
                            if exc.scope == "epoch"
                            for wid in exc.excluded_identities
                        }
                        keep_idx = [
                            i for i, s in enumerate(w_ds.samples)
                            if (
                                str(i) not in bad_ids
                                and (str(s.window_id.value) if s.window_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.window_id.value is not None else str(i)) not in bad_ids
                                and s.sample_id not in bad_ids
                            )
                        ]
                        if len(keep_idx) < len(w_ds.samples):
                            subj_excl = len(w_ds.samples) - len(keep_idx)
                            if not keep_idx:
                                raise PolicyError(f"QC exclusion removed all windows for {p.name}")
                            subj_qc_summary = {
                                "subject_id": subj_id,
                                "n_windows_before": len(w_ds.samples),
                                "n_windows_after": len(keep_idx),
                                "n_windows_excluded": subj_excl,
                            }
                            w_ds = _dc_replace(
                                w_ds,
                                data=w_ds.data[keep_idx],
                                samples=tuple(w_ds.samples[i] for i in keep_idx),
                                windows=tuple(w_ds.windows[i] for i in keep_idx) if w_ds.windows else (),
                                labels=w_ds.labels[keep_idx] if w_ds.labels is not None else None,
                            )

                if disk_cache is not None and win_key is not None:
                    disk_cache.put(
                        win_key,
                        (_dataset_to_cache_dict(w_ds), subj_excl, subj_qc_summary, applied_steps),
                        metadata={"stage": "windowed_prep", "subject_id": subj_id, "n_windows": int(w_ds.data.shape[0])},
                    )

            if req_rep == "tabular":
                feat_ds, _ = feat_eng.extract_tabular(w_ds, config=config)
                del w_ds
                if disk_cache is not None and feat_key is not None:
                    disk_cache.put(
                        feat_key,
                        (_dataset_to_cache_dict(feat_ds), subj_excl, subj_qc_summary, applied_steps),
                        metadata={"stage": "tabular_features", "subject_id": subj_id, "shape": list(feat_ds.data.shape)},
                    )
            else:
                feat_ds = w_ds

        feat_ds = _prefix_dataset_identities(feat_ds, f_idx, p.stem)

        # Within-subject normalization is strictly per-subject (zero cross-subject leakage)
        subj_norm_cfg = config.features.subject_normalization
        if req_rep == "tabular" and subj_norm_cfg.mode != "none" and feat_ds.samples:
            s_keys = tuple(
                str(s.subject_id.value)
                if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value
                else s.sample_id
                for s in feat_ds.samples
            )
            normed_X, _ = SubjectNormalizer(
                mode=subj_norm_cfg.mode,
                causal_prefix_windows=subj_norm_cfg.causal_prefix_windows,
            ).transform(feat_ds.data, s_keys)
            feat_ds = _dc_replace(feat_ds, data=normed_X)

        subj_dropped = 0
        if collapse_tabular and feat_ds.samples:
            eff_reducer = config.evaluation.aggregation_reducer
            t_keys = [_composite_trial_key(s) for s in feat_ds.samples]
            agg_f = aggregate_features(
                feat_ds.data,
                tuple(t_keys),
                y=feat_ds.labels,
                reducer=eff_reducer,
                min_windows=config.evaluation.aggregation_min_windows,
            )
            f_idx_list = list(agg_f.first_indices)
            if eff_reducer == "mean":
                new_names = tuple(f"{n}__mean" for n in feat_ds.feature_names)
            else:
                new_names = tuple(f"{n}__mean" for n in feat_ds.feature_names) + tuple(f"{n}__std" for n in feat_ds.feature_names)
            feat_ds = _dc_replace(
                feat_ds,
                data=agg_f.X,
                samples=tuple(feat_ds.samples[i] for i in f_idx_list),
                windows=tuple(feat_ds.windows[i] for i in f_idx_list) if feat_ds.windows else (),
                labels=feat_ds.labels[f_idx_list] if feat_ds.labels is not None else None,
                feature_names=new_names,
            )
            subj_dropped = len(agg_f.dropped_trials)

        gc.collect()
        return {
            "f_idx": f_idx,
            "dataset": feat_ds,
            "n_excluded": subj_excl,
            "qc_summary": subj_qc_summary,
            "dropped_trials": subj_dropped,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "applied_steps": applied_steps,
        }

    results_by_idx: dict[int, dict[str, Any]] = {}
    if eff_workers > 1:
        # Bounded submission: keep at most eff_workers tasks queued/running at once
        pending: dict[Any, int] = {}
        it = iter(enumerate(raw_cands, start=1))
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            for _ in range(eff_workers):
                item = next(it, None)
                if item is None:
                    break
                fi, cand = item
                fut = pool.submit(_process_one, fi, cand.path, cand.role)
                pending[fut] = fi
            while pending:
                done_fut = next(as_completed(pending))
                pending.pop(done_fut)
                res_item = done_fut.result()
                results_by_idx[res_item["f_idx"]] = res_item
                nxt = next(it, None)
                if nxt is not None:
                    fi, cand = nxt
                    fut = pool.submit(_process_one, fi, cand.path, cand.role)
                    pending[fut] = fi
    else:
        for fi, cand in enumerate(raw_cands, start=1):
            res_item = _process_one(fi, cand.path, cand.role)
            results_by_idx[res_item["f_idx"]] = res_item

    ordered = [results_by_idx[i] for i in range(1, total_files + 1)]
    ds_list = [r["dataset"] for r in ordered]
    ref = ds_list[0]
    merged_data = np.concatenate([d.data for d in ds_list], axis=0)
    merged_samples = tuple(s for d in ds_list for s in d.samples)
    merged_windows = tuple(w for d in ds_list for w in d.windows) if all(d.windows for d in ds_list) else ()
    merged_labels = (
        np.concatenate([d.labels for d in ds_list], axis=0)
        if all(d.labels is not None for d in ds_list)
        else None
    )
    merged_ds = EEGDataset(
        identity=DatasetIdentity(
            dataset_id=config.dataset.dataset_id if config.dataset.dataset_id != "unspecified" else ref.identity.dataset_id,
            dataset_version=ref.identity.dataset_version,
            logical_name=src_path.name,
        ),
        representation_type=ref.representation_type,
        data=merged_data,
        axes=ref.axes,
        sampling_frequency=ref.sampling_frequency,
        units=ref.units,
        channels=ref.channels,
        feature_names=ref.feature_names,
        samples=merged_samples,
        windows=merged_windows,
        labels=merged_labels,
        label_spec=ref.label_spec,
        preprocessing_state=PreprocessingState(
            original_sfreq=ref.preprocessing_state.original_sfreq,
            current_sfreq=ref.preprocessing_state.current_sfreq,
            bandpass_status=ref.preprocessing_state.bandpass_status,
            notch_status=ref.preprocessing_state.notch_status,
            reference_status=ref.preprocessing_state.reference_status,
            reference_scheme=ref.preprocessing_state.reference_scheme,
            resampling_status=ref.preprocessing_state.resampling_status,
        ),
        provenance=ProvenanceRecord(
            source_id=config.dataset.dataset_id,
            component="emolab.pipeline_streaming",
            dataset_id=config.dataset.dataset_id,
            transformation_history=ordered[0]["applied_steps"],
            output_id=short_id("stream", {"n_subjects": total_files, "shape": list(merged_data.shape)}),
        ),
        metadata={"streaming_subjects": total_files, "stimulus_id_fallback_used": False},
    )

    total_excl = sum(int(r["n_excluded"]) for r in ordered)
    qc_summaries = [r["qc_summary"] for r in ordered if r["qc_summary"] is not None]
    agg_qc_summary = (
        {
            "n_windows_excluded": total_excl,
            "subjects_with_exclusions": len(qc_summaries),
            "per_subject": qc_summaries,
        }
        if total_excl > 0
        else None
    )

    return StreamedPreparationResult(
        dataset=merged_ds,
        n_windows_excluded=total_excl,
        qc_exclusion_summary=agg_qc_summary,
        is_input_collapsed=collapse_tabular,
        n_trials_after_aggregation=int(merged_data.shape[0]) if collapse_tabular else None,
        aggregation_dropped_trials=sum(int(r["dropped_trials"]) for r in ordered),
        cache_hits=sum(int(r["cache_hits"]) for r in ordered),
        cache_misses=sum(int(r["cache_misses"]) for r in ordered),
        subjects_processed=total_files,
        applied_steps=ordered[0]["applied_steps"],
    )


class FoldCheckpointManager:
    """Atomic fold-level checkpointing with strict fingerprint/protocol validation."""

    def __init__(
        self,
        run_dir: Path,
        *,
        dataset_fingerprint: str,
        config_fingerprint: str,
        model_id: str,
        protocol_id: str,
        total_folds: int,
    ) -> None:
        self.ckpt_dir = run_dir / "checkpoints"
        self.meta_path = self.ckpt_dir / "checkpoint_meta.json"
        self.expected_meta = {
            "pipeline_version": _CHECKPOINT_PIPELINE_VERSION,
            "dataset_fingerprint": dataset_fingerprint,
            "config_fingerprint": config_fingerprint,
            "model_id": model_id,
            "protocol_id": protocol_id,
            "total_folds": int(total_folds),
        }

    def prepare_or_validate(self, *, resume: bool) -> dict[int, Any]:
        """Validate existing checkpoint metadata or initialize a fresh checkpoint directory."""
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        loaded: dict[int, Any] = {}
        if self.meta_path.exists():
            if not resume:
                raise ValueError(f"Checkpoint already exists at {self.ckpt_dir} and resume=False")
            existing = json.loads(self.meta_path.read_text(encoding="utf-8"))
            for k, expected_v in self.expected_meta.items():
                if existing.get(k) != expected_v:
                    raise ValueError(
                        f"Incompatible checkpoint {k}: found {existing.get(k)!r}, expected {expected_v!r}"
                    )
            for p in sorted(self.ckpt_dir.glob("fold_*.pkl")):
                try:
                    with open(p, "rb") as fh:
                        rec = pickle.load(fh)
                    fid = int(rec["fold_id"])
                    if fid not in loaded:
                        loaded[fid] = rec
                except Exception as exc:
                    _logger.warning("Ignoring corrupt fold checkpoint %s: %s", p.name, exc)
            return loaded

        fd, tmp_m = tempfile.mkstemp(dir=str(self.ckpt_dir), prefix=".meta_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.expected_meta, indent=2, sort_keys=True))
            os.replace(tmp_m, str(self.meta_path))
        except Exception:
            Path(tmp_m).unlink(missing_ok=True)
            raise
        return loaded

    def save_fold(self, fold_id: int, payload: dict[str, Any]) -> None:
        target = self.ckpt_dir / f"fold_{fold_id:05d}.pkl"
        fd, tmp_p = tempfile.mkstemp(dir=str(self.ckpt_dir), prefix=f".fold_{fold_id:05d}_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_p, str(target))
        except Exception:
            Path(tmp_p).unlink(missing_ok=True)
            raise
