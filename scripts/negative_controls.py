"""Wave 2 Experiment H: Negative controls and stimulus/subject probes (W2-08)."""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from emolab.config import load_config
from emolab.contracts import FieldState
from emolab.eval import aggregate_features
from emolab.eval.statistics import grouped_permutation_test
from emolab.features import FeatureEngine
from emolab.ingest import IngestionService, semantic_mapping_from_config


def run_negative_controls(config_path: str, *, n_permutations: int = 100, seed: int = 42) -> dict:
    cfg = load_config(config_path, require_dataset_path=True)
    ing = IngestionService().ingest(cfg.dataset.path, config=cfg, mapping=semantic_mapping_from_config(cfg))
    ds = ing.dataset
    fds, _ = FeatureEngine().extract_tabular(ds, config=cfg)

    X_raw = np.nan_to_num(fds.data)
    y_raw = np.asarray(fds.labels, dtype=np.int64)

    # Collapse windows to trials using composite keys (matching pipeline.py)
    t_keys = tuple(
        f"{s.subject_id.value}::{s.session_id.value}::{s.trial_id.value}"
        if s.trial_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.trial_id.value
        else s.sample_id
        for s in fds.samples
    )
    agg = aggregate_features(X_raw, t_keys, y=y_raw, reducer="mean_stats", min_windows=cfg.evaluation.aggregation_min_windows)
    f_idx = list(agg.first_indices)
    X = agg.X
    y_emotion = y_raw[f_idx]
    samples = [fds.samples[i] for i in f_idx]

    subj_ids = tuple(
        str(s.subject_id.value) if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} else s.sample_id
        for s in samples
    )
    stim_ids = tuple(
        str(s.stimulus_id.value) if s.stimulus_id.state in {FieldState.KNOWN, FieldState.DECLARED} else s.sample_id
        for s in samples
    )

    logo = LeaveOneGroupOut()
    yp_emo = np.zeros_like(y_emotion)
    for tr, te in logo.split(X, y_emotion, subj_ids):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=seed)),
        ])
        pipe.fit(X[tr], y_emotion[tr])
        yp_emo[te] = pipe.predict(X[te])

    perm = grouped_permutation_test(
        y_emotion,
        yp_emo,
        subj_ids,
        lambda a, b: float(balanced_accuracy_score(a, b)),
        metric_name="balanced_accuracy",
        permutation_unit="group",
        n_permutations=n_permutations,
        seed=seed,
    )

    # Stimulus probe under P01 (predict stimulus_id across held-out subjects, fold-local scaling)
    unique_stims = sorted(set(stim_ids))
    stim_to_idx = {st: i for i, st in enumerate(unique_stims)}
    y_stim = np.array([stim_to_idx[st] for st in stim_ids], dtype=np.int64)
    yp_stim = np.zeros_like(y_stim)
    for tr, te in logo.split(X, y_stim, subj_ids):
        pipe_st = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=seed)),
        ])
        pipe_st.fit(X[tr], y_stim[tr])
        yp_stim[te] = pipe_st.predict(X[te])
    stim_probe_bacc = float(balanced_accuracy_score(y_stim, yp_stim))

    return {
        "emotion_p01_bacc": float(balanced_accuracy_score(y_emotion, yp_emo)),
        "emotion_permutation_test": perm.model_dump(),
        "stimulus_probe_p01_bacc": round(stim_probe_bacc, 6),
        "stimulus_chance": round(1.0 / max(1, len(unique_stims)), 6),
        "n_trials": len(y_emotion),
        "n_unique_stimuli": len(unique_stims),
        "n_unique_subjects": len(set(subj_ids)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="faced_clean_binary.yaml")
    ap.add_argument("--n-permutations", type=int, default=100)
    args = ap.parse_args()
    out = run_negative_controls(args.config, n_permutations=args.n_permutations)
    print(json.dumps(out, indent=2))
