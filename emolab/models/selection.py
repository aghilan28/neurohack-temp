"""Nested development-fold model selection (never touches outer test fold)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.contracts import EEGDataset
from emolab.splits import FoldContext, generate_inner_folds

from .pipeline import FoldTrainingConfig, FoldTrainingPipeline


class ModelSelectionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    outer_fold_id: int
    selected_model_id: str
    candidate_scores: dict[str, float]
    n_inner_folds: int


def select_best_model_nested(
    *,
    candidate_ids: tuple[str, ...],
    dataset: EEGDataset,
    outer_ctx: FoldContext,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    representation: str = "tabular",
    n_inner_splits: int = 3,
    seed: int = 42,
    pipeline: Optional[FoldTrainingPipeline] = None,
) -> ModelSelectionResult:
    """Evaluate candidates strictly on inner development folds of ``outer_ctx``."""
    pipe = pipeline or FoldTrainingPipeline()
    nested = generate_inner_folds(outer_ctx, dataset, n_inner_splits=n_inner_splits, seed=seed)

    scores: dict[str, float] = {}
    for mid in candidate_ids:
        fold_scores: list[float] = []
        for ib in nested.inner_boundaries:
            in_ctx = FoldContext(ib)
            res = pipe.fit_predict(
                X=dataset.data,
                y=dataset.labels,
                fold_ctx=in_ctx,
                cfg=FoldTrainingConfig(model_id=mid),
                representation=representation,
            )
            fold_scores.append(float(score_fn(res.y_true, res.y_pred)))
        scores[mid] = float(np.mean(fold_scores))

    best_id = max(scores.keys(), key=lambda k: scores[k])
    return ModelSelectionResult(
        outer_fold_id=outer_ctx.boundary.fold_id,
        selected_model_id=best_id,
        candidate_scores=scores,
        n_inner_folds=len(nested.inner_boundaries),
    )
