"""Single training choke point enforcing Phase 6 FoldContext and FitLedger."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from emolab.splits import FoldContext, OperationCategory

from .base import BaseEmotionModel, ModelRegistry
from .dl_contracts import DLTrainingConfig
from .dl_trainer import PyTorchTrainer
from .exceptions import TrainingBudgetExceeded
from .registry import create_default_model_registry


class FoldTrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    model_params: dict[str, Any] = {}
    impute_missing: bool = True
    scale_features: bool = True
    device: str = "cpu"
    seed: int = 42
    max_train_seconds: Optional[float] = None
    strict_budget: bool = False
    checkpoint_dir: Optional[str] = None


@dataclass(frozen=True)
class FoldPredictionResult:
    fold_id: int
    protocol_id: str
    model_id: str
    test_indices: tuple[int, ...]
    test_sample_ids: tuple[str, ...]
    y_true: Optional[np.ndarray]
    y_pred: np.ndarray
    y_proba: Optional[np.ndarray]
    fitted_model: BaseEmotionModel
    fitted_imputer: Optional[SimpleImputer]
    fitted_scaler: Optional[StandardScaler]
    fit_ledger_entries: int
    training_seconds: float = 0.0
    time_budget_exceeded: bool = False
    checkpoint_path: Optional[str] = None


class FoldTrainingPipeline:
    """Only approved model-fitting entry point; enforces Phase 6 guard_fit()."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or create_default_model_registry()

    def fit_predict(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        fold_ctx: FoldContext,
        cfg: FoldTrainingConfig,
        representation: str = "tabular",
        groups: Optional[np.ndarray] = None,
    ) -> FoldPredictionResult:
        t0 = time.perf_counter()
        self.registry.check_compatibility(cfg.model_id, representation)
        model = self.registry.create(cfg.model_id, **cfg.model_params)

        test_idx = list(fold_ctx.boundary.test_indices)
        X_te = X[test_idx]
        y_te = y[test_idx] if y is not None else None

        imputer: Optional[SimpleImputer] = None
        scaler: Optional[StandardScaler] = None

        checkpoint_path: Optional[str] = None
        if representation == "tabular":
            # Step 1: Fold-local imputation
            if cfg.impute_missing:
                with fold_ctx.guard_fit(
                    X, y, component_name="SimpleImputer", operation_category=OperationCategory.LEARNED_TRANSFORM
                ) as g:
                    imputer = SimpleImputer(strategy="median")
                    X_tr_imp = imputer.fit_transform(g.X_train)
                X_te = imputer.transform(X_te)
            else:
                X_tr_imp = X[list(fold_ctx.boundary.train_indices)]

            # Step 2: Fold-local scaling
            if cfg.scale_features:
                with fold_ctx.guard_fit(
                    X, y, component_name="StandardScaler", operation_category=OperationCategory.LEARNED_TRANSFORM
                ) as g:
                    scaler = StandardScaler()
                    X_tr_final = scaler.fit_transform(X_tr_imp)
                X_te = scaler.transform(X_te)
            else:
                X_tr_final = X_tr_imp

            # Step 3: Fold-local model fit
            with fold_ctx.guard_fit(
                X, y, component_name=cfg.model_id, operation_category=OperationCategory.MODEL_FIT
            ) as g:
                model.fit(X_tr_final, g.y_train)
        elif representation == "tensor":
            dl_cfg = DLTrainingConfig(
                device=cfg.device,
                seed=cfg.seed,
                checkpoint_dir=cfg.checkpoint_dir or cfg.model_params.get("checkpoint_dir"),
                **{k: v for k, v in cfg.model_params.items() if k in DLTrainingConfig.model_fields and k not in {"device", "seed", "checkpoint_dir"}},
            )
            dl_res = PyTorchTrainer().train_fold(
                model=model,
                X=X,
                y=y,
                fold_ctx=fold_ctx,
                cfg=dl_cfg,
                groups=groups,
                max_train_seconds=cfg.max_train_seconds,
            )
            checkpoint_path = dl_res.checkpoint_path
        else:
            # Covariance / SPD representation: no tabular imputer/scaler
            with fold_ctx.guard_fit(
                X, y, component_name=cfg.model_id, operation_category=OperationCategory.MODEL_FIT
            ) as g:
                model.fit(g.X_train, g.y_train)

        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te) if model.spec.supports_proba and cfg.model_params.get("probability", True) else None

        fold_ctx.ledger.assert_fold_clean(
            fold_ctx.boundary.fold_id,
            required_components=(cfg.model_id,),
        )
        elapsed = time.perf_counter() - t0
        exceeded = bool(cfg.max_train_seconds is not None and elapsed > cfg.max_train_seconds)
        if exceeded and getattr(cfg, "strict_budget", False):
            raise TrainingBudgetExceeded(
                f"Training for model {cfg.model_id!r} exceeded max_train_seconds={cfg.max_train_seconds}s "
                f"(elapsed={elapsed:.3f}s)",
                context={
                    "model_id": cfg.model_id,
                    "fold_id": fold_ctx.boundary.fold_id,
                    "training_seconds": elapsed,
                    "max_train_seconds": cfg.max_train_seconds,
                },
            )

        return FoldPredictionResult(
            fold_id=fold_ctx.boundary.fold_id,
            protocol_id=fold_ctx.boundary.protocol_id,
            model_id=cfg.model_id,
            test_indices=fold_ctx.boundary.test_indices,
            test_sample_ids=fold_ctx.boundary.test_sample_ids,
            y_true=y_te,
            y_pred=y_pred,
            y_proba=y_proba,
            fitted_model=model,
            fitted_imputer=imputer,
            fitted_scaler=scaler,
            fit_ledger_entries=len(fold_ctx.ledger.entries_for_fold(fold_ctx.boundary.fold_id)),
            training_seconds=elapsed,
            time_budget_exceeded=exceeded,
            checkpoint_path=checkpoint_path,
        )
