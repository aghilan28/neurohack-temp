"""PyTorch training loop, early stopping, safe state-dict checkpointing, and Phase 6 guard_fit."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from emolab.splits import FoldContext, OperationCategory

from .dl_architectures import _BaseTorchModel
from .dl_contracts import (
    TORCH_AVAILABLE,
    DLTrainingConfig,
    DLTrainingResult,
    validate_dl_tensor_and_labels,
)
from .exceptions import ModelUnavailableError, TrainingError


class PyTorchTrainer:
    """Leakage-safe PyTorch trainer bound to Phase 6 FoldContext.guard_fit()."""

    def train_fold(
        self,
        *,
        model: _BaseTorchModel,
        X: np.ndarray,
        y: np.ndarray,
        fold_ctx: FoldContext,
        cfg: Optional[DLTrainingConfig] = None,
    ) -> DLTrainingResult:
        if not TORCH_AVAILABLE:
            raise ModelUnavailableError("PyTorch ('torch') is not installed in .venv")
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        t0 = time.perf_counter()
        tcfg = cfg or DLTrainingConfig()
        validate_dl_tensor_and_labels(X, y)

        torch.manual_seed(tcfg.seed + fold_ctx.boundary.fold_id)
        np.random.seed(tcfg.seed + fold_ctx.boundary.fold_id)
        device = torch.device("cuda" if (tcfg.device == "auto" and torch.cuda.is_available()) else "cpu")

        with fold_ctx.guard_fit(
            X, y, component_name=model.spec.model_id, operation_category=OperationCategory.MODEL_FIT
        ) as g:
            X_tr_all = g.X_train
            y_tr_all = g.y_train
            n_tr = X_tr_all.shape[0]
            if n_tr < 4:
                raise TrainingError(f"Insufficient training samples ({n_tr}) for DL train/val split")

            # Inner validation split strictly inside train_indices (never touches outer test)
            rng = np.random.default_rng(tcfg.seed + fold_ctx.boundary.fold_id)
            perm = rng.permutation(n_tr)
            n_val = max(1, int(round(tcfg.val_fraction * n_tr)))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            model.fit(X_tr_all[tr_idx], y_tr_all[tr_idx])
            net = model._module.to(device)

            def _to_4d(arr: np.ndarray) -> torch.Tensor:
                a = arr[:, None, :, :] if arr.ndim == 3 else np.transpose(arr, (0, 3, 1, 2))
                return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

            tr_loader = DataLoader(
                TensorDataset(_to_4d(X_tr_all[tr_idx]), torch.from_numpy(y_tr_all[tr_idx].astype(np.int64))),
                batch_size=tcfg.batch_size,
                shuffle=True,
            )
            X_val_t = _to_4d(X_tr_all[val_idx]).to(device)
            y_val_t = torch.from_numpy(y_tr_all[val_idx].astype(np.int64)).to(device)

            opt_cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}[tcfg.optimizer.lower()]
            optimizer = opt_cls(net.parameters(), lr=tcfg.learning_rate, weight_decay=tcfg.weight_decay)
            criterion = nn.CrossEntropyLoss()

            best_val_loss = float("inf")
            best_epoch = 0
            best_state: Optional[dict[str, Any]] = None
            patience_left = tcfg.early_stopping_patience
            tr_losses: list[float] = []
            val_losses: list[float] = []
            stop_reason = "completed_epochs"

            for ep in range(tcfg.epochs):
                net.train()
                ep_loss = 0.0
                for xb, yb in tr_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(net(xb), yb)
                    loss.backward()
                    optimizer.step()
                    ep_loss += float(loss.item()) * xb.shape[0]
                tr_losses.append(ep_loss / len(tr_idx))

                net.eval()
                with torch.no_grad():
                    v_loss = float(criterion(net(X_val_t), y_val_t).item())
                val_losses.append(v_loss)

                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_epoch = ep
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                    patience_left = tcfg.early_stopping_patience
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        stop_reason = "early_stopping"
                        break

            if best_state is not None:
                net.load_state_dict(best_state)

            ckpt_path_str: Optional[str] = None
            if tcfg.checkpoint_dir is not None:
                ckpt_dir = Path(tcfg.checkpoint_dir)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_file = ckpt_dir / f"{model.spec.model_id}_fold{fold_ctx.boundary.fold_id}.pt"
                torch.save({"state_dict": net.state_dict(), "model_id": model.spec.model_id, "best_epoch": best_epoch}, ckpt_file)
                ckpt_path_str = str(ckpt_file)

        fold_ctx.ledger.assert_fold_clean(fold_ctx.boundary.fold_id, required_components=(model.spec.model_id,))
        return DLTrainingResult(
            model_id=model.spec.model_id,
            train_loss_history=tuple(tr_losses),
            val_loss_history=tuple(val_losses),
            best_epoch=best_epoch,
            stopping_reason=stop_reason,
            duration_seconds=time.perf_counter() - t0,
            device=str(device),
            seed=tcfg.seed,
            checkpoint_path=ckpt_path_str,
            fit_ledger_entries=len(fold_ctx.ledger.entries_for_fold(fold_ctx.boundary.fold_id)),
        )


def load_dl_checkpoint(path: str | Path, model: _BaseTorchModel) -> _BaseTorchModel:
    """Safely load a state_dict checkpoint using ``weights_only=True``."""
    if not TORCH_AVAILABLE:
        raise ModelUnavailableError("PyTorch ('torch') is not installed in .venv")
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if model._module is None:
        raise TrainingError("Model architecture must be initialized before loading state_dict")
    model._module.load_state_dict(payload["state_dict"])
    model._fitted = True
    return model
