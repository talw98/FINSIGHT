"""Deterministic PyTorch training loop with scaled noise augmentation and early stopping."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from finsight.features.gaf import GAFMode, encode_gaf_torch

InputMode = Literal["1d_standardized", "gaf_2d"]


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for PyTorch CNN training."""

    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 7
    noise_std_frac: float = 0.05
    seed: int = 42
    device: str = "auto"


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed PyTorch training run."""

    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    epochs_ran: int
    device_used: str
    train_mean: float
    train_std: float


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch compute device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _augment_windows(x: torch.Tensor, noise_std_frac: float) -> torch.Tensor:
    """Add per-window scale-proportional Gaussian noise to raw return windows."""
    if noise_std_frac <= 0.0:
        return x
    per_window_std = x.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-6)
    noise = torch.randn_like(x) * (noise_std_frac * per_window_std)
    return x + noise


def _prepare_batch(
    windows: torch.Tensor,
    *,
    input_mode: InputMode,
    gaf_mode: GAFMode,
    train_mean: float,
    train_std: float,
    training: bool,
    noise_std_frac: float,
) -> torch.Tensor:
    x = _augment_windows(windows, noise_std_frac) if training else windows
    if input_mode == "gaf_2d":
        return encode_gaf_torch(
            x,
            mode=gaf_mode,
            scale_mean=train_mean,
            scale_std=train_std,
        )
    return ((x - train_mean) / train_std).unsqueeze(1)


def train_pytorch_classifier(
    model: nn.Module,
    train_windows: np.ndarray,
    train_labels: np.ndarray,
    val_windows: np.ndarray,
    val_labels: np.ndarray,
    *,
    input_mode: InputMode,
    gaf_mode: GAFMode = "both",
    config: TrainConfig | None = None,
) -> TrainingResult:
    """Train a 1D-CNN or 2D GAF-CNN with AdamW, validation early stopping, and best-weight restore."""
    cfg = config or TrainConfig()
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    model.to(device)

    # Fit scalar standardization strictly on training split (used by 1D-CNN; logged for drift stats)
    train_w = np.asarray(train_windows, dtype=np.float32)
    val_w = np.asarray(val_windows, dtype=np.float32)
    train_y = np.asarray(train_labels, dtype=np.int64)
    val_y = np.asarray(val_labels, dtype=np.int64)

    train_mean = float(np.mean(train_w))
    train_std = float(np.std(train_w))
    if train_std < 1e-8:
        train_std = 1.0

    train_ds = TensorDataset(torch.from_numpy(train_w), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_w), torch.from_numpy(val_y))

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    final_train_loss = float("inf")
    epochs_ran = 0

    for epoch in range(1, cfg.epochs + 1):
        epochs_ran = epoch
        model.train()
        running_train_loss = 0.0
        n_train = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            inputs = _prepare_batch(
                batch_x,
                input_mode=input_mode,
                gaf_mode=gaf_mode,
                train_mean=train_mean,
                train_std=train_std,
                training=True,
                noise_std_frac=cfg.noise_std_frac,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = int(batch_y.shape[0])
            running_train_loss += float(loss.item()) * batch_n
            n_train += batch_n

        scheduler.step()
        final_train_loss = running_train_loss / max(n_train, 1)

        # Validation pass (no noise augmentation)
        model.eval()
        running_val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                inputs = _prepare_batch(
                    batch_x,
                    input_mode=input_mode,
                    gaf_mode=gaf_mode,
                    train_mean=train_mean,
                    train_std=train_std,
                    training=False,
                    noise_std_frac=0.0,
                )
                logits = model(inputs)
                loss = criterion(logits, batch_y)
                batch_n = int(batch_y.shape[0])
                running_val_loss += float(loss.item()) * batch_n
                n_val += batch_n

        val_loss = running_val_loss / max(n_val, 1)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return TrainingResult(
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        epochs_ran=epochs_ran,
        device_used=str(device),
        train_mean=train_mean,
        train_std=train_std,
    )


def predict_logits_pytorch(
    model: nn.Module,
    windows: np.ndarray,
    *,
    input_mode: InputMode,
    gaf_mode: GAFMode = "both",
    train_mean: float = 0.0,
    train_std: float = 1.0,
    batch_size: int = 128,
    device: str = "auto",
) -> np.ndarray:
    """Run deterministic inference and return raw (N, 2) class logits."""
    dev = resolve_device(device)
    model.to(dev)
    model.eval()

    x_tensor = torch.from_numpy(np.asarray(windows, dtype=np.float32))
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch_size, shuffle=False)

    logit_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(dev)
            inputs = _prepare_batch(
                batch_x,
                input_mode=input_mode,
                gaf_mode=gaf_mode,
                train_mean=train_mean,
                train_std=train_std,
                training=False,
                noise_std_frac=0.0,
            )
            logits = model(inputs)
            logit_chunks.append(logits.cpu().numpy())

    return np.concatenate(logit_chunks, axis=0)


def predict_proba_pytorch(
    model: nn.Module,
    windows: np.ndarray,
    *,
    input_mode: InputMode,
    gaf_mode: GAFMode = "both",
    train_mean: float = 0.0,
    train_std: float = 1.0,
    batch_size: int = 128,
    device: str = "auto",
) -> np.ndarray:
    """Run deterministic inference and return (N, 2) class probabilities."""
    logits = predict_logits_pytorch(
        model,
        windows,
        input_mode=input_mode,
        gaf_mode=gaf_mode,
        train_mean=train_mean,
        train_std=train_std,
        batch_size=batch_size,
        device=device,
    )
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs: np.ndarray = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    return probs


@dataclass(frozen=True)
class HybridTrainingResult:
    """Summary of a completed multimodal hybrid PyTorch training run."""

    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    epochs_ran: int
    device_used: str
    train_mean: float
    train_std: float
    tabular_mean: list[float]
    tabular_std: list[float]


def train_hybrid_classifier(
    model: nn.Module,
    train_windows: np.ndarray,
    train_tabular: np.ndarray,
    train_labels: np.ndarray,
    val_windows: np.ndarray,
    val_tabular: np.ndarray,
    val_labels: np.ndarray,
    *,
    gaf_mode: GAFMode = "both_shock",
    config: TrainConfig | None = None,
) -> HybridTrainingResult:
    """Train a hybrid GAF + tabular fusion model with strictly train-fit standardization."""
    cfg = config or TrainConfig()
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    model.to(device)

    train_w = np.asarray(train_windows, dtype=np.float32)
    val_w = np.asarray(val_windows, dtype=np.float32)
    train_t = np.asarray(train_tabular, dtype=np.float64)
    val_t = np.asarray(val_tabular, dtype=np.float64)
    train_y = np.asarray(train_labels, dtype=np.int64)
    val_y = np.asarray(val_labels, dtype=np.int64)

    train_mean = float(np.mean(train_w))
    train_std = float(np.std(train_w))
    if train_std < 1e-8:
        train_std = 1.0

    tab_mean = np.mean(train_t, axis=0)
    tab_std = np.std(train_t, axis=0)
    tab_std = np.where(tab_std > 1e-8, tab_std, 1.0)

    train_t_norm = ((train_t - tab_mean) / tab_std).astype(np.float32)
    val_t_norm = ((val_t - tab_mean) / tab_std).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(train_w),
        torch.from_numpy(train_t_norm),
        torch.from_numpy(train_y),
    )
    val_ds = TensorDataset(
        torch.from_numpy(val_w),
        torch.from_numpy(val_t_norm),
        torch.from_numpy(val_y),
    )

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    final_train_loss = float("inf")
    epochs_ran = 0

    for epoch in range(1, cfg.epochs + 1):
        epochs_ran = epoch
        model.train()
        running_train_loss = 0.0
        n_train = 0
        for batch_w, batch_t, batch_y in train_loader:
            batch_w = batch_w.to(device)
            batch_t = batch_t.to(device)
            batch_y = batch_y.to(device)
            gaf_inputs = _prepare_batch(
                batch_w,
                input_mode="gaf_2d",
                gaf_mode=gaf_mode,
                train_mean=train_mean,
                train_std=train_std,
                training=True,
                noise_std_frac=cfg.noise_std_frac,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(gaf_inputs, batch_t)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = int(batch_y.shape[0])
            running_train_loss += float(loss.item()) * batch_n
            n_train += batch_n

        scheduler.step()
        final_train_loss = running_train_loss / max(n_train, 1)

        model.eval()
        running_val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch_w, batch_t, batch_y in val_loader:
                batch_w = batch_w.to(device)
                batch_t = batch_t.to(device)
                batch_y = batch_y.to(device)
                gaf_inputs = _prepare_batch(
                    batch_w,
                    input_mode="gaf_2d",
                    gaf_mode=gaf_mode,
                    train_mean=train_mean,
                    train_std=train_std,
                    training=False,
                    noise_std_frac=0.0,
                )
                logits = model(gaf_inputs, batch_t)
                loss = criterion(logits, batch_y)
                batch_n = int(batch_y.shape[0])
                running_val_loss += float(loss.item()) * batch_n
                n_val += batch_n

        val_loss = running_val_loss / max(n_val, 1)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return HybridTrainingResult(
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        epochs_ran=epochs_ran,
        device_used=str(device),
        train_mean=train_mean,
        train_std=train_std,
        tabular_mean=[float(v) for v in tab_mean],
        tabular_std=[float(v) for v in tab_std],
    )


def predict_logits_hybrid(
    model: nn.Module,
    windows: np.ndarray,
    tabular: np.ndarray,
    *,
    gaf_mode: GAFMode = "both_shock",
    train_mean: float = 0.0,
    train_std: float = 1.0,
    tabular_mean: list[float] | np.ndarray,
    tabular_std: list[float] | np.ndarray,
    batch_size: int = 128,
    device: str = "auto",
) -> np.ndarray:
    """Run deterministic hybrid inference and return raw (N, 2) logits."""
    dev = resolve_device(device)
    model.to(dev)
    model.eval()

    w_arr = np.asarray(windows, dtype=np.float32)
    t_mean = np.asarray(tabular_mean, dtype=np.float64)
    t_std = np.asarray(tabular_std, dtype=np.float64)
    t_norm = ((np.asarray(tabular, dtype=np.float64) - t_mean) / t_std).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(w_arr), torch.from_numpy(t_norm)),
        batch_size=batch_size,
        shuffle=False,
    )

    logit_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch_w, batch_t in loader:
            batch_w = batch_w.to(dev)
            batch_t = batch_t.to(dev)
            gaf_inputs = _prepare_batch(
                batch_w,
                input_mode="gaf_2d",
                gaf_mode=gaf_mode,
                train_mean=train_mean,
                train_std=train_std,
                training=False,
                noise_std_frac=0.0,
            )
            logits = model(gaf_inputs, batch_t)
            logit_chunks.append(logits.cpu().numpy())

    return np.concatenate(logit_chunks, axis=0)
