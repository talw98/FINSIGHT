"""Phase 4 expanding walk-forward ablation: 2-ch vs 3-ch GAF and CIFAR-stem ResNet-18."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from finsight.config import FinSightConfig, load_config
from finsight.data import (
    build_windows_from_slice,
    fetch_ticker_data,
    walk_forward_splits,
)
from finsight.features import GAFMode, extract_tabular_features
from finsight.models import (
    CIFARResNet18,
    Conv1DBaseline,
    CustomGAFCNN,
    LightGBMBaseline,
    LogisticRegressionBaseline,
    MajorityBaseline,
    count_parameters,
)
from finsight.training import (
    TrainConfig,
    aggregate_fold_reports,
    compute_reference_input_stats,
    evaluate_predictions,
    predict_proba_pytorch,
    resolve_device,
    split_train_for_early_stopping,
    train_pytorch_classifier,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_phase4")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CNN_2D_CANDIDATES: dict[str, tuple[str, GAFMode]] = {
    "Custom 2D GAF-CNN (2-ch)": ("CustomGAFCNN", "both"),
    "Custom 2D GAF-CNN (3-ch)": ("CustomGAFCNN", "both_mag"),
    "CIFAR-ResNet-18 (2-ch)": ("CIFARResNet18", "both"),
    "CIFAR-ResNet-18 (3-ch)": ("CIFARResNet18", "both_mag"),
}


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _build_2d_cnn(
    model_class: str,
    gaf_mode: GAFMode,
    *,
    resnet_base_channels: int = 32,
    dropout: float = 0.3,
) -> nn.Module:
    in_channels = 3 if gaf_mode == "both_mag" else 2
    if model_class == "CustomGAFCNN":
        return CustomGAFCNN(in_channels=in_channels, num_classes=2, dropout=dropout)
    if model_class == "CIFARResNet18":
        return CIFARResNet18(
            in_channels=in_channels,
            num_classes=2,
            base_channels=resnet_base_channels,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported 2D CNN model_class={model_class!r}")


def run_walk_forward_task(
    cfg: FinSightConfig,
    *,
    task_name: str,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    noise_std_frac: float = 0.05,
    resnet_base_channels: int = 32,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Run expanding walk-forward ablation across all 8 models for a single task."""
    assert task_name in ("direction", "volatility_regime")
    ticker = cfg.data.tickers[0]
    df = fetch_ticker_data(
        ticker=ticker,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        interval=cfg.data.interval,
        auto_adjust=cfg.data.auto_adjust,
        cache_dir=_resolve_path(cfg.data.cache_dir),
        force_refresh=False,
    )

    dir_folds = walk_forward_splits(
        df,
        window_length=cfg.task.window_length,
        horizon=cfg.task.horizon,
        stride=cfg.task.stride,
        mode=cfg.split.walk_forward_mode,
        n_folds=cfg.split.n_folds,
        min_train_days=cfg.split.min_train_days,
        val_days=cfg.split.val_days,
        step_days=cfg.split.step_days,
        purge_gap=cfg.split.purge_gap,
        input_representation=cfg.gaf.input_representation,
        task="direction",
    )

    if task_name == "direction":
        task_folds = dir_folds
    else:
        task_folds = walk_forward_splits(
            df,
            window_length=cfg.task.window_length,
            horizon=cfg.task.horizon,
            stride=cfg.task.stride,
            mode=cfg.split.walk_forward_mode,
            n_folds=cfg.split.n_folds,
            min_train_days=cfg.split.min_train_days,
            val_days=cfg.split.val_days,
            step_days=cfg.split.step_days,
            purge_gap=cfg.split.purge_gap,
            input_representation=cfg.gaf.input_representation,
            task="volatility_regime",
            volatility_quantile=cfg.task.volatility_quantile,
        )

    model_names = [
        "Majority Baseline",
        "Logistic Regression",
        "LightGBM",
        "1D-CNN",
        "Custom 2D GAF-CNN (2-ch)",
        "Custom 2D GAF-CNN (3-ch)",
        "CIFAR-ResNet-18 (2-ch)",
        "CIFAR-ResNet-18 (3-ch)",
    ]
    per_model_folds: dict[str, list[dict[str, float | int]]] = {name: [] for name in model_names}
    per_model_params: dict[str, list[int]] = {name: [] for name in model_names}
    fold_metadata: list[dict[str, Any]] = []

    device = resolve_device("auto")
    logger.info(
        "Phase 4 walk-forward | task=%s | ticker=%s | folds=%d | purge=%d | device=%s",
        task_name,
        ticker,
        len(task_folds),
        cfg.split.purge_gap,
        device,
    )

    for fold, dir_fold in zip(task_folds, dir_folds, strict=True):
        inner_train, inner_val = split_train_for_early_stopping(
            fold.train,
            purge_gap=cfg.split.purge_gap,
            val_fraction=0.15,
        )
        outer_test = fold.val
        outer_fwd_returns = dir_fold.val.targets_continuous

        fold_metadata.append(
            {
                "fold_id": fold.fold_id,
                "inner_train_samples": inner_train.num_samples,
                "inner_val_samples": inner_val.num_samples,
                "outer_test_samples": outer_test.num_samples,
                "train_span": [
                    str(fold.train.input_start_dates[0])[:10],
                    str(fold.train.future_dates[-1])[:10],
                ],
                "test_span": [
                    str(outer_test.input_start_dates[0])[:10],
                    str(outer_test.future_dates[-1])[:10],
                ],
                "test_positive_rate": float(outer_test.labels.mean()),
                "volatility_threshold": fold.train.volatility_threshold,
            }
        )

        X_tab_tr = extract_tabular_features(inner_train.windows)
        X_tab_va = extract_tabular_features(inner_val.windows)
        X_tab_te = extract_tabular_features(outer_test.windows)

        y_tr = inner_train.labels
        y_va = inner_val.labels
        y_te = outer_test.labels

        def _eval_and_store(
            name: str,
            params: int,
            probs: np.ndarray,
            *,
            y_target: np.ndarray = y_te,
            fwd_rets: np.ndarray = outer_fwd_returns,
        ) -> None:
            rep = evaluate_predictions(
                y_target,
                probs[:, 1],
                fwd_rets,
                task=task_name,  # type: ignore[arg-type]
                horizon=cfg.task.horizon,
                cost_bps=cost_bps,
            )
            per_model_folds[name].append(rep.to_dict())
            per_model_params[name].append(params)

        fold_seed = cfg.project.seed + fold.fold_id

        # 1. Majority Baseline
        maj = MajorityBaseline().fit(X_tab_tr, y_tr)
        _eval_and_store("Majority Baseline", maj.num_parameters, maj.predict_proba(X_tab_te))

        # 2. Logistic Regression
        logreg = LogisticRegressionBaseline(c_reg=0.5, seed=fold_seed).fit(X_tab_tr, y_tr)
        _eval_and_store(
            "Logistic Regression", logreg.num_parameters, logreg.predict_proba(X_tab_te)
        )

        # 3. LightGBM (early stopping strictly on inner_val)
        lgbm = LightGBMBaseline(seed=fold_seed).fit(X_tab_tr, y_tr, X_tab_va, y_va)
        _eval_and_store("LightGBM", lgbm.num_parameters, lgbm.predict_proba(X_tab_te))

        train_cfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            weight_decay=weight_decay,
            patience=patience,
            noise_std_frac=noise_std_frac,
            seed=fold_seed,
            device="auto",
        )

        # 4. 1D-CNN
        cnn_1d = Conv1DBaseline(in_channels=1, num_classes=2, dropout=0.3)
        res_1d = train_pytorch_classifier(
            cnn_1d,
            inner_train.windows,
            y_tr,
            inner_val.windows,
            y_va,
            input_mode="1d_standardized",
            config=train_cfg,
        )
        probs_1d = predict_proba_pytorch(
            cnn_1d,
            outer_test.windows,
            input_mode="1d_standardized",
            train_mean=res_1d.train_mean,
            train_std=res_1d.train_std,
        )
        _eval_and_store("1D-CNN", count_parameters(cnn_1d), probs_1d)

        # 5–8. 2D CNN ablation (Custom 2D GAF-CNN & CIFAR-ResNet-18 × 2-ch vs 3-ch)
        for label, (model_cls, gaf_mode) in CNN_2D_CANDIDATES.items():
            # Slightly stronger regularization for higher-capacity ResNet-18
            wd = 5e-4 if model_cls == "CIFARResNet18" else weight_decay
            model_cfg = TrainConfig(
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=lr,
                weight_decay=wd,
                patience=patience,
                noise_std_frac=noise_std_frac,
                seed=fold_seed,
                device="auto",
            )
            net = _build_2d_cnn(
                model_cls,
                gaf_mode,
                resnet_base_channels=resnet_base_channels,
                dropout=0.3,
            )
            res = train_pytorch_classifier(
                net,
                inner_train.windows,
                y_tr,
                inner_val.windows,
                y_va,
                input_mode="gaf_2d",
                gaf_mode=gaf_mode,
                config=model_cfg,
            )
            probs = predict_proba_pytorch(
                net,
                outer_test.windows,
                input_mode="gaf_2d",
                gaf_mode=gaf_mode,
                train_mean=res.train_mean,
                train_std=res.train_std,
            )
            _eval_and_store(label, count_parameters(net), probs)

        logger.info(
            "[%s] Fold %d (%s -> %s) done | LGBM AUC=%.4f | 1D=%.4f | 2D-2ch=%.4f | 2D-3ch=%.4f | R18-2ch=%.4f | R18-3ch=%.4f",
            task_name,
            fold.fold_id,
            fold_metadata[-1]["test_span"][0],
            fold_metadata[-1]["test_span"][1],
            per_model_folds["LightGBM"][-1]["roc_auc"],
            per_model_folds["1D-CNN"][-1]["roc_auc"],
            per_model_folds["Custom 2D GAF-CNN (2-ch)"][-1]["roc_auc"],
            per_model_folds["Custom 2D GAF-CNN (3-ch)"][-1]["roc_auc"],
            per_model_folds["CIFAR-ResNet-18 (2-ch)"][-1]["roc_auc"],
            per_model_folds["CIFAR-ResNet-18 (3-ch)"][-1]["roc_auc"],
        )

    summaries: list[dict[str, Any]] = []
    for name in model_names:
        avg_params = int(round(float(np.mean(per_model_params[name]))))
        summary = aggregate_fold_reports(name, avg_params, per_model_folds[name])
        entry = summary.to_dict()
        entry["per_fold"] = per_model_folds[name]
        summaries.append(entry)

    return {
        "task": task_name,
        "ticker": ticker,
        "purge_gap": cfg.split.purge_gap,
        "folds": fold_metadata,
        "models": summaries,
    }


def export_winning_production_checkpoint(
    cfg: FinSightConfig,
    vol_report: dict[str, Any],
    *,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    noise_std_frac: float = 0.05,
    resnet_base_channels: int = 32,
) -> dict[str, Any]:
    """Select best 2D CNN from walk-forward volatility_regime results and refit for Phase 5."""
    candidates = [m for m in vol_report["models"] if m["model"] in CNN_2D_CANDIDATES]
    # Rank by highest mean walk-forward ROC-AUC, tie-break by lowest mean Brier score
    winner = max(candidates, key=lambda m: (m["roc_auc_mean"], -m["brier_mean"]))
    winner_label: str = winner["model"]
    model_cls, gaf_mode = CNN_2D_CANDIDATES[winner_label]

    ticker = cfg.data.tickers[0]
    df = fetch_ticker_data(
        ticker=ticker,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        interval=cfg.data.interval,
        auto_adjust=cfg.data.auto_adjust,
        cache_dir=_resolve_path(cfg.data.cache_dir),
        force_refresh=False,
    )

    prices = df["Close"].to_numpy(dtype=np.float64)
    dates = df.index.to_numpy(dtype="datetime64[ns]")
    full_split = build_windows_from_slice(
        prices,
        dates,
        window_length=cfg.task.window_length,
        horizon=cfg.task.horizon,
        stride=cfg.task.stride,
        input_representation=cfg.gaf.input_representation,
        task="volatility_regime",
        volatility_quantile=cfg.task.volatility_quantile,
    )
    train_part, es_val_part = split_train_for_early_stopping(
        full_split,
        purge_gap=cfg.split.purge_gap,
        val_fraction=0.15,
    )
    # Recompute volatility threshold strictly on train_part (no leakage into es_val_part)
    strict_vol_threshold = float(
        np.quantile(train_part.targets_continuous, cfg.task.volatility_quantile)
    )
    y_train = (train_part.targets_continuous > strict_vol_threshold).astype(np.int64)
    y_val = (es_val_part.targets_continuous > strict_vol_threshold).astype(np.int64)

    net = _build_2d_cnn(
        model_cls,
        gaf_mode,
        resnet_base_channels=resnet_base_channels,
        dropout=0.3,
    )
    wd = 5e-4 if model_cls == "CIFARResNet18" else weight_decay
    train_cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        weight_decay=wd,
        patience=patience,
        noise_std_frac=noise_std_frac,
        seed=cfg.project.seed,
        device="auto",
    )
    res = train_pytorch_classifier(
        net,
        train_part.windows,
        y_train,
        es_val_part.windows,
        y_val,
        input_mode="gaf_2d",
        gaf_mode=gaf_mode,
        config=train_cfg,
    )
    ref_stats = compute_reference_input_stats(train_part.windows)
    in_channels = 3 if gaf_mode == "both_mag" else 2

    metadata: dict[str, Any] = {
        "winner_label": winner_label,
        "model_class": model_cls,
        "task": "volatility_regime",
        "ticker": ticker,
        "in_channels": in_channels,
        "base_channels": resnet_base_channels if model_cls == "CIFARResNet18" else None,
        "num_parameters": count_parameters(net),
        "gaf_mode": gaf_mode,
        "input_representation": cfg.gaf.input_representation,
        "window_length": cfg.task.window_length,
        "horizon": cfg.task.horizon,
        "volatility_threshold": strict_vol_threshold,
        "train_return_mean": res.train_mean,
        "train_return_std": res.train_std,
        "best_epoch": res.best_epoch,
        "best_val_loss": res.best_val_loss,
        "walk_forward_roc_auc_mean": winner["roc_auc_mean"],
        "walk_forward_roc_auc_std": winner["roc_auc_std"],
        "walk_forward_brier_mean": winner["brier_mean"],
        "reference_input_stats": ref_stats,
    }

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "production_model.pt"
    meta_path = models_dir / "production_model_meta.json"

    torch.save(
        {
            **metadata,
            "state_dict": net.cpu().state_dict(),
        },
        ckpt_path,
    )
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Exported winning 2D CNN (%s | WF AUC=%.4f ± %.4f) to %s",
        winner_label,
        winner["roc_auc_mean"],
        winner["roc_auc_std"],
        ckpt_path,
    )
    return metadata


def _print_walk_forward_table(report: dict[str, Any]) -> None:
    print(
        f"\n### Phase 4 Expanding Walk-Forward Benchmark (6 folds, 2015–2025) — `{report['task']}` ({report['ticker']})"
    )
    print(
        "| Model | Params | ROC-AUC (mean±std) | F1 (mean±std) | Acc (mean±std) | Brier (mean±std) | Net Sharpe (10 bps) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in report["models"]:
        print(
            f"| {m['model']} | {m['params']:,} | "
            f"{m['roc_auc_mean']:.4f} ± {m['roc_auc_std']:.4f} | "
            f"{m['f1_mean']:.4f} ± {m['f1_std']:.4f} | "
            f"{m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f} | "
            f"{m['brier_mean']:.4f} ± {m['brier_std']:.4f} | "
            f"{m['net_sharpe_mean']:.3f} ± {m['net_sharpe_std']:.3f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 expanding walk-forward ablation (2-ch vs 3-ch GAF + CIFAR-ResNet-18)."
    )
    parser.add_argument("--config", type=str, default="configs/volatility.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--resnet-base-channels", type=int, default=32)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--both-tasks", action="store_true")
    args = parser.parse_args()

    cfg = load_config(_resolve_path(args.config))
    tasks = ["volatility_regime", "direction"] if args.both_tasks else [cfg.task.name]

    reports: dict[str, Any] = {}
    for task_name in tasks:
        rep = run_walk_forward_task(
            cfg,
            task_name=task_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            resnet_base_channels=args.resnet_base_channels,
            cost_bps=args.cost_bps,
        )
        reports[task_name] = rep
        _print_walk_forward_table(rep)

    if "volatility_regime" in reports:
        winner_meta = export_winning_production_checkpoint(
            cfg,
            reports["volatility_regime"],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            resnet_base_channels=args.resnet_base_channels,
        )
        reports["production_candidate"] = winner_meta

    out_path = _resolve_path(cfg.data.processed_dir) / "phase4_walk_forward_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    logger.info("Saved full Phase 4 walk-forward results to %s", out_path)


if __name__ == "__main__":
    main()
