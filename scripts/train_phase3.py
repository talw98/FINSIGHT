"""Phase 3 benchmark runner: Majority, LogReg, LightGBM, 1D-CNN, and Custom 2D GAF-CNN."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from finsight.config import FinSightConfig, load_config
from finsight.data import chronological_split, fetch_ticker_data
from finsight.features import extract_tabular_features
from finsight.models import (
    Conv1DBaseline,
    CustomGAFCNN,
    LightGBMBaseline,
    LogisticRegressionBaseline,
    MajorityBaseline,
    count_parameters,
)
from finsight.training import (
    TrainConfig,
    evaluate_predictions,
    predict_proba_pytorch,
    resolve_device,
    train_pytorch_classifier,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_phase3")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_task_benchmark(
    cfg: FinSightConfig,
    *,
    task_override: str | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    noise_std_frac: float = 0.05,
    cost_bps: float = 10.0,
    save_checkpoints: bool = True,
) -> dict[str, Any]:
    """Run all 5 Phase 3 models on a strict chronological purged split for one task."""
    task_name = task_override or cfg.task.name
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

    # Always compute aligned directional forward returns so backtest Sharpe uses actual H-day returns
    dir_dataset = chronological_split(
        df,
        window_length=cfg.task.window_length,
        horizon=cfg.task.horizon,
        stride=cfg.task.stride,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        test_ratio=cfg.split.test_ratio,
        purge_gap=cfg.split.purge_gap,
        input_representation=cfg.gaf.input_representation,
        task="direction",
        return_threshold=cfg.task.return_threshold,
        drop_neutral_zone=cfg.task.drop_neutral_zone,
    )

    if task_name == "direction":
        dataset = dir_dataset
    else:
        dataset = chronological_split(
            df,
            window_length=cfg.task.window_length,
            horizon=cfg.task.horizon,
            stride=cfg.task.stride,
            train_ratio=cfg.split.train_ratio,
            val_ratio=cfg.split.val_ratio,
            test_ratio=cfg.split.test_ratio,
            purge_gap=cfg.split.purge_gap,
            input_representation=cfg.gaf.input_representation,
            task="volatility_regime",
            volatility_quantile=cfg.task.volatility_quantile,
        )

    val_fwd_returns = dir_dataset.val.targets_continuous
    test_fwd_returns = dir_dataset.test.targets_continuous

    # Tabular features strictly from each 30-day log-return window
    X_tab_train = extract_tabular_features(dataset.train.windows)
    X_tab_val = extract_tabular_features(dataset.val.windows)
    X_tab_test = extract_tabular_features(dataset.test.windows)

    y_train = dataset.train.labels
    y_val = dataset.val.labels
    y_test = dataset.test.labels

    results: list[dict[str, Any]] = []
    device = resolve_device("auto")
    logger.info(
        "Running Phase 3 benchmark | task=%s | ticker=%s | train=%d val=%d test=%d | device=%s",
        task_name,
        ticker,
        dataset.train.num_samples,
        dataset.val.num_samples,
        dataset.test.num_samples,
        device,
    )

    def _record(
        model_name: str,
        params: int,
        val_probs: np.ndarray,
        test_probs: np.ndarray,
        extra: dict[str, Any] | None = None,
    ) -> None:
        val_report = evaluate_predictions(
            y_val,
            val_probs[:, 1],
            val_fwd_returns,
            task=task_name,  # type: ignore[arg-type]
            horizon=cfg.task.horizon,
            cost_bps=cost_bps,
        )
        test_report = evaluate_predictions(
            y_test,
            test_probs[:, 1],
            test_fwd_returns,
            task=task_name,  # type: ignore[arg-type]
            horizon=cfg.task.horizon,
            cost_bps=cost_bps,
        )
        entry: dict[str, Any] = {
            "model": model_name,
            "params": params,
            "val": val_report.to_dict(),
            "test": test_report.to_dict(),
        }
        if extra:
            entry.update(extra)
        results.append(entry)
        logger.info(
            "[%s] %-20s | Test AUC=%.4f | F1=%.4f | Acc=%.4f | Brier=%.4f | Sharpe=%.3f (B&H=%.3f)",
            task_name,
            model_name,
            test_report.roc_auc,
            test_report.f1,
            test_report.accuracy,
            test_report.brier_score,
            test_report.net_sharpe,
            test_report.buy_and_hold_sharpe,
        )

    # 1. Majority Baseline
    maj = MajorityBaseline().fit(X_tab_train, y_train)
    _record(
        "Majority Baseline",
        maj.num_parameters,
        maj.predict_proba(X_tab_val),
        maj.predict_proba(X_tab_test),
    )

    # 2. Logistic Regression
    logreg = LogisticRegressionBaseline(c_reg=0.5, seed=cfg.project.seed).fit(X_tab_train, y_train)
    _record(
        "Logistic Regression",
        logreg.num_parameters,
        logreg.predict_proba(X_tab_val),
        logreg.predict_proba(X_tab_test),
    )

    # 3. LightGBM
    lgbm = LightGBMBaseline(seed=cfg.project.seed).fit(X_tab_train, y_train, X_tab_val, y_val)
    _record(
        "LightGBM",
        lgbm.num_parameters,
        lgbm.predict_proba(X_tab_val),
        lgbm.predict_proba(X_tab_test),
        extra={"best_iteration": int(getattr(lgbm.model, "best_iteration_", 0) or 0)},
    )

    train_cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        weight_decay=weight_decay,
        patience=patience,
        noise_std_frac=noise_std_frac,
        seed=cfg.project.seed,
        device="auto",
    )

    # 4. 1D-CNN on raw log-returns
    cnn_1d = Conv1DBaseline(in_channels=1, num_classes=2, dropout=0.3)
    res_1d = train_pytorch_classifier(
        cnn_1d,
        dataset.train.windows,
        y_train,
        dataset.val.windows,
        y_val,
        input_mode="1d_standardized",
        config=train_cfg,
    )
    probs_1d_val = predict_proba_pytorch(
        cnn_1d,
        dataset.val.windows,
        input_mode="1d_standardized",
        train_mean=res_1d.train_mean,
        train_std=res_1d.train_std,
    )
    probs_1d_test = predict_proba_pytorch(
        cnn_1d,
        dataset.test.windows,
        input_mode="1d_standardized",
        train_mean=res_1d.train_mean,
        train_std=res_1d.train_std,
    )
    _record(
        "1D-CNN",
        count_parameters(cnn_1d),
        probs_1d_val,
        probs_1d_test,
        extra={
            "best_epoch": res_1d.best_epoch,
            "best_val_loss": round(res_1d.best_val_loss, 5),
            "device": res_1d.device_used,
        },
    )

    # 5. Custom 2D GAF-CNN on 2x30x30 GASF+GADF
    in_channels = 2 if cfg.gaf.mode == "both" else 1
    gaf_cnn = CustomGAFCNN(in_channels=in_channels, num_classes=2, dropout=0.3)
    res_2d = train_pytorch_classifier(
        gaf_cnn,
        dataset.train.windows,
        y_train,
        dataset.val.windows,
        y_val,
        input_mode="gaf_2d",
        gaf_mode=cfg.gaf.mode,
        config=train_cfg,
    )
    probs_2d_val = predict_proba_pytorch(
        gaf_cnn,
        dataset.val.windows,
        input_mode="gaf_2d",
        gaf_mode=cfg.gaf.mode,
    )
    probs_2d_test = predict_proba_pytorch(
        gaf_cnn,
        dataset.test.windows,
        input_mode="gaf_2d",
        gaf_mode=cfg.gaf.mode,
    )
    _record(
        "Custom 2D GAF-CNN",
        count_parameters(gaf_cnn),
        probs_2d_val,
        probs_2d_test,
        extra={
            "best_epoch": res_2d.best_epoch,
            "best_val_loss": round(res_2d.best_val_loss, 5),
            "device": res_2d.device_used,
        },
    )

    if save_checkpoints:
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = models_dir / f"phase3_custom_gaf_cnn_{task_name}.pt"
        torch.save(
            {
                "model_class": "CustomGAFCNN",
                "task": task_name,
                "ticker": ticker,
                "in_channels": in_channels,
                "gaf_mode": cfg.gaf.mode,
                "window_length": cfg.task.window_length,
                "horizon": cfg.task.horizon,
                "volatility_threshold": dataset.train.volatility_threshold,
                "train_return_mean": res_2d.train_mean,
                "train_return_std": res_2d.train_std,
                "state_dict": gaf_cnn.state_dict(),
            },
            ckpt_path,
        )
        logger.info("Saved Custom 2D GAF-CNN checkpoint to %s", ckpt_path)

    return {
        "task": task_name,
        "ticker": ticker,
        "purge_gap": dataset.purge_gap,
        "volatility_threshold": dataset.train.volatility_threshold,
        "split_summary": {
            "train": {
                "samples": dataset.train.num_samples,
                "positive_rate": float(dataset.train.labels.mean()),
                "date_range": [
                    str(dataset.train.input_start_dates[0])[:10],
                    str(dataset.train.future_dates[-1])[:10],
                ],
            },
            "val": {
                "samples": dataset.val.num_samples,
                "positive_rate": float(dataset.val.labels.mean()),
                "date_range": [
                    str(dataset.val.input_start_dates[0])[:10],
                    str(dataset.val.future_dates[-1])[:10],
                ],
            },
            "test": {
                "samples": dataset.test.num_samples,
                "positive_rate": float(dataset.test.labels.mean()),
                "date_range": [
                    str(dataset.test.input_start_dates[0])[:10],
                    str(dataset.test.future_dates[-1])[:10],
                ],
            },
        },
        "models": results,
    }


def _print_markdown_table(task_payload: dict[str, Any]) -> None:
    print(
        f"\n### Phase 3 Held-Out Test Benchmark — `{task_payload['task']}` ({task_payload['ticker']})"
    )
    print("| Model | Params | ROC-AUC | F1 | Accuracy | Brier | Net Sharpe (10 bps) | Trades |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in task_payload["models"]:
        t = row["test"]
        print(
            f"| {row['model']} | {row['params']:,} | {t['roc_auc']:.4f} | {t['f1']:.4f} | "
            f"{t['accuracy']:.4f} | {t['brier_score']:.4f} | {t['net_sharpe']:.3f} | {t['num_trades']} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 FinSight baseline & CNN benchmarks.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--both-tasks", action="store_true")
    args = parser.parse_args()

    cfg = load_config(_resolve_path(args.config))
    tasks = ["direction", "volatility_regime"] if args.both_tasks else [cfg.task.name]

    all_reports: dict[str, Any] = {}
    for task_name in tasks:
        report = run_task_benchmark(
            cfg,
            task_override=task_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            cost_bps=args.cost_bps,
        )
        all_reports[task_name] = report
        _print_markdown_table(report)

    out_path = _resolve_path(cfg.data.processed_dir) / "phase3_benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    logger.info("Wrote full Phase 3 benchmark results to %s", out_path)


if __name__ == "__main__":
    main()
