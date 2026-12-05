"""CLI entrypoint to run Phase 1 (data + purged windowing) and Phase 2 (GAF encoding)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from finsight.config import load_config
from finsight.data import chronological_split, fetch_ticker_data, walk_forward_splits
from finsight.features import GAFEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("build_dataset")


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_project_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-proof FinSight GAF datasets.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to FinSight YAML configuration.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download raw market data instead of using local CSV cache.",
    )
    args = parser.parse_args()

    cfg = load_config(_resolve_project_path(args.config))
    encoder = GAFEncoder(
        mode=cfg.gaf.mode,
        input_representation=cfg.gaf.input_representation,
        eps=cfg.gaf.eps,
        dtype=cfg.gaf.dtype,
    )

    cache_dir = _resolve_project_path(cfg.data.cache_dir)
    out_root = _resolve_project_path(cfg.data.processed_dir) / cfg.task.name
    out_root.mkdir(parents=True, exist_ok=True)

    for ticker in cfg.data.tickers:
        df = fetch_ticker_data(
            ticker=ticker,
            start_date=cfg.data.start_date,
            end_date=cfg.data.end_date,
            interval=cfg.data.interval,
            auto_adjust=cfg.data.auto_adjust,
            cache_dir=cache_dir,
            force_refresh=args.force_refresh,
        )
        ticker_dir = out_root / ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)

        if cfg.split.strategy == "chronological":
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
                task=cfg.task.name,
                return_threshold=cfg.task.return_threshold,
                drop_neutral_zone=cfg.task.drop_neutral_zone,
                volatility_quantile=cfg.task.volatility_quantile,
            )
            summary: dict[str, object] = {
                "ticker": ticker,
                "task": cfg.task.name,
                "strategy": "chronological",
                "purge_gap": dataset.purge_gap,
                "volatility_threshold": dataset.train.volatility_threshold,
                "splits": {},
            }
            splits_map = {"train": dataset.train, "val": dataset.val, "test": dataset.test}
            for split_name, split_obj in splits_map.items():
                gaf_images = encoder.transform_windows(split_obj.windows)
                np.save(ticker_dir / f"{split_name}_X_gaf.npy", gaf_images)
                np.save(ticker_dir / f"{split_name}_X_windows.npy", split_obj.windows)
                np.save(ticker_dir / f"{split_name}_raw_prices.npy", split_obj.raw_price_windows)
                np.save(ticker_dir / f"{split_name}_y.npy", split_obj.labels)
                np.save(
                    ticker_dir / f"{split_name}_targets_continuous.npy",
                    split_obj.targets_continuous,
                )
                splits_info = summary["splits"]
                assert isinstance(splits_info, dict)
                splits_info[split_name] = {
                    "num_samples": split_obj.num_samples,
                    "gaf_shape": list(gaf_images.shape),
                    "positive_rate": float(split_obj.labels.mean()),
                    "input_start_date": str(split_obj.input_start_dates[0])[:10],
                    "decision_start_date": str(split_obj.decision_dates[0])[:10],
                    "decision_end_date": str(split_obj.decision_dates[-1])[:10],
                    "future_end_date": str(split_obj.future_dates[-1])[:10],
                    "raw_index_range": [
                        int(split_obj.input_start_indices[0]),
                        int(split_obj.future_indices[-1]),
                    ],
                }
            (ticker_dir / "metadata.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            logger.info("Saved chronological GAF dataset for %s to %s", ticker, ticker_dir)
        else:
            folds = walk_forward_splits(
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
                task=cfg.task.name,
                return_threshold=cfg.task.return_threshold,
                drop_neutral_zone=cfg.task.drop_neutral_zone,
                volatility_quantile=cfg.task.volatility_quantile,
            )
            fold_summaries = []
            for fold in folds:
                fold_dir = ticker_dir / f"fold_{fold.fold_id}"
                fold_dir.mkdir(parents=True, exist_ok=True)
                train_gaf = encoder.transform_windows(fold.train.windows)
                val_gaf = encoder.transform_windows(fold.val.windows)
                np.save(fold_dir / "train_X_gaf.npy", train_gaf)
                np.save(fold_dir / "train_X_windows.npy", fold.train.windows)
                np.save(fold_dir / "train_y.npy", fold.train.labels)
                np.save(fold_dir / "train_targets_continuous.npy", fold.train.targets_continuous)
                np.save(fold_dir / "val_X_gaf.npy", val_gaf)
                np.save(fold_dir / "val_X_windows.npy", fold.val.windows)
                np.save(fold_dir / "val_y.npy", fold.val.labels)
                np.save(fold_dir / "val_targets_continuous.npy", fold.val.targets_continuous)
                fold_summaries.append(
                    {
                        "fold_id": fold.fold_id,
                        "purge_gap": fold.purge_gap,
                        "train_samples": fold.train.num_samples,
                        "train_positive_rate": float(fold.train.labels.mean()),
                        "train_date_range": [
                            str(fold.train.input_start_dates[0])[:10],
                            str(fold.train.future_dates[-1])[:10],
                        ],
                        "val_samples": fold.val.num_samples,
                        "val_positive_rate": float(fold.val.labels.mean()),
                        "val_date_range": [
                            str(fold.val.input_start_dates[0])[:10],
                            str(fold.val.future_dates[-1])[:10],
                        ],
                        "volatility_threshold": fold.train.volatility_threshold,
                    }
                )
            (ticker_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "ticker": ticker,
                        "task": cfg.task.name,
                        "strategy": "walk_forward",
                        "folds": fold_summaries,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info(
                "Saved %d walk-forward GAF folds for %s to %s", len(folds), ticker, ticker_dir
            )


if __name__ == "__main__":
    main()
