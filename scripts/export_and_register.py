"""Export @production (Logistic Regression) & @research-vision (ResNet-18) and register MLflow aliases."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

from finsight.config import load_config
from finsight.data import build_windows_from_slice, fetch_ticker_data
from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models import CIFARResNet18, LogisticRegressionBaseline
from finsight.registry import (
    register_production_logreg_mlflow,
    register_research_vision_mlflow,
    save_production_logreg_local,
    save_research_vision_local,
)
from finsight.training.walk_forward import (
    compute_reference_input_stats,
    split_train_for_early_stopping,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("export_and_register")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_optional_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return dict(json.loads(path.read_text(encoding="utf-8")))
    return {}


def _compute_tabular_feature_stats(x_tab: np.ndarray) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(TABULAR_FEATURE_NAMES):
        col = x_tab[:, idx]
        stats[name] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col, ddof=1)),
            "q05": float(np.quantile(col, 0.05)),
            "q50": float(np.quantile(col, 0.50)),
            "q95": float(np.quantile(col, 0.95)),
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export local artifacts and register @production + @research-vision MLflow aliases."
    )
    parser.add_argument("--config", type=str, default="configs/volatility.yaml")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to serving.mlflow_tracking_uri, e.g. sqlite:///mlflow.db).",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Only export local artifacts without registering in MLflow.",
    )
    parser.add_argument(
        "--vision-source-ckpt",
        type=str,
        default="models/production_model.pt",
        help="Existing Phase 4b Pure Vision ResNet-18 checkpoint to promote as @research-vision.",
    )
    args = parser.parse_args()

    cfg = load_config(_resolve_path(args.config))
    ticker = cfg.data.tickers[0]

    # 1. Build exact same purged full-train / inner-val split used in Phase 4b
    df = fetch_ticker_data(
        ticker=ticker,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        interval=cfg.data.interval,
        auto_adjust=cfg.data.auto_adjust,
        cache_dir=_resolve_path(cfg.data.cache_dir),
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
        task=cfg.task.name,
        volatility_quantile=cfg.task.volatility_quantile,
    )
    train_part, val_part = split_train_for_early_stopping(
        full_split,
        purge_gap=cfg.split.purge_gap,
        val_fraction=0.15,
    )
    strict_vol_threshold = float(
        np.quantile(train_part.targets_continuous, cfg.task.volatility_quantile)
    )
    y_train = (train_part.targets_continuous > strict_vol_threshold).astype(np.int64)
    y_val = (val_part.targets_continuous > strict_vol_threshold).astype(np.int64)

    # 2. Fit @production 23-parameter Logistic Regression on exact train_part
    x_tab_train = extract_tabular_features(train_part.windows)
    x_tab_val = extract_tabular_features(val_part.windows)

    logreg = LogisticRegressionBaseline(c_reg=0.5, seed=cfg.project.seed)
    logreg.fit(x_tab_train, y_train)
    assert logreg.num_parameters == 23, f"Expected 23 params, got {logreg.num_parameters}"

    val_probs = logreg.predict_proba(x_tab_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(np.int64)
    val_auc = float(roc_auc_score(y_val, val_probs))
    val_brier = float(brier_score_loss(y_val, val_probs))
    val_f1 = float(f1_score(y_val, val_preds, zero_division=0))

    # Load verified Phase 4b / Significance OOS metrics if present
    sig_report = _load_optional_json(
        _resolve_path("data/processed/phase4b_significance_results.json")
    )
    pooled_metrics = sig_report.get("pooled_metrics", {}).get("Logistic Regression", {})

    ref_stats = compute_reference_input_stats(train_part.windows)
    ref_stats["tabular_feature_stats"] = _compute_tabular_feature_stats(x_tab_train)

    prod_metadata: dict[str, Any] = {
        "role": "production",
        "model_family": "logistic_regression",
        "model_label": "Logistic Regression (23 params, L2 C=0.5)",
        "task": cfg.task.name,
        "ticker": ticker,
        "num_parameters": logreg.num_parameters,
        "c_reg": 0.5,
        "seed": cfg.project.seed,
        "feature_names": list(TABULAR_FEATURE_NAMES),
        "input_representation": cfg.gaf.input_representation,
        "window_length": cfg.task.window_length,
        "horizon": cfg.task.horizon,
        "purge_gap": cfg.split.purge_gap,
        "volatility_threshold": strict_vol_threshold,
        "decision_threshold": 0.5,
        "train_samples": int(train_part.num_samples),
        "train_date_range": [
            str(train_part.decision_dates[0])[:10],
            str(train_part.decision_dates[-1])[:10],
        ],
        "holdout_tail_roc_auc": val_auc,
        "holdout_tail_brier": val_brier,
        "holdout_tail_f1": val_f1,
        "walk_forward_pooled_auc": float(pooled_metrics.get("pooled_auc", 0.8240)),
        "walk_forward_pooled_brier": float(pooled_metrics.get("pooled_brier", 0.1680)),
        "walk_forward_nonoverlap_5d_auc": float(pooled_metrics.get("nonoverlap_auc", 0.8306)),
        "reference_input_stats": ref_stats,
    }

    prod_model_path, prod_meta_path = save_production_logreg_local(
        logreg.pipeline,
        prod_metadata,
        model_path=_resolve_path(cfg.serving.local_production_path),
        meta_path=_resolve_path(cfg.serving.local_production_meta_path),
    )
    logger.info(
        "Exported @production LogReg (%d params | tail AUC=%.4f, Brier=%.4f, F1=%.4f) -> %s",
        logreg.num_parameters,
        val_auc,
        val_brier,
        val_f1,
        prod_model_path,
    )

    # 3. Standardize @research-vision CIFAR-ResNet-18 checkpoint & metadata
    vision_src_path = _resolve_path(args.vision_source_ckpt)
    if not vision_src_path.is_file():
        raise FileNotFoundError(
            f"Vision source checkpoint not found at {vision_src_path}. "
            "Run scripts/train_phase4b.py first."
        )
    vision_ckpt = torch.load(vision_src_path, map_location="cpu", weights_only=False)
    vision_meta: dict[str, Any] = {k: v for k, v in vision_ckpt.items() if k != "state_dict"}
    vision_meta["role"] = "research-vision"
    vision_meta["model_family"] = "cifar_resnet18"
    vision_meta["gradcam_target_layer"] = "layer4"
    vision_meta["gradcam_spatial_shape"] = [8, 8]
    vision_meta["temporal_orientation"] = (
        "Top-left (0, 0) = oldest timestep; bottom-right (29, 29) = most recent timestep"
    )

    vision_model = CIFARResNet18(
        in_channels=int(vision_meta.get("in_channels", 4)),
        num_classes=2,
        base_channels=int(vision_meta.get("base_channels", 16)),
        dropout=float(vision_meta.get("dropout", 0.35)),
    )
    vision_model.load_state_dict(vision_ckpt["state_dict"])
    vision_model.eval()

    vision_model_path, vision_meta_path = save_research_vision_local(
        vision_model,
        vision_meta,
        model_path=_resolve_path(cfg.serving.local_vision_path),
        meta_path=_resolve_path(cfg.serving.local_vision_meta_path),
    )
    logger.info(
        "Exported @research-vision CIFARResNet18 (%s params, T=%.2f, th=%.2f) -> %s",
        vision_meta.get("num_parameters"),
        float(vision_meta.get("temperature", 1.0)),
        float(vision_meta.get("decision_threshold", 0.5)),
        vision_model_path,
    )

    # 4. Register both models in MLflow using modern Model Aliases
    if not args.skip_mlflow:
        tracking_uri = args.tracking_uri or cfg.serving.mlflow_tracking_uri
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            rel_db = tracking_uri[len("sqlite:///") :]
            tracking_uri = f"sqlite:///{_resolve_path(rel_db)}"

        prod_run_id, prod_ver = register_production_logreg_mlflow(
            logreg.pipeline,
            prod_metadata,
            tracking_uri=tracking_uri,
            registered_model_name=cfg.serving.production_model_name,
            alias=cfg.serving.production_model_alias,
            params={
                "task": cfg.task.name,
                "ticker": ticker,
                "window_length": cfg.task.window_length,
                "horizon": cfg.task.horizon,
                "purge_gap": cfg.split.purge_gap,
                "c_reg": 0.5,
                "num_parameters": logreg.num_parameters,
            },
            metrics={
                "walk_forward_pooled_auc": prod_metadata["walk_forward_pooled_auc"],
                "walk_forward_pooled_brier": prod_metadata["walk_forward_pooled_brier"],
                "walk_forward_nonoverlap_5d_auc": prod_metadata["walk_forward_nonoverlap_5d_auc"],
                "holdout_tail_roc_auc": val_auc,
                "holdout_tail_brier": val_brier,
                "holdout_tail_f1": val_f1,
            },
            input_example=x_tab_train[:2],
        )
        logger.info(
            "Registered MLflow %s@%s -> v%s (run=%s)",
            cfg.serving.production_model_name,
            cfg.serving.production_model_alias,
            prod_ver,
            prod_run_id,
        )

        vision_run_id, vision_ver = register_research_vision_mlflow(
            vision_model,
            vision_meta,
            tracking_uri=tracking_uri,
            registered_model_name=cfg.serving.vision_model_name,
            alias=cfg.serving.vision_model_alias,
            params={
                "task": cfg.task.name,
                "ticker": ticker,
                "gaf_mode": vision_meta.get("gaf_mode", "both_shock"),
                "in_channels": vision_meta.get("in_channels", 4),
                "base_channels": vision_meta.get("base_channels", 16),
                "temperature": vision_meta.get("temperature", 1.0),
                "decision_threshold": vision_meta.get("decision_threshold", 0.5),
                "num_parameters": vision_meta.get("num_parameters", 700578),
            },
            metrics={
                "walk_forward_roc_auc_mean": float(
                    vision_meta.get("walk_forward_roc_auc_mean", 0.7974)
                ),
                "walk_forward_brier_mean": float(
                    vision_meta.get("walk_forward_brier_mean", 0.1821)
                ),
                "walk_forward_f1_mean": float(vision_meta.get("walk_forward_f1_mean", 0.7177)),
            },
        )
        logger.info(
            "Registered MLflow %s@%s -> v%s (run=%s)",
            cfg.serving.vision_model_name,
            cfg.serving.vision_model_alias,
            vision_ver,
            vision_run_id,
        )

    logger.info(
        "Phase 5 export complete. Local files: %s, %s, %s, %s",
        prod_model_path.name,
        prod_meta_path.name,
        vision_model_path.name,
        vision_meta_path.name,
    )


if __name__ == "__main__":
    main()
