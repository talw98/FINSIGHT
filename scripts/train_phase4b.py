"""Phase 4b controlled refinement: Pure Vision 4-ch Shock ResNet-18 & Hybrid Fusion + Calibration."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from finsight.config import FinSightConfig, load_config
from finsight.data import build_windows_from_slice, fetch_ticker_data, walk_forward_splits
from finsight.features import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models import (
    CIFARResNet18,
    HybridCIFARResNet18,
    LightGBMBaseline,
    LogisticRegressionBaseline,
    count_parameters,
)
from finsight.training import (
    TrainConfig,
    aggregate_fold_reports,
    apply_temperature_scaling,
    compute_reference_input_stats,
    evaluate_predictions,
    fit_temperature_and_threshold,
    predict_logits_hybrid,
    predict_logits_pytorch,
    predict_proba_pytorch,
    resolve_device,
    split_train_for_early_stopping,
    train_hybrid_classifier,
    train_pytorch_classifier,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_phase4b")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_phase4b_ablation(
    cfg: FinSightConfig,
    *,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 7,
    noise_std_frac: float = 0.05,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Run controlled 6-fold expanding walk-forward refinement strictly on volatility_regime."""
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
    vol_folds = walk_forward_splits(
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
        "Logistic Regression",
        "LightGBM",
        "Phase 4 ResNet-18 (3-ch, bc=32)",
        "Pure Vision ResNet-18 (4-ch, bc=16, raw)",
        "Pure Vision ResNet-18 (4-ch, bc=16 + Cal)",
        "Hybrid ResNet-18 (4-ch + Tab, bc=16, raw)",
        "Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)",
    ]
    per_model_folds: dict[str, list[dict[str, float | int]]] = {name: [] for name in model_names}
    per_model_params: dict[str, list[int]] = {name: [] for name in model_names}
    calibration_logs: dict[str, list[dict[str, float]]] = {
        "Pure Vision ResNet-18 (4-ch, bc=16 + Cal)": [],
        "Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)": [],
    }

    device = resolve_device("auto")
    logger.info(
        "Phase 4b refinement | task=volatility_regime | folds=%d | purge=%d | device=%s",
        len(vol_folds),
        cfg.split.purge_gap,
        device,
    )

    for fold, dir_fold in zip(vol_folds, dir_folds, strict=True):
        inner_train, inner_val = split_train_for_early_stopping(
            fold.train,
            purge_gap=cfg.split.purge_gap,
            val_fraction=0.15,
        )
        outer_test = fold.val
        outer_fwd_returns = dir_fold.val.targets_continuous

        X_tab_tr = extract_tabular_features(inner_train.windows)
        X_tab_va = extract_tabular_features(inner_val.windows)
        X_tab_te = extract_tabular_features(outer_test.windows)

        y_tr = inner_train.labels
        y_va = inner_val.labels
        y_te = outer_test.labels
        fold_seed = cfg.project.seed + fold.fold_id

        def _store(
            name: str,
            params: int,
            probs_pos: np.ndarray,
            threshold: float = 0.5,
            *,
            y_target: np.ndarray = y_te,
            fwd_rets: np.ndarray = outer_fwd_returns,
        ) -> None:
            rep = evaluate_predictions(
                y_target,
                probs_pos,
                fwd_rets,
                task="volatility_regime",
                horizon=cfg.task.horizon,
                threshold=threshold,
                cost_bps=cost_bps,
            )
            per_model_folds[name].append(rep.to_dict())
            per_model_params[name].append(params)

        # 1. Logistic Regression (reference)
        logreg = LogisticRegressionBaseline(c_reg=0.5, seed=fold_seed).fit(X_tab_tr, y_tr)
        _store("Logistic Regression", logreg.num_parameters, logreg.predict_proba(X_tab_te)[:, 1])

        # 2. LightGBM (reference)
        lgbm = LightGBMBaseline(seed=fold_seed).fit(X_tab_tr, y_tr, X_tab_va, y_va)
        _store("LightGBM", lgbm.num_parameters, lgbm.predict_proba(X_tab_te)[:, 1])

        # 3. Phase 4 baseline: CIFAR-ResNet-18 (3-ch, bc=32)
        p4_cfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            weight_decay=5e-4,
            patience=patience,
            noise_std_frac=noise_std_frac,
            seed=fold_seed,
            device="auto",
        )
        r18_p4 = CIFARResNet18(in_channels=3, num_classes=2, base_channels=32, dropout=0.3)
        res_p4 = train_pytorch_classifier(
            r18_p4,
            inner_train.windows,
            y_tr,
            inner_val.windows,
            y_va,
            input_mode="gaf_2d",
            gaf_mode="both_mag",
            config=p4_cfg,
        )
        probs_p4 = predict_proba_pytorch(
            r18_p4,
            outer_test.windows,
            input_mode="gaf_2d",
            gaf_mode="both_mag",
            train_mean=res_p4.train_mean,
            train_std=res_p4.train_std,
        )
        _store("Phase 4 ResNet-18 (3-ch, bc=32)", count_parameters(r18_p4), probs_p4[:, 1])

        # 4. Pure Vision Upgrade: compact CIFAR-ResNet-18 (4-ch shock, bc=16) + inner-val calibration
        compact_cfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            weight_decay=1e-3,
            patience=patience,
            noise_std_frac=noise_std_frac,
            seed=fold_seed,
            device="auto",
        )
        r18_pv = CIFARResNet18(in_channels=4, num_classes=2, base_channels=16, dropout=0.35)
        res_pv = train_pytorch_classifier(
            r18_pv,
            inner_train.windows,
            y_tr,
            inner_val.windows,
            y_va,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            config=compact_cfg,
        )
        val_logits_pv = predict_logits_pytorch(
            r18_pv,
            inner_val.windows,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            train_mean=res_pv.train_mean,
            train_std=res_pv.train_std,
        )
        test_logits_pv = predict_logits_pytorch(
            r18_pv,
            outer_test.windows,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            train_mean=res_pv.train_mean,
            train_std=res_pv.train_std,
        )
        cal_pv = fit_temperature_and_threshold(val_logits_pv, y_va)
        calibration_logs["Pure Vision ResNet-18 (4-ch, bc=16 + Cal)"].append(
            {
                "fold_id": float(fold.fold_id),
                "temperature": cal_pv.temperature,
                "threshold": cal_pv.threshold,
                "val_nll_before": cal_pv.val_nll_before,
                "val_nll_after": cal_pv.val_nll_after,
            }
        )
        raw_probs_pv = apply_temperature_scaling(test_logits_pv, temperature=1.0)[:, 1]
        cal_probs_pv = apply_temperature_scaling(test_logits_pv, temperature=cal_pv.temperature)[
            :, 1
        ]
        pv_params = count_parameters(r18_pv)
        _store("Pure Vision ResNet-18 (4-ch, bc=16, raw)", pv_params, raw_probs_pv, threshold=0.5)
        _store(
            "Pure Vision ResNet-18 (4-ch, bc=16 + Cal)",
            pv_params,
            cal_probs_pv,
            threshold=cal_pv.threshold,
        )

        # 5. Hybrid Fusion Variant: compact CIFAR-ResNet-18 (4-ch) + 22 tabular features + calibration
        hybrid = HybridCIFARResNet18(
            in_channels=4,
            tabular_dim=len(TABULAR_FEATURE_NAMES),
            num_classes=2,
            base_channels=16,
            tabular_hidden=32,
            dropout=0.35,
        )
        res_hyb = train_hybrid_classifier(
            hybrid,
            inner_train.windows,
            X_tab_tr,
            y_tr,
            inner_val.windows,
            X_tab_va,
            y_va,
            gaf_mode="both_shock",
            config=compact_cfg,
        )
        val_logits_hyb = predict_logits_hybrid(
            hybrid,
            inner_val.windows,
            X_tab_va,
            gaf_mode="both_shock",
            train_mean=res_hyb.train_mean,
            train_std=res_hyb.train_std,
            tabular_mean=res_hyb.tabular_mean,
            tabular_std=res_hyb.tabular_std,
        )
        test_logits_hyb = predict_logits_hybrid(
            hybrid,
            outer_test.windows,
            X_tab_te,
            gaf_mode="both_shock",
            train_mean=res_hyb.train_mean,
            train_std=res_hyb.train_std,
            tabular_mean=res_hyb.tabular_mean,
            tabular_std=res_hyb.tabular_std,
        )
        cal_hyb = fit_temperature_and_threshold(val_logits_hyb, y_va)
        calibration_logs["Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)"].append(
            {
                "fold_id": float(fold.fold_id),
                "temperature": cal_hyb.temperature,
                "threshold": cal_hyb.threshold,
                "val_nll_before": cal_hyb.val_nll_before,
                "val_nll_after": cal_hyb.val_nll_after,
            }
        )
        raw_probs_hyb = apply_temperature_scaling(test_logits_hyb, temperature=1.0)[:, 1]
        cal_probs_hyb = apply_temperature_scaling(test_logits_hyb, temperature=cal_hyb.temperature)[
            :, 1
        ]
        hyb_params = count_parameters(hybrid)
        _store(
            "Hybrid ResNet-18 (4-ch + Tab, bc=16, raw)", hyb_params, raw_probs_hyb, threshold=0.5
        )
        _store(
            "Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)",
            hyb_params,
            cal_probs_hyb,
            threshold=cal_hyb.threshold,
        )

        logger.info(
            "Fold %d done | LogReg AUC=%.4f Brier=%.4f | P4-R18 AUC=%.4f Brier=%.4f | "
            "PureVis AUC=%.4f Brier=%.4f (T=%.2f th=%.2f) | Hybrid AUC=%.4f Brier=%.4f (T=%.2f th=%.2f)",
            fold.fold_id,
            per_model_folds["Logistic Regression"][-1]["roc_auc"],
            per_model_folds["Logistic Regression"][-1]["brier_score"],
            per_model_folds["Phase 4 ResNet-18 (3-ch, bc=32)"][-1]["roc_auc"],
            per_model_folds["Phase 4 ResNet-18 (3-ch, bc=32)"][-1]["brier_score"],
            per_model_folds["Pure Vision ResNet-18 (4-ch, bc=16 + Cal)"][-1]["roc_auc"],
            per_model_folds["Pure Vision ResNet-18 (4-ch, bc=16 + Cal)"][-1]["brier_score"],
            cal_pv.temperature,
            cal_pv.threshold,
            per_model_folds["Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)"][-1]["roc_auc"],
            per_model_folds["Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)"][-1]["brier_score"],
            cal_hyb.temperature,
            cal_hyb.threshold,
        )

    summaries: list[dict[str, Any]] = []
    for name in model_names:
        avg_params = int(round(float(np.mean(per_model_params[name]))))
        summary = aggregate_fold_reports(name, avg_params, per_model_folds[name])
        entry = summary.to_dict()
        entry["per_fold"] = per_model_folds[name]
        summaries.append(entry)

    return {
        "task": "volatility_regime",
        "ticker": ticker,
        "purge_gap": cfg.split.purge_gap,
        "models": summaries,
        "calibration_logs": calibration_logs,
    }


def maybe_export_improved_cnn(
    cfg: FinSightConfig,
    report: dict[str, Any],
    *,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 7,
    noise_std_frac: float = 0.05,
) -> dict[str, Any] | None:
    """Export the best Phase 4b calibrated CNN if it strictly beats Phase 4 ResNet-18 on WF AUC."""
    by_name = {m["model"]: m for m in report["models"]}
    p4_auc = float(by_name["Phase 4 ResNet-18 (3-ch, bc=32)"]["roc_auc_mean"])
    candidates = [
        by_name["Pure Vision ResNet-18 (4-ch, bc=16 + Cal)"],
        by_name["Hybrid ResNet-18 (4-ch + Tab, bc=16 + Cal)"],
    ]
    best = max(candidates, key=lambda m: (m["roc_auc_mean"], -m["brier_mean"]))
    if float(best["roc_auc_mean"]) <= p4_auc:
        logger.info(
            "Phase 4 ResNet-18 (AUC=%.4f) was not beaten by Phase 4b best (%.4f); keeping existing checkpoint.",
            p4_auc,
            best["roc_auc_mean"],
        )
        return None

    is_hybrid = "Hybrid" in best["model"]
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
    strict_vol_threshold = float(
        np.quantile(train_part.targets_continuous, cfg.task.volatility_quantile)
    )
    y_train = (train_part.targets_continuous > strict_vol_threshold).astype(np.int64)
    y_val = (es_val_part.targets_continuous > strict_vol_threshold).astype(np.int64)

    train_cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        weight_decay=1e-3,
        patience=patience,
        noise_std_frac=noise_std_frac,
        seed=cfg.project.seed,
        device="auto",
    )

    if is_hybrid:
        X_tab_tr = extract_tabular_features(train_part.windows)
        X_tab_va = extract_tabular_features(es_val_part.windows)
        net: torch.nn.Module = HybridCIFARResNet18(
            in_channels=4,
            tabular_dim=len(TABULAR_FEATURE_NAMES),
            num_classes=2,
            base_channels=16,
            tabular_hidden=32,
            dropout=0.35,
        )
        res_h = train_hybrid_classifier(
            net,
            train_part.windows,
            X_tab_tr,
            y_train,
            es_val_part.windows,
            X_tab_va,
            y_val,
            gaf_mode="both_shock",
            config=train_cfg,
        )
        val_logits = predict_logits_hybrid(
            net,
            es_val_part.windows,
            X_tab_va,
            gaf_mode="both_shock",
            train_mean=res_h.train_mean,
            train_std=res_h.train_std,
            tabular_mean=res_h.tabular_mean,
            tabular_std=res_h.tabular_std,
        )
        cal = fit_temperature_and_threshold(val_logits, y_val)
        extra_meta: dict[str, Any] = {
            "model_class": "HybridCIFARResNet18",
            "tabular_dim": len(TABULAR_FEATURE_NAMES),
            "tabular_hidden": 32,
            "tabular_mean": res_h.tabular_mean,
            "tabular_std": res_h.tabular_std,
            "train_return_mean": res_h.train_mean,
            "train_return_std": res_h.train_std,
            "best_epoch": res_h.best_epoch,
            "best_val_loss": res_h.best_val_loss,
        }
    else:
        net = CIFARResNet18(in_channels=4, num_classes=2, base_channels=16, dropout=0.35)
        res_v = train_pytorch_classifier(
            net,
            train_part.windows,
            y_train,
            es_val_part.windows,
            y_val,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            config=train_cfg,
        )
        val_logits = predict_logits_pytorch(
            net,
            es_val_part.windows,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            train_mean=res_v.train_mean,
            train_std=res_v.train_std,
        )
        cal = fit_temperature_and_threshold(val_logits, y_val)
        extra_meta = {
            "model_class": "CIFARResNet18",
            "train_return_mean": res_v.train_mean,
            "train_return_std": res_v.train_std,
            "best_epoch": res_v.best_epoch,
            "best_val_loss": res_v.best_val_loss,
        }

    ref_stats = compute_reference_input_stats(train_part.windows)
    metadata: dict[str, Any] = {
        "winner_label": best["model"],
        "task": "volatility_regime",
        "ticker": ticker,
        "in_channels": 4,
        "base_channels": 16,
        "dropout": 0.35,
        "num_parameters": count_parameters(net),
        "gaf_mode": "both_shock",
        "input_representation": cfg.gaf.input_representation,
        "window_length": cfg.task.window_length,
        "horizon": cfg.task.horizon,
        "volatility_threshold": strict_vol_threshold,
        "temperature": cal.temperature,
        "decision_threshold": cal.threshold,
        "walk_forward_roc_auc_mean": best["roc_auc_mean"],
        "walk_forward_roc_auc_std": best["roc_auc_std"],
        "walk_forward_brier_mean": best["brier_mean"],
        "walk_forward_f1_mean": best["f1_mean"],
        "reference_input_stats": ref_stats,
        **extra_meta,
    }

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "production_model.pt"
    meta_path = models_dir / "production_model_meta.json"
    torch.save({**metadata, "state_dict": net.cpu().state_dict()}, ckpt_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Updated production_model.pt with Phase 4b winner (%s | WF AUC=%.4f, Brier=%.4f, T=%.2f, th=%.2f)",
        best["model"],
        best["roc_auc_mean"],
        best["brier_mean"],
        cal.temperature,
        cal.threshold,
    )
    return metadata


def _print_table(report: dict[str, Any]) -> None:
    print("\n### Phase 4b Walk-Forward Refinement (6 folds, 2015–2025) — `volatility_regime` (SPY)")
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
    parser = argparse.ArgumentParser(description="Run Phase 4b controlled refinement on GPU 1.")
    parser.add_argument("--config", type=str, default="configs/volatility.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    args = parser.parse_args()

    cfg = load_config(_resolve_path(args.config))
    report = run_phase4b_ablation(
        cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        cost_bps=args.cost_bps,
    )
    _print_table(report)

    exported = maybe_export_improved_cnn(
        cfg,
        report,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
    if exported is not None:
        report["exported_production_candidate"] = exported

    out_path = _resolve_path(cfg.data.processed_dir) / "phase4b_refinement_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved Phase 4b results to %s", out_path)


if __name__ == "__main__":
    main()
