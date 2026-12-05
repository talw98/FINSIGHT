"""Formal paired statistical significance analysis across 6-fold OOS volatility_regime predictions."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from finsight.config import load_config
from finsight.data import fetch_ticker_data, walk_forward_splits
from finsight.features import extract_tabular_features
from finsight.models import CIFARResNet18, LightGBMBaseline, LogisticRegressionBaseline
from finsight.training import (
    TrainConfig,
    apply_temperature_scaling,
    fit_temperature_and_threshold,
    paired_block_bootstrap,
    paired_delong_test,
    predict_logits_pytorch,
    resolve_device,
    split_train_for_early_stopping,
    train_pytorch_classifier,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("evaluate_significance")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paired DeLong and block-bootstrap significance tests on 6-fold OOS predictions."
    )
    parser.add_argument("--config", type=str, default="configs/volatility.yaml")
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    cfg = load_config(_resolve_path(args.config))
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
        task="volatility_regime",
        volatility_quantile=cfg.task.volatility_quantile,
    )

    horizon = cfg.task.horizon
    device = resolve_device("auto")
    logger.info(
        "Collecting paired 6-fold OOS predictions | folds=%d | horizon=%d | device=%s",
        len(folds),
        horizon,
        device,
    )

    pooled_y: list[np.ndarray] = []
    non_overlap_y: list[np.ndarray] = []
    model_keys = [
        "Pure Vision ResNet-18 (4-ch, bc=16 + Cal)",
        "Logistic Regression",
        "LightGBM",
    ]
    pooled_probs: dict[str, list[np.ndarray]] = {k: [] for k in model_keys}
    non_overlap_probs: dict[str, list[np.ndarray]] = {k: [] for k in model_keys}

    for fold in folds:
        inner_train, inner_val = split_train_for_early_stopping(
            fold.train,
            purge_gap=cfg.split.purge_gap,
            val_fraction=0.15,
        )
        outer_test = fold.val
        fold_seed = cfg.project.seed + fold.fold_id

        X_tab_tr = extract_tabular_features(inner_train.windows)
        X_tab_va = extract_tabular_features(inner_val.windows)
        X_tab_te = extract_tabular_features(outer_test.windows)

        y_tr = inner_train.labels
        y_va = inner_val.labels
        y_te = outer_test.labels

        # 1. Logistic Regression
        logreg = LogisticRegressionBaseline(c_reg=0.5, seed=fold_seed).fit(X_tab_tr, y_tr)
        p_logreg = logreg.predict_proba(X_tab_te)[:, 1]

        # 2. LightGBM
        lgbm = LightGBMBaseline(seed=fold_seed).fit(X_tab_tr, y_tr, X_tab_va, y_va)
        p_lgbm = lgbm.predict_proba(X_tab_te)[:, 1]

        # 3. Pure Vision CIFAR-ResNet-18 (4-ch shock, bc=16 + inner-val temperature calibration)
        r18 = CIFARResNet18(in_channels=4, num_classes=2, base_channels=16, dropout=0.35)
        train_cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=1e-3,
            patience=args.patience,
            noise_std_frac=0.05,
            seed=fold_seed,
            device="auto",
        )
        res = train_pytorch_classifier(
            r18,
            inner_train.windows,
            y_tr,
            inner_val.windows,
            y_va,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            config=train_cfg,
        )
        val_logits = predict_logits_pytorch(
            r18,
            inner_val.windows,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            train_mean=res.train_mean,
            train_std=res.train_std,
        )
        test_logits = predict_logits_pytorch(
            r18,
            outer_test.windows,
            input_mode="gaf_2d",
            gaf_mode="both_shock",
            train_mean=res.train_mean,
            train_std=res.train_std,
        )
        cal = fit_temperature_and_threshold(val_logits, y_va)
        p_r18 = apply_temperature_scaling(test_logits, temperature=cal.temperature)[:, 1]

        pooled_y.append(y_te)
        non_overlap_y.append(y_te[::horizon])

        for name, probs in [
            ("Pure Vision ResNet-18 (4-ch, bc=16 + Cal)", p_r18),
            ("Logistic Regression", p_logreg),
            ("LightGBM", p_lgbm),
        ]:
            pooled_probs[name].append(probs)
            non_overlap_probs[name].append(probs[::horizon])

        logger.info(
            "Fold %d OOS AUC | R18=%.4f | LogReg=%.4f | LGBM=%.4f",
            fold.fold_id,
            roc_auc_score(y_te, p_r18),
            roc_auc_score(y_te, p_logreg),
            roc_auc_score(y_te, p_lgbm),
        )

    y_all = np.concatenate(pooled_y)
    y_no = np.concatenate(non_overlap_y)
    p_all = {k: np.concatenate(v) for k, v in pooled_probs.items()}
    p_no = {k: np.concatenate(v) for k, v in non_overlap_probs.items()}

    pooled_summary = {
        k: {
            "pooled_auc": float(roc_auc_score(y_all, p_all[k])),
            "pooled_brier": float(brier_score_loss(y_all, p_all[k])),
            "non_overlap_auc": float(roc_auc_score(y_no, p_no[k])),
            "non_overlap_brier": float(brier_score_loss(y_no, p_no[k])),
        }
        for k in model_keys
    }

    pairs = [
        ("Pure Vision ResNet-18 (4-ch, bc=16 + Cal)", "Logistic Regression"),
        ("Pure Vision ResNet-18 (4-ch, bc=16 + Cal)", "LightGBM"),
        ("Logistic Regression", "LightGBM"),
    ]

    comparisons: list[dict[str, Any]] = []
    for idx, (model_a, model_b) in enumerate(pairs):
        dl_pooled = paired_delong_test(y_all, p_all[model_a], p_all[model_b])
        dl_non_ov = paired_delong_test(y_no, p_no[model_a], p_no[model_b])
        boot = paired_block_bootstrap(
            y_all,
            p_all[model_a],
            p_all[model_b],
            block_size=args.block_size,
            n_bootstrap=args.n_bootstrap,
            seed=cfg.project.seed + idx,
        )
        comparisons.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "delong_pooled": dl_pooled.to_dict(),
                "delong_non_overlapping": dl_non_ov.to_dict(),
                "block_bootstrap": boot.to_dict(),
            }
        )

    payload: dict[str, Any] = {
        "task": "volatility_regime",
        "ticker": ticker,
        "n_pooled": int(y_all.shape[0]),
        "n_non_overlapping": int(y_no.shape[0]),
        "block_size": args.block_size,
        "n_bootstrap": args.n_bootstrap,
        "pooled_model_metrics": pooled_summary,
        "pairwise_comparisons": comparisons,
    }

    out_path = _resolve_path(cfg.data.processed_dir) / "phase4b_significance_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n### Pooled OOS Summary (6 Folds, 2015–2025)")
    print(
        f"| Model | Pooled AUC (N={y_all.shape[0]}) | Pooled Brier | Non-Overlap 5d AUC (N={y_no.shape[0]}) | Non-Overlap Brier |"
    )
    print("|---|---:|---:|---:|---:|")
    for k in model_keys:
        m = pooled_summary[k]
        print(
            f"| {k} | {m['pooled_auc']:.4f} | {m['pooled_brier']:.4f} | "
            f"{m['non_overlap_auc']:.4f} | {m['non_overlap_brier']:.4f} |"
        )

    print("\n### Paired Statistical Significance Tests (Model A minus Model B)")
    print(
        "| Comparison (A vs B) | DeLong Pooled ΔAUC [95% CI] (z, p) | DeLong Non-Overlap ΔAUC [95% CI] (z, p) | "
        f"Block Boot (b={args.block_size}, B={args.n_bootstrap}) ΔAUC [95% CI] (p) | Block Boot ΔBrier [95% CI] (p) |"
    )
    print("|---|---|---|---|---|")
    for c in comparisons:
        dp = c["delong_pooled"]
        dn = c["delong_non_overlapping"]
        bb = c["block_bootstrap"]
        print(
            f"| {c['model_a']} vs {c['model_b']} | "
            f"{dp['auc_diff']:+.4f} [{dp['ci_low']:+.4f}, {dp['ci_high']:+.4f}] (z={dp['z_stat']:+.2f}, p={dp['p_value']:.4f}) | "
            f"{dn['auc_diff']:+.4f} [{dn['ci_low']:+.4f}, {dn['ci_high']:+.4f}] (z={dn['z_stat']:+.2f}, p={dn['p_value']:.4f}) | "
            f"{bb['auc_diff']:+.4f} [{bb['auc_ci_low']:+.4f}, {bb['auc_ci_high']:+.4f}] (p={bb['auc_p_value']:.4f}) | "
            f"{bb['brier_diff']:+.4f} [{bb['brier_ci_low']:+.4f}, {bb['brier_ci_high']:+.4f}] (p={bb['brier_p_value']:.4f}) |"
        )
    logger.info("Saved significance results to %s", out_path)


if __name__ == "__main__":
    main()
