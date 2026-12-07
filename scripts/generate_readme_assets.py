"""Generate publication-grade static figures under docs/assets/ for the FinSight README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from finsight.config import load_config  # noqa: E402
from finsight.registry import ModelRegistryLoader  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"


def _load_curated_samples() -> dict[str, dict[str, object]]:
    raw = json.loads(
        (PROJECT_ROOT / "frontend" / "sample_windows.json").read_text(encoding="utf-8")
    )
    return {str(s["id"]): s for s in raw["samples"]}


def generate_gaf_4ch_comparison(
    samples: dict[str, dict[str, object]],
    vision_bundle: object,
) -> Path:
    """2x4 figure comparing all 4 both_shock GAF channels on Calm Bull vs 2020 COVID Crash."""
    from finsight.registry.loader import ResearchVisionBundle

    assert isinstance(vision_bundle, ResearchVisionBundle)
    encoder = vision_bundle.gaf_encoder

    calm = samples["calm_bull"]
    covid = samples["covid_crash"]
    gaf_calm = encoder.transform_prices(np.asarray(calm["prices"], dtype=np.float64))  # (4, 30, 30)
    gaf_covid = encoder.transform_prices(np.asarray(covid["prices"], dtype=np.float64))

    ch_titles = [
        "Ch 0: GASF\n(Symmetric Shape)",
        "Ch 1: GADF\n(Directional Flow)",
        "Ch 2: Log-Magnitude\nlog1p((|zᵢ| + |zⱼ|) / 2)",
        "Ch 3: Downside Shock\nlog1p((max(-zᵢ,0) + max(-zⱼ,0)) / 2)",
    ]
    cmaps = ["coolwarm", "coolwarm", "magma", "inferno"]

    vmax_mag = float(max(gaf_calm[2].max(), gaf_covid[2].max()))
    vmax_down = float(max(gaf_calm[3].max(), gaf_covid[3].max()))
    vlims = [(-1.0, 1.0), (-1.0, 1.0), (0.0, vmax_mag), (0.0, vmax_down)]

    fig, axes = plt.subplots(2, 4, figsize=(15.2, 8.2), dpi=160)
    fig.patch.set_facecolor("white")

    row_specs = [
        (
            f"Calm Bull (2017)\n{calm['start_date']} → {calm['end_date']}\nAnn. Vol: {calm['annualized_vol_pct']}%",
            gaf_calm,
        ),
        (
            f"2020 COVID Crash\n{covid['start_date']} → {covid['end_date']}\nAnn. Vol: {covid['annualized_vol_pct']}%",
            gaf_covid,
        ),
    ]

    col_images = []
    for row_idx, (row_label, gaf) in enumerate(row_specs):
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            vmin, vmax = vlims[col_idx]
            im = ax.imshow(
                gaf[col_idx],
                cmap=cmaps[col_idx],
                origin="upper",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            if row_idx == 1:
                col_images.append(im)
            if row_idx == 0:
                ax.set_title(ch_titles[col_idx], fontsize=10.2, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold", labelpad=10)

            ax.set_xticks([0, 29])
            ax.set_xticklabels(["t-29", "t"], fontsize=8.5)
            ax.set_yticks([0, 29])
            ax.set_yticklabels(["t-29", "t"], fontsize=8.5)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.83, bottom=0.15, wspace=0.20, hspace=0.22)

    # Dedicated horizontal colorbars cleanly positioned below each column's x-ticks
    for col_idx, im in enumerate(col_images):
        pos = axes[1, col_idx].get_position()
        cax = fig.add_axes((pos.x0, 0.06, pos.width, 0.022))
        cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
        cbar.ax.tick_params(labelsize=8.2)

    fig.suptitle(
        "4-Channel both_shock GAF Representation: Why Scale-Aware Channels Unlocked +22.8 AUC",
        fontsize=13,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.915,
        "Per-window GASF/GADF (Ch 0–1) look structurally similar across regimes due to scale invariance; "
        "Ch 2–3 restore standardized shock amplitude & equity leverage asymmetry.",
        ha="center",
        fontsize=9.5,
        color="#334155",
    )

    out_path = ASSETS_DIR / "gaf_4ch_regime_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_gradcam_comparison(
    samples: dict[str, dict[str, object]],
    prod_bundle: object,
    vision_bundle: object,
) -> Path:
    """1x3 figure of faithful 8x8 -> 30x30 CIFARResNet18.layer4 Grad-CAM across 3 market regimes."""
    from finsight.registry.loader import ProductionLogRegBundle, ResearchVisionBundle

    assert isinstance(prod_bundle, ProductionLogRegBundle)
    assert isinstance(vision_bundle, ResearchVisionBundle)

    regime_keys = ["calm_bull", "bear_2022", "covid_crash"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.6), dpi=160)
    fig.patch.set_facecolor("white")

    last_im = None
    for ax, key in zip(axes, regime_keys, strict=True):
        sample = samples[key]
        prices = np.asarray(sample["prices"], dtype=np.float64)

        prod_res = prod_bundle.predict_from_prices(prices)
        gaf_np = vision_bundle.gaf_encoder.transform_prices(prices)
        cam_res = vision_bundle.gradcam.compute(torch.from_numpy(gaf_np).unsqueeze(0))

        ax.imshow(gaf_np[0], cmap="gray", origin="upper", vmin=-1.0, vmax=1.0)
        last_im = ax.imshow(
            cam_res.heatmap,
            cmap="inferno",
            origin="upper",
            alpha=0.56,
            vmin=0.0,
            vmax=1.0,
        )

        vis_regime = "HIGH_VOL" if cam_res.predicted_class == 1 else "LOW_VOL"
        prod_prob = float(prod_res["probabilities"]["HIGH_VOL"])
        ax.set_title(
            f"{sample['label']}  (Vol {sample['annualized_vol_pct']}%)\n"
            f"Vision ResNet-18: {vis_regime} ({cam_res.probability_positive:.1%})\n"
            f"Production LogReg: P(High Vol) = {prod_prob:.1%}",
            fontsize=9.4,
            fontweight="bold",
            pad=10,
        )
        ax.set_xticks([0, 29])
        ax.set_xticklabels(["t-29\n(oldest)", "t\n(recent)"], fontsize=8.5)
        ax.set_yticks([0, 29])
        ax.set_yticklabels(["t-29\n(oldest)", "t\n(recent)"], fontsize=8.5)

    fig.subplots_adjust(left=0.06, right=0.89, top=0.77, bottom=0.16, wspace=0.26)

    if last_im is not None:
        cax = fig.add_axes((0.915, 0.16, 0.016, 0.61))
        cbar = fig.colorbar(last_im, cax=cax, orientation="vertical")
        cbar.set_label("Grad-CAM Importance (layer4 8×8 → 30×30)", fontsize=9)
        cbar.ax.tick_params(labelsize=8.5)

    fig.suptitle(
        "Faithful CIFAR-ResNet-18 (@research-vision) 8×8 → 30×30 Grad-CAM Across Market Regimes",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.025,
        "Temporal Orientation: Top-left (0, 0) = oldest trading day (t-29); Bottom-right (29, 29) = most recent day (t). "
        "Grad-CAM maps strictly reflect ResNet-18's own calibrated layer4 logits.",
        ha="center",
        fontsize=8.8,
        color="#334155",
    )

    out_path = ASSETS_DIR / "gradcam_regime_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_walk_forward_benchmark_chart() -> Path:
    """2-panel benchmark chart: 6-fold WF ROC-AUC ablation + Pooled OOS significance verdict."""
    models_wf = [
        "Majority Baseline\n(1 param)",
        "Custom 2D GAF-CNN\n2-ch (102K)",
        "CIFAR-ResNet-18\n2-ch (2.80M)",
        "Custom 2D GAF-CNN\n3-ch (102K)",
        "1D-CNN\nLog-Returns (21K)",
        "CIFAR-ResNet-18\n3-ch bc=32 (2.80M)",
        "CIFAR-ResNet-18\n4-ch Shock bc=16 (700K)",
        "Logistic Regression\n22 Tabular (23 params)",
        "LightGBM\n22 Tabular (~2K leaves)",
    ]
    wf_means = [0.5000, 0.5158, 0.5615, 0.7153, 0.7860, 0.7892, 0.7974, 0.8045, 0.8076]
    wf_stds = [0.0000, 0.0841, 0.0777, 0.1152, 0.0604, 0.0453, 0.0469, 0.0395, 0.0453]
    wf_colors = [
        "#94A3B8",
        "#CBD5E1",
        "#CBD5E1",
        "#60A5FA",
        "#38BDF8",
        "#3B82F6",
        "#E07A5F",
        "#0F4C81",
        "#1B9E77",
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.5, 6.2),
        dpi=160,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(models_wf))
    bars = ax1.barh(
        y_pos,
        wf_means,
        xerr=wf_stds,
        color=wf_colors,
        capsize=3.5,
        edgecolor="#1E293B",
        linewidth=0.5,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models_wf, fontsize=8.8)
    ax1.set_xlim(0.42, 0.96)
    ax1.axvline(0.50, color="#64748B", linestyle="--", linewidth=1.0)
    ax1.set_xlabel(
        "Mean 6-Fold Walk-Forward ROC-AUC (±1 std, 2015–2025)", fontsize=9.5, fontweight="bold"
    )
    ax1.set_title(
        "A. Controlled Walk-Forward Ablation (Volatility Regime)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    for bar, mean, std in zip(bars, wf_means, wf_stds, strict=True):
        ax1.text(
            mean + std + 0.010,
            bar.get_y() + bar.get_height() / 2,
            f"{mean:.4f}",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#0F172A",
        )

    # Right panel: Pooled OOS (N=2,310) & Non-Overlapping 5d (N=462) DeLong significance
    sig_models = [
        "ResNet-18\n4-ch Shock\n(700K params)",
        "LightGBM\n(~2K leaves)",
        "Logistic Reg.\n(@production\n23 params)",
    ]
    pooled_auc = [0.7528, 0.7991, 0.8240]
    nonoverlap_auc = [0.7381, 0.8116, 0.8306]
    brier_scores = [0.2013, 0.1821, 0.1680]

    x = np.arange(len(sig_models))
    w = 0.34
    b1 = ax2.bar(x - w / 2, pooled_auc, width=w, label="Pooled OOS AUC (N=2,310)", color="#0F4C81")
    b2 = ax2.bar(
        x + w / 2, nonoverlap_auc, width=w, label="Non-Overlap 5d AUC (N=462)", color="#38BDF8"
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(sig_models, fontsize=9, fontweight="bold")
    ax2.set_ylim(0.64, 0.945)
    ax2.set_ylabel("Out-of-Sample ROC-AUC", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "B. Pooled OOS Significance (DeLong & Block Bootstrap)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white")

    for bar_group in (b1, b2):
        for b in bar_group:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.005,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    # Crisp pill badges for Brier scores cleanly inside lower bar area
    for idx, br in enumerate(brier_scores):
        ax2.text(
            idx,
            0.665,
            f"Brier: {br:.4f}",
            ha="center",
            va="center",
            fontsize=8.2,
            color="#0F172A",
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#CBD5E1",
                "alpha": 0.95,
            },
        )

    ax2.text(
        0.98,
        0.96,
        "LogReg > ResNet-18: p < 0.0001\nLogReg > LightGBM: p = 0.026 (AUC)\nLogReg > LightGBM: p = 0.009 (Brier)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#0F4C81",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#EFF6FF", "edgecolor": "#0F4C81"},
    )

    fig.suptitle(
        "FinSight SPY (2015–2025) Walk-Forward Volatility Benchmark & Parsimony Verdict",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = ASSETS_DIR / "walk_forward_benchmark.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(PROJECT_ROOT / "configs" / "volatility.yaml")
    loader = ModelRegistryLoader(
        model_source="local",
        local_production_path=PROJECT_ROOT / cfg.serving.local_production_path,
        local_production_meta_path=PROJECT_ROOT / cfg.serving.local_production_meta_path,
        local_vision_path=PROJECT_ROOT / cfg.serving.local_vision_path,
        local_vision_meta_path=PROJECT_ROOT / cfg.serving.local_vision_meta_path,
    )
    prod_bundle = loader.load_production()
    vision_bundle = loader.load_research_vision(device="cpu")
    samples = _load_curated_samples()

    p1 = generate_gaf_4ch_comparison(samples, vision_bundle)
    p2 = generate_gradcam_comparison(samples, prod_bundle, vision_bundle)
    p3 = generate_walk_forward_benchmark_chart()
    print("Generated README assets:")
    for p in (p1, p2, p3):
        print(f" - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
