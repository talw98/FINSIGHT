"""Reproducible single-window CPU latency benchmark for @production and @research-vision."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from finsight.config import load_config
from finsight.registry import ModelRegistryLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _run_benchmark(
    fn: Callable[[np.ndarray], Any],
    windows: list[np.ndarray],
    *,
    warmup: int,
    n_iters: int,
) -> dict[str, float]:
    for i in range(warmup):
        fn(windows[i % len(windows)])

    latencies_ms = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        w = windows[i % len(windows)]
        t0 = time.perf_counter()
        fn(w)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(latencies_ms))
    return {
        "iterations": float(n_iters),
        "mean_ms": mean_ms,
        "p50_ms": float(np.quantile(latencies_ms, 0.50)),
        "p95_ms": float(np.quantile(latencies_ms, 0.95)),
        "p99_ms": float(np.quantile(latencies_ms, 0.99)),
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
        "throughput_rps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark single-window CPU inference latency.")
    parser.add_argument("--config", type=str, default="configs/volatility.yaml")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--png-iters", type=int, default=100)
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/phase6_cpu_latency_benchmark.json",
    )
    args = parser.parse_args()

    cfg = load_config(_resolve(args.config))
    serving = cfg.serving
    loader = ModelRegistryLoader(
        model_source="local",
        local_production_path=_resolve(serving.local_production_path),
        local_production_meta_path=_resolve(serving.local_production_meta_path),
        local_vision_path=_resolve(serving.local_vision_path),
        local_vision_meta_path=_resolve(serving.local_vision_meta_path),
    )

    prod_bundle = loader.load_production()
    vision_bundle = loader.load_research_vision(device="cpu")

    # Load real SPY windows if cached, otherwise generate deterministic synthetic windows
    spy_csv = _resolve("data/raw/SPY_2010-01-01_2025-12-31_1d_adj.csv")
    if spy_csv.is_file():
        df = pd.read_csv(spy_csv, index_col=0, parse_dates=True)
        closes = df["Close"].to_numpy(dtype=np.float64)
        win_len = prod_bundle.window_length + 1
        windows = [closes[i : i + win_len] for i in range(len(closes) - 250, len(closes) - win_len)]
    else:
        rng = np.random.default_rng(42)
        windows = [
            100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, size=prod_bundle.window_length + 1)))
            for _ in range(100)
        ]

    results: dict[str, dict[str, float]] = {}

    # 1. @production Logistic Regression + exact white-box attributions
    results["production_logreg_with_attributions"] = _run_benchmark(
        lambda w: prod_bundle.predict_from_prices(w, top_k=5),
        windows,
        warmup=args.warmup,
        n_iters=args.iters,
    )

    # 2. @research-vision 4-ch GAF + CIFAR-ResNet-18 forward pass only (inference_mode)
    results["research_vision_forward_only"] = _run_benchmark(
        lambda w: vision_bundle.predict_from_prices(w, include_gradcam=False, render_png=False),
        windows,
        warmup=args.warmup,
        n_iters=args.iters,
    )

    # 3. @research-vision 4-ch GAF + CIFAR-ResNet-18 + thread-safe 8x8 Grad-CAM (no PNG)
    results["research_vision_gradcam_tensor"] = _run_benchmark(
        lambda w: vision_bundle.predict_from_prices(w, include_gradcam=True, render_png=False),
        windows,
        warmup=args.warmup,
        n_iters=args.iters,
    )

    # 4. @research-vision 4-ch GAF + CIFAR-ResNet-18 + thread-safe 8x8 Grad-CAM + PNG rendering
    results["research_vision_gradcam_with_png"] = _run_benchmark(
        lambda w: vision_bundle.predict_from_prices(w, include_gradcam=True, render_png=True),
        windows,
        warmup=min(10, args.warmup),
        n_iters=args.png_iters,
    )

    payload: dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "python_version": platform.python_version(),
        },
        "window_prices_length": prod_bundle.window_length + 1,
        "benchmarks": results,
    }

    out_path = _resolve(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n### CPU Single-Window Inference Latency Benchmark")
    print("| Pipeline | Iters | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    labels = {
        "production_logreg_with_attributions": "@production LogReg + White-Box Attributions",
        "research_vision_forward_only": "@research-vision 4-ch ResNet-18 (forward only)",
        "research_vision_gradcam_tensor": "@research-vision 4-ch ResNet-18 + 8x8 Grad-CAM",
        "research_vision_gradcam_with_png": "@research-vision ResNet-18 + Grad-CAM + PNG",
    }
    for key, stats in results.items():
        print(
            f"| {labels[key]} | {int(stats['iterations'])} | "
            f"{stats['mean_ms']:.2f} | {stats['p50_ms']:.2f} | "
            f"{stats['p95_ms']:.2f} | {stats['p99_ms']:.2f} | "
            f"{stats['throughput_rps']:.1f} |"
        )
    print(f"\nSaved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
