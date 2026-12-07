# FinSight — End-to-End Financial Volatility Regime Forecasting & GAF-CNN Research Platform

[![CI](https://github.com/talw98/FINSIGHT/actions/workflows/ci.yml/badge.svg)](https://github.com/talw98/FINSIGHT/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![MLflow](https://img.shields.io/badge/MLflow-Model%20Aliases-0194E2)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

**FinSight** is an end-to-end applied ML and quantitative research system built to test whether **2D Computer Vision encodings of financial time series (Gramian Angular Fields + CNNs / ResNet-18 + Grad-CAM)** outperform classical tabular models—and to deploy the **statistically validated winner** in production with strict zero-leakage validation, white-box explainability, live drift monitoring, and sub-millisecond CPU serving.

---

## Key Takeaways

- **Scientific Rigor Over Hype (Parsimony-First Promotion):** Across **6 disjoint expanding walk-forward folds spanning 2015–2025 (`2,310` out-of-sample SPY windows)** with mandatory **`35`-day (`W + H`) purge gaps**, formal paired **DeLong** and **2,000-replicate contiguous block-bootstrap** tests proved that a **23-parameter L2 Logistic Regression** (`0.8240` pooled OOS AUC, `0.1680` Brier, **`0.96 ms` p50 CPU**) significantly outperforms both a **700K-parameter 4-channel Shock `CIFAR-ResNet-18`** ($p < 0.0001$) and **LightGBM** ($p = 0.026$ AUC, $p = 0.009$ Brier).
- **Root-Cause CV Diagnosis (+22.8 AUC Ablation):** Standard 2-channel GAF (`GASF + GADF`) is strictly scale-invariant per window, erasing volatility amplitude (`0.5615` WF AUC). Engineering two leak-free scale-aware channels—non-saturating `log1p(|z|)` magnitude and asymmetric downside shock `log1p(max(-z, 0))`—boosted `CIFAR-ResNet-18` by **+23.6 AUC points** (`0.5615 → 0.7974 ± 0.0469` WF AUC), closing within `0.007` mean fold AUC of Logistic Regression.
- **Production vs. Research Architecture:** The streamlined live Streamlit application serves the **`@production` 23-parameter Logistic Regression** with exact additive log-odds feature attributions (`intercept + sum(contrib) == raw_logit`) and live input drift telemetry—with a pure-NumPy standalone fallback so **Streamlit Community Cloud** runs reliably in `< 120 MB` RAM with zero cold-start crashes. All **4-channel GAF, `CIFAR-ResNet-18`, thread-safe `8×8` Grad-CAM, and MLflow `@research-vision` alias** components remain intact in `src/` and `backend/` behind `ENABLE_RESEARCH_VISION=true|false`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Leak-Proof Pipeline (src/finsight)"]
        YF["Yahoo Finance<br/>(auto_adjust=True)"] --> WIN["Purged Temporal Splits<br/>W=30, H=5, Purge=35d"]
        WIN --> TAB["22 In-Window<br/>Tabular Features"]
        WIN --> GAF["Vectorized 4-Ch<br/>both_shock GAF"]
        TAB --> LR["23-Param LogReg<br/>(@production)"]
        GAF --> RN["CIFAR-ResNet-18 bc=16<br/>(@research-vision)"]
        LR --> REG["MLflow Model Registry<br/>Aliases + Local Artifacts"]
        RN --> REG
    end

    subgraph Serving["Serving & Monitoring"]
        REG -->|"MODEL_SOURCE=mlflow|local"| API["FastAPI Backend<br/>/health /predict /encode /metrics"]
        API --> DRIFT["Rolling Drift Monitor<br/>±3σ Z-Score & [q05, q95]"]
        API -->|"ENABLE_RESEARCH_VISION=true"| CAM["Thread-Safe 8×8 Grad-CAM<br/>(threading.Lock + layer4)"]
    end

    subgraph UI["Streamlit Frontend (frontend/)"]
        APP["2-Tab Production UI<br/>Forecast + Drift Telemetry"]
        APP -->|"HTTP (API_BASE_URL)"| API
        APP -.->|"Cloud Fallback (Pure NumPy)"| EMB["Embedded 8 KB JSON<br/>(@production Weights)"]
    end
```

---

## Problem Framing: Why Volatility Regime Beats 5-Day Direction

Every input sample takes a **30-day lookback window of daily log-returns** ($W = 30$, computed from `31` split/dividend-adjusted closing prices via `yfinance auto_adjust=True`) to forecast a **5-trading-day forward horizon** ($H = 5$), separated across every train/validation/test and inner early-stopping boundary by a mandatory **`W + H = 35`-day purge gap** (enforced at config validation and runtime by `assert_no_temporal_leakage`).

| Task (`SPY`, 2015–2025, 6 Expanding Folds, $N=2,310$) | Best Model | Walk-Forward ROC-AUC | Takeaway |
|---|---|---:|---|
| **5-Day Direction (`UP` / `DOWN`)** | Logistic Regression | `0.5252 ± 0.0380` | Liquid daily index returns approximate weak-form efficiency (~50–52% ceiling); naive "always UP" hits 62–66% accuracy simply from secular bull drift. |
| **5-Day Realized Volatility Regime (`HIGH_VOL` / `LOW_VOL`)** | LightGBM / LogReg / 4-ch ResNet-18 | **`0.7974 – 0.8076`** (`0.8240` pooled) | Volatility clustering and the equity leverage effect produce a strong, genuinely learnable out-of-sample signal across crisis and calm regimes. |

For `volatility_regime`, the High/Low annualized realized volatility median threshold is fit **strictly on each training split** (`11.60%` annualized on the full production split) and applied unchanged to validation and test splits to prevent target-threshold look-ahead leakage.

---

## Walk-Forward Results & Formal Statistical Significance

![FinSight Walk-Forward Benchmark and Parsimony Verdict](docs/assets/walk_forward_benchmark.png)

### 1. Expanding Walk-Forward Ablation (`SPY`, 6 Disjoint Outer Folds 2015–2025, $N=2,310$)

All early stopping, post-hoc temperature scaling ($T$), and F1 decision thresholds ($\tau$) were fit strictly inside each fold's purged inner validation tail (`purge_gap = 35`), with zero peeking at outer test folds.

| Model | Params | WF ROC-AUC (mean±std) | WF F1 (mean±std) | WF Acc (mean±std) | WF Brier (mean±std) | Net Sharpe (10 bps) |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 1 | `0.5000 ± 0.0000` | `0.2265 ± 0.3516` | `0.4996 ± 0.1723` | `0.2536 ± 0.0074` | `0.942 ± 0.806` |
| Custom 2D GAF-CNN (`2-ch`) | 101,570 | `0.5158 ± 0.0841` | `0.3643 ± 0.2319` | `0.5048 ± 0.0418` | `0.2691 ± 0.0197` | `1.067 ± 0.529` |
| CIFAR-ResNet-18 (`2-ch`) | 2,795,266 | `0.5615 ± 0.0777` | `0.3975 ± 0.1886` | `0.5385 ± 0.1021` | `0.2987 ± 0.0663` | `0.971 ± 0.510` |
| Custom 2D GAF-CNN (`3-ch`) | 101,858 | `0.7153 ± 0.1152` | `0.6000 ± 0.1984` | `0.6784 ± 0.1121` | `0.2182 ± 0.0704` | `0.848 ± 0.835` |
| 1D-CNN (Raw Log-Returns) | 20,994 | `0.7860 ± 0.0604` | `0.6939 ± 0.1173` | `0.7416 ± 0.0486` | `0.1822 ± 0.0245` | `0.864 ± 0.861` |
| CIFAR-ResNet-18 (`3-ch`, `bc=32`) | 2,795,554 | `0.7892 ± 0.0453` | `0.6526 ± 0.1177` | `0.7312 ± 0.0743` | `0.1909 ± 0.0487` | `0.689 ± 0.907` |
| **CIFAR-ResNet-18 (`4-ch shock`, `bc=16 + Cal`)** *(Research)* | **700,578** | **`0.7974 ± 0.0469`** | `0.7177 ± 0.1175` | `0.6952 ± 0.0752` | `0.1821 ± 0.0318` | `0.380 ± 0.844` |
| **Logistic Regression (`22 tabular`)** *(Production)* | **23** | `0.8045 ± 0.0395` | **`0.7259 ± 0.0783`** | **`0.7481 ± 0.0595`** | **`0.1680 ± 0.0273`** | `0.525 ± 1.582` |
| LightGBM (`22 tabular`) | ~1,993 | **`0.8076 ± 0.0453`** | `0.7071 ± 0.1350` | `0.7121 ± 0.0744` | `0.1821 ± 0.0289` | `0.446 ± 0.468` |

### 2. Formal Paired Significance Verdict (`scripts/evaluate_significance.py`)

Evaluating pooled OOS probabilities ($N=2,310$) and non-overlapping 5-day horizons ($N=462$) using exact **paired DeLong** tests and a **2,000-replicate contiguous block bootstrap** ($b = 20$ trading days to preserve return autocorrelation):

| Comparison (`A` vs `B`) | Pooled DeLong $\Delta$AUC ($p$) | Non-Overlap 5d DeLong $\Delta$AUC ($p$) | Block Bootstrap $\Delta$AUC [95% CI] ($p$) | Block Bootstrap $\Delta$Brier ($p$) | Verdict |
|---|---|---|---|---|---|
| ResNet-18 vs **LogReg** | `-0.0712` ($z=-8.06$, **$p < 0.0001$**) | `-0.0925` ($z=-4.72$, **$p < 0.0001$**) | `-0.0712 [-0.1100, -0.0365]` (**$p < 0.0001$**) | `+0.0333` (**$p < 0.0001$**) | **LogReg decisively wins** |
| ResNet-18 vs **LightGBM** | `-0.0463` ($z=-5.18$, **$p < 0.0001$**) | `-0.0736` ($z=-3.69$, $p = 0.0002$) | `-0.0463 [-0.0817, -0.0130]` ($p = 0.0070$) | `+0.0193` ($p = 0.0140$) | **LightGBM wins** |
| **LogReg** vs LightGBM | **`+0.0248`** ($z=+4.45$, **$p < 0.0001$**) | `+0.0190` ($z=+1.53$, $p = 0.1260$) | **`+0.0248 [+0.0034, +0.0488]`** ($p = 0.0260$) | **`-0.0140`** ($p = 0.0090$) | **LogReg wins pooled & Brier** |

**Why Logistic Regression is `@production`:** Its convex 23-parameter fit exhibits superior cross-regime probability calibration (`0.8240` pooled AUC > `0.8045` mean-of-folds, `0.1680` Brier), zero initialization variance, exact additive white-box attributions, and `< 1 ms` CPU latency—whereas ResNet-18's pooled AUC (`0.7528`) suffered cross-fold calibration shift despite strong individual crisis folds (e.g., `0.8793` on COVID).

---

## Computer Vision Research: 4-Channel Shock GAF & Faithful 8×8 Grad-CAM

Rather than relying on `pyts`, FinSight implements a pure vectorized NumPy/PyTorch GAF encoder ([gaf.py](src/finsight/features/gaf.py)) with flat-window division-by-zero guards and autograd endpoint stability.

### 4-Channel `both_shock` Representation (`(4, 30, 30)`)
Standard 2-channel GAF (`GASF` + `GADF`) min-max normalizes every window to `[-1, 1]`, making a `3.5%` calm market look structurally similar to an `82.7%` crash. Adding **Channel 2** ($\log(1 + (|z_i| + |z_j|)/2)$) and **Channel 3** ($\log(1 + (\max(-z_i, 0) + \max(-z_j, 0))/2)$)—standardized strictly with each training split's $(\mu, \sigma)$—restores shock amplitude and equity leverage asymmetry:

![4-Channel GAF Regime Comparison](docs/assets/gaf_4ch_regime_comparison.png)

### Faithful `8×8 → 30×30` Grad-CAM (`CIFARResNet18.layer4`)
Standard `torchvision` ResNet-18 downsamples by $32\times$, collapsing a `30×30` GAF image to `1×1` and destroying Grad-CAM spatial resolution. `CIFARResNet18` ([resnet.py](src/finsight/models/resnet.py)) uses a `3×3 stride=1` stem (no initial maxpool) and `stride=1` on `layer4` to preserve an **`8×8` spatial feature map** before bilinear upsampling to `30×30`. Grad-CAM ([gradcam.py](src/finsight/explainability/gradcam.py)) is protected by a `threading.Lock` with `try/finally` hook cleanup and is strictly bound to ResNet-18's own logits:

![Faithful ResNet-18 Grad-CAM Across Market Regimes](docs/assets/gradcam_regime_comparison.png)

*(Temporal orientation: top-left `(0, 0)` corresponds to the oldest day `t-29`; bottom-right `(29, 29)` corresponds to the most recent day `t`.)*

---

## CPU Latency Benchmarks (`scripts/benchmark_latency.py`)

Measured on CPU (`Linux x86_64`, Python `3.10`, PyTorch `2.5.1`, 20 warm-up iterations, real 31-day SPY windows):

| Serving Pipeline | Iters | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| **`@production` LogReg + White-Box Attributions** | 200 | **0.98** | **0.96** | **1.04** | **1.07** | **1,022.8** |
| `@research-vision` 4-ch ResNet-18 (forward only) | 200 | 2.92 | 2.45 | 6.02 | 6.48 | 343.0 |
| `@research-vision` 4-ch ResNet-18 + `8×8` Grad-CAM | 200 | 7.60 | 7.44 | 8.10 | 10.24 | 131.6 |
| `@research-vision` ResNet-18 + Grad-CAM + PNG | 100 | 109.30 | 103.18 | 108.75 | 247.07 | 9.1 |

All modes comfortably clear the `< 500 ms` target. Gating `include_vision_gradcam=False` by default keeps production calls **~107× faster at p50 (~230× faster at p99)**.

---

## Deployment & Quickstart

### 1. Streamlit Community Cloud (Zero-Config Live App)
The repository is ready for 1-click deployment on **Streamlit Community Cloud**:
- **Repository:** `talw98/FINSIGHT` · **Branch:** `main` · **Main file path:** `frontend/app.py`
- **Dependencies:** Automatically uses the ultra-lean root [`requirements.txt`](requirements.txt) (`streamlit`, `plotly`, `httpx`, `pandas`, `numpy` — no PyTorch or MLflow overhead, `< 120 MB` RAM).
- **Zero-Crash Standalone Fallback:** When `API_BASE_URL` is unset (default on Streamlit Cloud), the app seamlessly activates **Standalone Cloud Mode** backed by the committed 8 KB [`frontend/production_logreg_weights.json`](frontend/production_logreg_weights.json), producing bit-for-bit identical `@production` predictions (`< 1e-10` parity verified by pytest), exact white-box log-odds attributions, and live in-session drift monitoring.
- **Connecting a Remote FastAPI Backend (Optional):** Add `API_BASE_URL = "https://<your-cloud-run-or-render-url>"` to Streamlit Cloud **App Settings → Secrets** and the UI switches automatically to remote HTTP serving.

### 2. Full Local Stack with Docker Compose (`MLflow + FastAPI + Streamlit`)
```bash
# First export local artifacts once (if models/ is empty)
python scripts/export_and_register.py --config configs/volatility.yaml --skip-mlflow

# Launch MLflow (5000), FastAPI (8000), and Streamlit (8501)
docker compose up --build
```
- **Lean Backend Container (No PyTorch, ~200 MB image for 512 MB cloud tiers):**
  ```bash
  docker build -f backend/Dockerfile --build-arg INSTALL_VISION=false -t finsight-api-lean .
  docker run -p 8000:8000 -e ENABLE_RESEARCH_VISION=false -v "$(pwd)/models:/app/models:ro" finsight-api-lean
  ```

### 3. Local Development & Experiment Reproduction
```bash
pip install -e ".[all]"

# 1. Build purged datasets & run walk-forward benchmarks
python scripts/build_dataset.py --config configs/volatility.yaml
python scripts/train_phase4b.py --config configs/volatility.yaml
python scripts/evaluate_significance.py --config configs/volatility.yaml

# 2. Export local artifacts & register MLflow Model Aliases (@production & @research-vision)
python scripts/export_and_register.py --config configs/volatility.yaml

# 3. Run FastAPI backend & Streamlit frontend locally
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/app.py

# 4. Run CPU latency benchmark & regenerate README visuals
python scripts/benchmark_latency.py
python scripts/generate_readme_assets.py
```

---

## Testing & Engineering Hygiene

Every commit is verified in GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) across `ruff`, `mypy`, and **`pytest`** (covering temporal purge-gap invariants, off-by-one target alignment, GAF mathematical invariants, NumPy/PyTorch autograd parity, training–serving skew, thread-safe 8-thread Grad-CAM concurrency, MLflow alias round-trips, FastAPI drift alerts, and headless Streamlit `AppTest`):

```bash
ruff check src backend frontend scripts tests
ruff format --check src backend frontend scripts tests
mypy src backend frontend
pytest -v
```

## Repository Structure

```text
FINSIGHT_PROJECT/
├── .github/workflows/ci.yml        # Ruff, Mypy, and Pytest CI across src, backend, frontend
├── configs/                        # Validated YAML configs (direction & volatility_regime)
├── docs/assets/                    # Publication-grade static GAF, Grad-CAM, and benchmark visuals
├── src/finsight/
│   ├── data/                       # yfinance (auto_adjust=True) & purged temporal windowing
│   ├── features/                   # Vectorized 2/3/4-ch NumPy+PyTorch GAF & 22 tabular features
│   ├── models/                     # Baselines, 1D-CNN, CustomGAFCNN, CIFARResNet18, Hybrid
│   ├── training/                   # Walk-forward trainer, calibration, DeLong & block bootstrap
│   ├── explainability/             # Exact LogReg white-box attributions & thread-safe 8×8 Grad-CAM
│   └── registry/                   # MLflow Model Aliases (@production, @research-vision) + local loader
├── backend/                        # FastAPI service (/health, /predict, /encode, /metrics) & Dockerfile
├── frontend/                       # Modular HTTP-first Streamlit UI + standalone Cloud fallback & Dockerfile
├── scripts/                        # Reproducible training, significance, export, benchmark & visual CLIs
├── tests/                          # Unit, leakage, GAF-invariant, concurrency, API & AppTest suites
├── docker-compose.yml              # One-command local stack (mlflow + backend + frontend)
├── requirements.txt                # Ultra-lean Streamlit Community Cloud manifest
└── pyproject.toml                  # Package metadata, optional extras, Ruff/Mypy/Pytest config
```
