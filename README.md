# FinSight: Financial Volatility Regime Forecasting & GAF-CNN Applied AI Platform

[![CI](https://github.com/talw98/FINSIGHT/actions/workflows/ci.yml/badge.svg)](https://github.com/talw98/FINSIGHT/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![MLflow](https://img.shields.io/badge/MLflow-Model%20Aliases-0194E2)
![Tests](https://img.shields.io/badge/tests-91%20passed-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

**FinSight** is an end-to-end **Applied AI & ML Engineering** system combining empirical Computer Vision research on financial time series with production model serving. It investigates whether **2D Computer Vision representations of 1D financial sequences (Gramian Angular Fields + CNNs / ResNet-18 + Grad-CAM)** outperform classical tabular baselines, and applies statistical hypothesis testing to **promote the validated winner to production** with leak-proof validation, faithful explainability, live drift telemetry, and sub-millisecond CPU serving.

---

## Executive Summary

- **Empirical Research Finding:** Diagnosed why standard 2-channel GAF (`GASF + GADF`) fails on financial volatility (`0.5158–0.5615` walk-forward AUC) due to strict per-window scale invariance, then engineered a leak-free **4-channel `both_shock` representation** (`log1p` magnitude + asymmetric downside shock) that boosted a compact 700K-parameter `CIFARResNet18` by **+23.6 AUC points** (`0.5615 → 0.7974 ± 0.0469` mean per-fold AUC across 2015–2025, with modest single-fold lifts on certain stress folds such as the 2022 bear market, while Logistic Regression won decisively overall).
- **Formal Statistical Verdict (DeLong & Block Bootstrap):** Across **6 disjoint expanding walk-forward folds (`2,310` OOS SPY windows, 2015–2025)** with mandatory **`35`-day (`W + H`) purge gaps**, paired **DeLong** tests and a **2,000-replicate 20-day contiguous block bootstrap** showed that a **23-parameter L2 Logistic Regression** achieves significantly stronger **pooled cross-regime calibration and ranking** (**`0.8240` pooled AUC**, **`0.1680` Brier**, **`p < 0.0001`** vs. ResNet-18; `p = 0.026` AUC and `p = 0.009` Brier vs. LightGBM).
- **Parsimony-First Production Architecture:** The streamlined live **Streamlit Community Cloud** app serves **`@production` Logistic Regression** (`0.96 ms` p50 CPU, exact white-box log-odds attributions, live `±3σ` / `[q05, q95]` drift monitoring, `< 120 MB` RAM via an 8 KB pure-NumPy standalone fallback when `API_BASE_URL` is unset). All **4-channel GAF, `CIFARResNet18`, thread-safe `8×8` Grad-CAM, and MLflow `@research-vision` alias** components remain cleanly decoupled and fully tested in `src/` and `backend/` behind `ENABLE_RESEARCH_VISION=true|false`.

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

    subgraph Serving["Serving & Monitoring (backend/)"]
        REG -->|"MODEL_SOURCE=mlflow|local"| API["FastAPI Backend<br/>/health /predict /encode /metrics"]
        API --> DRIFT["Rolling Drift Monitor<br/>±3σ Z-Score & [q05, q95]"]
        API -->|"ENABLE_RESEARCH_VISION=true"| CAM["Thread-Safe 8×8 Grad-CAM<br/>(threading.Lock + layer4)"]
    end

    subgraph UI["Live Streamlit App (frontend/)"]
        APP["2-Tab Production UI<br/>Forecast + Drift Telemetry"]
        APP -->|"HTTP (API_BASE_URL)"| API
        APP -.->|"Cloud Fallback (Pure NumPy)"| EMB["Embedded 8 KB JSON<br/>(@production Weights)"]
    end
```

---

## 1. Research Rationale: Why Computer Vision for 1D Financial Time Series?

Financial risk regimes depend not only on aggregated summary statistics (such as 30-day standard deviation), but also on **temporal structure across lags**: how an early selloff interacts with subsequent rebounds, whether volatility shocks cluster near the end of a window, and whether downside jumps trigger persistent turbulence.

- **Core Hypothesis:** Transforming a 30-day rolling log-return sequence into a **`30×30` Gramian Angular Field (GAF)** matrix maps 1D temporal order onto a 2D spatial grid where pixel `(i, j)` directly encodes the pairwise interaction between trading days `i` and `j`.
- **Why 2D Convolutions?** Unlike standard 1D convolutional kernels (which only couple locally adjacent days `t, t-1, t-2`) or collapsed tabular summaries, 2D spatial filters operating on a `30×30` GAF matrix have direct receptive-field access to **non-local pairwise lag correlations** across the entire lookback horizon. This bridges established Computer Vision backbones and spatial explainability (Grad-CAM) into financial time-series regime classification.

---

## 2. Mathematical Formulation & Iterative Channel Engineering (`2-ch → 3-ch → 4-ch`)

Rather than relying on `pyts` (which has recurring NumPy 2.x / scikit-learn compatibility breaks and CPU-only execution), FinSight implements a pure vectorized **NumPy + PyTorch** GAF encoder ([`src/finsight/features/gaf.py`](src/finsight/features/gaf.py)) with flat-window division-by-zero guards and autograd endpoint stability.

### 2.1 Exact Trigonometric Formulation (Channels 0 & 1)

Given `31` consecutive split/dividend-adjusted closing prices $`P_0, \dots, P_{30}`$, we compute `W = 30` stationary daily log-returns $`r_k = \ln(P_k / P_{k-1})`$. Each window $`x = (r_1, \dots, r_{30})`$ is independently min-max scaled to `[-1, 1]` (with flat windows where $`\text{span} \le 10^{-12}`$ safely mapped to $`\tilde{x}_k = 0`$ and $`\phi_k = \pi / 2`$):

$$
\tilde{x}_k = \frac{2\big(x_k - \min(x)\big)}{\max(x) - \min(x)} - 1 \in [-1, 1], \qquad \phi_k = \arccos(\tilde{x}_k) \in [0, \pi]
$$

Using $`\cos(\phi_k) = \tilde{x}_k`$ and $`\sin(\phi_k) = \sqrt{1 - \tilde{x}_k^2} \ge 0`$, the Gramian Angular Summation Field (**GASF**) and Gramian Angular Difference Field (**GADF**) reduce to exact, fast outer-product identities:

$$
\text{GASF}_{i,j} = \cos(\phi_i + \phi_j) = \tilde{x}_i \tilde{x}_j - \sqrt{1 - \tilde{x}_i^2}\sqrt{1 - \tilde{x}_j^2} \in [-1, 1] \quad (\text{symmetric})
$$

$$
\text{GADF}_{i,j} = \sin(\phi_i - \phi_j) = \sqrt{1 - \tilde{x}_i^2}\tilde{x}_j - \tilde{x}_i\sqrt{1 - \tilde{x}_j^2} \in [-1, 1] \quad (\text{skew-symmetric, 0 diagonal})
$$

### 2.2 Diagnosing the Scale-Invariance Failure ("Ant vs. Elephant" Problem)

In Phase 3 & Phase 4 ablations, standard **2-channel GAF (`GASF + GADF`) collapsed to near-random performance** on volatility regime classification (`0.5158` WF AUC for Custom 2D CNN; `0.5615` for `CIFARResNet18`). The mathematical root cause is **exact positive scale invariance**:

$$
\text{GAF}(a \cdot x + b) = \text{GAF}(x) \quad \forall\, a > 0,\; b \in \mathbb{R}
$$

Because per-window min-max normalization stretches every window onto `[-1, 1]`, a calm `3.5%` annualized-volatility bull market ("an ant") and an `82.7%` COVID crash ("an elephant") receive identical pixel intensity ranges in Channels 0 and 1, completely erasing return swing amplitude.

### 2.3 Domain-Driven 4-Channel Fix (`mode="both_shock"`)

To restore amplitude without introducing look-ahead leakage, we standardize daily log-returns strictly using each training fold's scalar mean and standard deviation:

$$
z_k = \frac{r_k - \mu_{\text{train}}}{\sigma_{\text{train}}}
$$

We then stack two additional pairwise spatial channels onto `(GASF, GADF)`:

**Channel 2: Non-Saturating Log-Magnitude (`log1p`)**

$$
M_{i,j} = \log\!\left(1 + \frac{|z_i| + |z_j|}{2}\right) \ge 0
$$

This replaces Phase 4's bounded `tanh` magnitude channel (`mode="both_mag"`, `0.7892` WF AUC) so extreme `5σ–8σ` crisis days do not saturate against moderate `2σ` chop.

**Channel 3: Asymmetric Downside Shock (Financial Leverage Effect)**

$$
D_{i,j} = \log\!\left(1 + \frac{\max(-z_i, 0) + \max(-z_j, 0)}{2}\right) \ge 0
$$

This isolates negative return shocks to capture the empirical **equity leverage effect**, where downside drawdowns trigger far stronger forward volatility clustering than rallies of equal magnitude.

![4-Channel GAF Regime Comparison](docs/assets/gaf_4ch_regime_comparison.png)

**Ablation & Iterative Refinement Result:** In a controlled single-variable ablation holding the `bc=32` `CIFARResNet18` architecture fixed, adding Channel 2 (`2-ch → 3-ch`) lifted mean 6-fold walk-forward ROC-AUC by **+22.8 points** (`0.5615 → 0.7892 ± 0.0453`). A subsequent **iterative refinement** combining 4-channel `both_shock` GAF, a 4× smaller **`base_channels=16`** backbone (`700,578` params), and purged inner-val temperature scaling (`T = 2.67`, threshold `0.49`) reached **`0.7974 ± 0.0469`** mean fold AUC, matching LightGBM's Brier (`0.1821`), beating LightGBM's F1 (`0.7177` vs. `0.7071`), and showing modest single-fold lifts on certain stress folds (such as the 2022 bear market fold), while Logistic Regression won decisively overall on pooled out-of-sample AUC and calibration.

### 2.4 Why CIFAR-Stem ResNet-18 Preserves Faithful `8×8` Grad-CAM

Standard `torchvision` ResNet-18 downsamples by `32×` (`7×7 stride=2` conv + `3×3 stride=2` maxpool + 4 residual stages), collapsing a `30×30` GAF image down to a **`1×1` feature map** before global pooling, which destroys spatial localization and renders Grad-CAM unusable.

[`CIFARResNet18`](src/finsight/models/resnet.py) replaces the stem with a **`3×3 stride=1` convolution (no initial maxpool)** and keeps **`stride=1` in `layer4`**, preserving an **`8×8` spatial feature map** (`30×30 → 30×30 → 15×15 → 8×8 → 8×8`) before bilinear upsampling to `30×30`. [`ThreadSafeGradCAM`](src/finsight/explainability/gradcam.py) guards hook registration, forward/backward passes, and `try/finally` hook cleanup with a `threading.Lock` (verified under an 8-thread, 24-job `ThreadPoolExecutor` concurrency stress test) and renders headless PNG overlays via Matplotlib's thread-safe OO `FigureCanvasAgg`:

![Faithful ResNet-18 Grad-CAM Across Market Regimes](docs/assets/gradcam_regime_comparison.png)

*(Temporal orientation across all GAF & Grad-CAM figures: top-left `(0, 0)` corresponds to the oldest trading day `t-29`; bottom-right `(29, 29)` corresponds to the most recent trading day `t`. Grad-CAM maps strictly reflect ResNet-18's own calibrated `layer4` logits.)*

---

## 3. Target Selection & Zero-Leakage Protocol: Volatility Regime vs. 5-Day Direction

Every sample maps a **30-day lookback window** (`W = 30` daily log-returns from `31` `yfinance auto_adjust=True` closing prices) to a **5-trading-day forward horizon** (`H = 5`, exact `t → t + H` indexing, fixing an off-by-one bug from the original specification).

For the `volatility_regime` task, 5-day forward annualized realized volatility is computed strictly from future daily log-returns:

$$
\hat{\sigma}_{t \to t+5} = \sqrt{\frac{252}{5}\sum_{j=1}^{5} r_{t+j}^2}
$$

Samples are binarized as `HIGH_VOL` (`1`) vs. `LOW_VOL` (`0`) against the 50th percentile fit **strictly on each training split** (`11.60%` annualized on the full production split).

### Leak-Proof Validation Guarantees ([`windowing.py`](src/finsight/data/windowing.py), [`walk_forward.py`](src/finsight/training/walk_forward.py))
1. **Split Raw Prices First + Mandatory `W + H = 35`-Day Purge Gap:** Raw daily series are partitioned chronologically *before* sliding windows are generated, discarding `35` untouched trading days between every split boundary (`assert_no_temporal_leakage` verified at runtime and in `pytest`).
2. **Purged Inner Early-Stopping & Calibration Tail:** Inside every expanding walk-forward fold, early stopping, temperature scaling (`T`), and F1 decision thresholds are fit strictly on a purged 15% tail inside `fold.train`, with zero peeking at outer test folds.
3. **Train-Only Scaling & Thresholds:** Both the volatility median cutoff and the GAF Channel 2–3 return standardization statistics are fit strictly on training data and applied unchanged to validation and test splits.

### Why Volatility Clustering Beats Short-Horizon Direction

| Task (`SPY`, 2015–2025, 6 Disjoint Expanding Folds, `N = 2,310`) | Best Model | Walk-Forward ROC-AUC | Empirical Explanation |
|---|---|---:|---|
| **5-Day Direction (`UP` / `DOWN`)** | Logistic Regression | `0.5252 ± 0.0380` | Liquid daily index returns closely approximate weak-form efficiency (near-random-walk); naive "always UP" gets 62–66% accuracy purely from secular bull drift. |
| **5-Day Realized Volatility Regime (`HIGH_VOL` / `LOW_VOL`)** | LightGBM / LogReg / 4-ch ResNet-18 | **`0.7974 – 0.8076`** (`0.8240` pooled) | **Volatility clustering** (calm regimes follow calm; turbulent shocks cluster) creates a persistent, strongly learnable out-of-sample regime signal. |

---

## 4. Walk-Forward Results, Statistical Significance & Production Promotion

![FinSight Walk-Forward Benchmark and Parsimony Verdict](docs/assets/walk_forward_benchmark.png)

### 4.1 Six-Fold Expanding Walk-Forward Ablation (`SPY`, 2015–2025, `N = 2,310` OOS Windows)

| Model | Params | WF ROC-AUC (mean±std) | WF F1 (mean±std) | WF Acc (mean±std) | WF Brier (mean±std) | Net Sharpe (10 bps)* |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 1 | `0.5000 ± 0.0000` | `0.2265 ± 0.3516` | `0.4996 ± 0.1723` | `0.2536 ± 0.0074` | `0.942 ± 0.806` |
| Custom 2D GAF-CNN (`2-ch`) | 101,570 | `0.5158 ± 0.0841` | `0.3643 ± 0.2319` | `0.5048 ± 0.0418` | `0.2691 ± 0.0197` | `1.067 ± 0.529` |
| CIFAR-ResNet-18 (`2-ch`) | 2,795,266 | `0.5615 ± 0.0777` | `0.3975 ± 0.1886` | `0.5385 ± 0.1021` | `0.2987 ± 0.0663` | `0.971 ± 0.510` |
| Custom 2D GAF-CNN (`3-ch`) | 101,858 | `0.7153 ± 0.1152` | `0.6000 ± 0.1984` | `0.6784 ± 0.1121` | `0.2182 ± 0.0704` | `0.848 ± 0.835` |
| Trailing 30d Vol Persistence (heuristic) | 0 | `0.7439 ± 0.0490` | `0.7044 ± 0.0625` | `0.6797 ± 0.0927` | `0.2001 ± 0.0249` | `0.570 ± 1.079` |
| Trailing 5d Vol Persistence (heuristic) | 0 | `0.7561 ± 0.0484` | `0.7022 ± 0.0948` | `0.7208 ± 0.0574` | `0.1934 ± 0.0207` | `0.400 ± 1.512` |
| 1D-CNN (Raw Log-Returns) | 20,994 | `0.7860 ± 0.0604` | `0.6939 ± 0.1173` | `0.7416 ± 0.0486` | `0.1822 ± 0.0245` | `0.864 ± 0.861` |
| CIFAR-ResNet-18 (`3-ch`, `bc=32`) | 2,795,554 | `0.7892 ± 0.0453` | `0.6526 ± 0.1177` | `0.7312 ± 0.0743` | `0.1909 ± 0.0487` | `0.689 ± 0.907` |
| **CIFAR-ResNet-18 (`4-ch shock`, `bc=16 + Cal`)** *(Research)* | **700,578** | **`0.7974 ± 0.0469`** | `0.7177 ± 0.1175` | `0.6952 ± 0.0752` | `0.1821 ± 0.0318` | `0.380 ± 0.844` |
| **Logistic Regression (`22 tabular`)** *(Production)* | **23** | `0.8045 ± 0.0395` | **`0.7259 ± 0.0783`** | **`0.7481 ± 0.0595`** | **`0.1680 ± 0.0273`** | `0.525 ± 1.582` |
| LightGBM (`22 tabular`) | ~1,993 | **`0.8076 ± 0.0453`** | `0.7071 ± 0.1350` | `0.7121 ± 0.0744` | `0.1821 ± 0.0289` | `0.446 ± 0.468` |

*\*Note on `Net Sharpe (10 bps)`: Because `volatility_regime` forecasts market turbulence rather than return direction, `Net Sharpe` evaluates a simple risk-off overlay (stay long SPY when predicted `LOW_VOL`, move to cash when predicted `HIGH_VOL`, rebalanced every 5 days with 10 bps turnover cost). Sitting in cash during volatile rebounds lowers Sharpe in strong bull regimes and does not indicate a weak volatility forecast. Also note that `Logistic Regression` beats the 0-parameter `Trailing 5d Vol Persistence` heuristic (`0.7908` pooled AUC) by +4.8 WF AUC points (paired DeLong `p < 0.0001`, 20-day block bootstrap `p = 0.0070` AUC and `p < 0.0001` Brier), confirming genuine multi-feature lift beyond simple volatility persistence.*

### 4.2 Formal Paired Significance Tests ([`scripts/evaluate_significance.py`](scripts/evaluate_significance.py))

To account for overlapping 5-day horizons and serial return autocorrelation, we evaluated pooled OOS predictions (`N = 2,310`) and strictly non-overlapping 5-day intervals (`N = 462`) using exact **paired DeLong** tests and a **2,000-replicate contiguous block bootstrap** (`block_size = 20` trading days):

| Comparison (`A` vs `B`) | Pooled DeLong ΔAUC (`p`) | Non-Overlap 5d DeLong ΔAUC (`p`) | Block Bootstrap ΔAUC [95% CI] (`p`) | Block Bootstrap ΔBrier (`p`) | Verdict |
|---|---|---|---|---|---|
| ResNet-18 vs **LogReg** | `-0.0712` (`z = -8.06`, **`p < 0.0001`**) | `-0.0925` (`z = -4.72`, **`p < 0.0001`**) | `-0.0712 [-0.1100, -0.0365]` (**`p < 0.0001`**) | `+0.0333` (**`p < 0.0001`**) | **LogReg decisively wins** |
| ResNet-18 vs **LightGBM** | `-0.0463` (`z = -5.18`, **`p < 0.0001`**) | `-0.0736` (`z = -3.69`, `p = 0.0002`) | `-0.0463 [-0.0817, -0.0130]` (`p = 0.0070`) | `+0.0193` (`p = 0.0140`) | **LightGBM wins** |
| **LogReg** vs LightGBM | **`+0.0248`** (`z = +4.45`, **`p < 0.0001`**) | `+0.0190` (`z = +1.53`, `p = 0.1260`) | **`+0.0248 [+0.0034, +0.0488]`** (`p = 0.0260`) | **`-0.0140`** (`p = 0.0090`) | **LogReg wins pooled & Brier** |
| **LogReg** vs Trailing 30d Persistence | **`+0.0438`** (`z = +5.31`, **`p < 0.0001`**) | **`+0.0541`** (`z = +2.88`, `p = 0.0040`) | **`+0.0438 [+0.0092, +0.0806]`** (`p = 0.0150`) | **`-0.0321`** (**`p < 0.0001`**) | **LogReg decisively wins** |
| **LogReg** vs Trailing 5d Persistence | **`+0.0331`** (`z = +4.36`, **`p < 0.0001`**) | **`+0.0364`** (`z = +2.16`, `p = 0.0310`) | **`+0.0331 [+0.0103, +0.0576]`** (`p = 0.0070`) | **`-0.0254`** (**`p < 0.0001`**) | **LogReg decisively wins** |

### 4.3 Engineering Discipline & Parsimony: Why Only `@production` Logistic Regression Runs in the Live UI

A common ML portfolio antipattern is forcing a 700K-parameter deep vision model into a live web app simply because deep learning sounds flashier, even after formal out-of-sample significance testing disproves its advantage. FinSight intentionally follows **production ML engineering parsimony**:

1. **Superior Cross-Regime Calibration (`p < 0.0001`):** Logistic Regression's convex 23-parameter fit remained globally calibrated across all 6 market regimes (`0.8240` pooled AUC > `0.8045` mean-of-folds, `0.1680` Brier, zero random-seed variance), whereas `CIFARResNet18` dropped to `0.7528` pooled AUC (`0.2013` Brier) due to cross-fold probability drift.
2. **Lower CPU Inference Latency:** Serving `@production` Logistic Regression with white-box attributions runs in **`0.96 ms` p50 (`1.07 ms` p99, `1,023 req/s`)**, which is **~2.5× faster** than pure ResNet-18 forward inference (`2.45 ms` p50; `~6×` at p99) and **~7.7× faster** than ResNet-18 + `8×8` Grad-CAM (`7.44 ms` p50). Avoiding server-side Matplotlib PNG rendering (`103.2 ms` p50) removes ~93% of visual-mode overhead.
3. **100% Faithful White-Box Explainability:** Every live prediction exposes an exact additive log-odds audit table (verified to `< 1e-8` against `decision_function`). We never misattribute a neural network's Grad-CAM heatmap to a linear model's forecast.
4. **Zero-OOM Cloud Deployment:** Keeping the live Streamlit Community Cloud UI focused on `@production` + Live Drift Telemetry lets the public app run in **`< 120 MB` RAM** using an 8 KB pure-NumPy standalone fallback ([`frontend/production_logreg_weights.json`](frontend/production_logreg_weights.json)) with zero PyTorch container bloat. Meanwhile, the entire GAF + `CIFARResNet18` + thread-safe Grad-CAM stack stays cleanly decoupled in `src/`, `backend/`, and MLflow (`@research-vision`, `ENABLE_RESEARCH_VISION=true|false`) for offline research and API diagnostics.

Exact additive log-odds decomposition used for `@production` white-box attributions:

$$
\text{logit}(x) = \beta_0 + \sum_{i=1}^{22} \beta_i \tilde{x}_i, \qquad P(\text{HIGH VOL} \mid x) = \frac{1}{1 + e^{-\text{logit}(x)}}
$$

---

## 5. CPU Latency Benchmarks ([`scripts/benchmark_latency.py`](scripts/benchmark_latency.py))

Measured on CPU (`Linux x86_64`, Python `3.10`, PyTorch `2.5.1`, 20 warm-up iterations, real 31-day SPY windows):

| Serving Pipeline | Iters | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| **`@production` LogReg + White-Box Attributions** | 200 | **0.98** | **0.96** | **1.04** | **1.07** | **1,022.8** |
| `@research-vision` 4-ch ResNet-18 (forward only) | 200 | 2.92 | 2.45 | 6.02 | 6.48 | 343.0 |
| `@research-vision` 4-ch ResNet-18 + `8×8` Grad-CAM | 200 | 7.60 | 7.44 | 8.10 | 10.24 | 131.6 |
| `@research-vision` ResNet-18 + Grad-CAM + PNG | 100 | 109.30 | 103.18 | 108.75 | 247.07 | 9.1 |

All modes clear the `< 500 ms` CPU target; Matplotlib PNG rendering accounts for ~93% of visual-mode latency, validating the opt-in `include_vision_gradcam=False` API default.

---

## 6. Deployment & Quickstart

### Option A: Streamlit Community Cloud (Zero-Config Live App)
- **Repository:** `talw98/FINSIGHT` · **Branch:** `main` · **Main file path:** `frontend/app.py`
- **Dependencies:** Auto-installs from the lean root [`requirements.txt`](requirements.txt) (`streamlit`, `plotly`, `httpx`, `pandas`, `numpy`, `< 120 MB` RAM).
- **Standalone Fallback:** When `API_BASE_URL` is unset (default on Streamlit Cloud), `frontend/app.py` automatically runs [`StandaloneProductionEngine`](frontend/standalone_engine.py) backed by the committed 8 KB [`frontend/production_logreg_weights.json`](frontend/production_logreg_weights.json) (verified `< 1e-10` parity with scikit-learn `@production`), serving real forecasts, white-box log-odds attributions, and live session drift monitoring across 4 bundled historical SPY windows ([`frontend/sample_windows.json`](frontend/sample_windows.json)) or user-uploaded CSVs.
- **Remote FastAPI Mode (Optional):** Set `API_BASE_URL = "https://<your-cloud-run-or-render-url>"` in Streamlit Cloud **Secrets** to switch automatically to remote HTTP serving.

### Option B: Full Local Stack via Docker Compose (`MLflow + FastAPI + Streamlit`)
```bash
# 1. Export local artifacts once (if models/ is empty)
python scripts/export_and_register.py --config configs/volatility.yaml --skip-mlflow

# 2. Launch MLflow (5000), FastAPI (8000), and Streamlit (8501)
docker compose up --build
```
- **Lean Backend Container (No PyTorch, ~200 MB image for 512 MB cloud tiers):**
  ```bash
  docker build -f backend/Dockerfile --build-arg INSTALL_VISION=false -t finsight-api-lean .
  docker run -p 8000:8000 -e ENABLE_RESEARCH_VISION=false -v "$(pwd)/models:/app/models:ro" finsight-api-lean
  ```

### Option C: Local Development & Experiment Reproduction
```bash
pip install -e ".[all]"

# 1. Build purged datasets & run walk-forward benchmarks + significance tests
python scripts/build_dataset.py --config configs/volatility.yaml
python scripts/train_phase4b.py --config configs/volatility.yaml
python scripts/evaluate_significance.py --config configs/volatility.yaml

# 2. Export local artifacts & register MLflow Model Aliases (@production & @research-vision)
python scripts/export_and_register.py --config configs/volatility.yaml

# 3. Run FastAPI backend & Streamlit frontend locally
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/app.py

# 4. Run CPU latency benchmark & regenerate static README visuals
python scripts/benchmark_latency.py
python scripts/generate_readme_assets.py
```

---

## 7. Testing & Engineering Hygiene

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforces `ruff`, `mypy src backend frontend`, and **`91` `pytest` tests** on every push/PR, including ML-specific invariant tests:
- **Zero-Leakage & Alignment Tests:** Verifies exact `t → t + H` indexing, mandatory `35`-day purge gaps (outer + inner early-stopping splits), and train-only volatility thresholds.
- **GAF & Autograd Invariants:** Verifies explicit trig equivalence, symmetry/skew-symmetry, flat-window stability, non-saturating 4-ch shock properties, NumPy/PyTorch parity, and finite endpoint gradients.
- **Concurrency & Skew Invariants:** Proves thread-safe Grad-CAM across 8 concurrent threads (zero hook leaks or race conditions), bitwise training-serving feature/GAF equality across FastAPI, `< 1e-10` standalone-vs-sklearn parity, and headless Streamlit `AppTest` flows.

```bash
ruff check src backend frontend scripts tests
ruff format --check src backend frontend scripts tests
mypy src backend frontend
pytest -v
```

---

## Repository Structure

```text
FINSIGHT_PROJECT/
├── .github/workflows/ci.yml        # Ruff, Mypy, and 91-test Pytest CI across src, backend, frontend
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
├── frontend/                       # Modular HTTP-first Streamlit UI + 8 KB standalone fallback & Dockerfile
├── scripts/                        # Reproducible training, significance, export, benchmark & visual CLIs
├── tests/                          # Unit, leakage, GAF-invariant, concurrency, API & AppTest suites
├── docker-compose.yml              # One-command local stack (mlflow + backend + frontend)
├── requirements.txt                # Ultra-lean Streamlit Community Cloud manifest
└── pyproject.toml                  # Package metadata, optional extras, Ruff/Mypy/Pytest config
```
