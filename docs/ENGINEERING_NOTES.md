# FinSight — Engineering Notes & Technical Journal

> **Living Document Rule:** Updated automatically at the end of every phase, experiment, or major code change with verified metrics, exact file paths, mathematical definitions, and architectural trade-offs.

**Current Status:** Phases 1 & 2 complete and verified (`26/26 pytest` passed, `88%` coverage on `src/finsight`, `ruff` & `mypy` clean). Phases 3–9 scaffolded and pending implementation.

---

## 1. Architecture & Design Decision Log (ADRs)

### ADR-001: Vectorized Pure NumPy & PyTorch GAF Encoder instead of `pyts`
- **Decision:** Implement GASF and GADF directly via vectorized trigonometric outer-product identities in `src/finsight/features/gaf.py` (`encode_gaf_numpy`, `encode_gaf_torch`, and `GAFEncoder`), dropping `pyts`.
- **Rationale (Why):**
  1. `pyts` has recurring compatibility breaks with modern NumPy 2.x, scikit-learn 1.5+, and Python 3.11/3.12+.
  2. Using $\cos(\phi_i) = \tilde{x}_i$ and $\sin(\phi_i) = \sqrt{1 - \tilde{x}_i^2}$ avoids transcendental `arccos`/`cos`/`sin` calls, runs natively on CPU or GPU, supports PyTorch autograd (with a $\sqrt{\cdot}$ endpoint gradient guard at `min=1e-15` when `requires_grad=True`), and keeps Docker images slim.
  3. Unifying offline (`transform_windows`) and online (`transform_prices`) paths inside `GAFEncoder` eliminates training–serving skew by construction.
- **Alternatives Rejected & Trade-offs:**
  - *`pyts.image.GramianAngularField`*: Rejected due to legacy dependency pin conflicts and CPU/NumPy-only execution. Trade-off: we own the ~100-line encoder implementation, mitigated by unit-testing exact numerical equivalence (`atol=1e-12`) against textbook `arccos`/`cos`/`sin` formulas in `tests/test_gaf.py`.

### ADR-002: Log-Returns + 2-Channel (GASF + GADF) Representation instead of Raw Prices
- **Decision:** Default `gaf.input_representation = "log_returns"` and `gaf.mode = "both"` (`(N, 2, W, W)` with channel 0 = GASF, channel 1 = GADF), while keeping `"prices"` and single-channel `"gasf"`/`"gadf"` configurable in `configs/default.yaml`.
- **Rationale (Why):**
  1. Raw financial prices are non-stationary ($I(1)$ random walks); per-window min-max normalization on raw prices discards volatility magnitude and mostly produces diagonal trend ramps.
  2. Daily log-returns $r_t = \ln(P_t / P_{t-1})$ are approximately stationary and additive over time.
  3. Stacking GASF ($\cos(\phi_i + \phi_j)$, symmetric correlation-like structure) and GADF ($\sin(\phi_i - \phi_j)$, skew-symmetric temporal direction/difference structure) resolves sign ambiguity on the diagonal of `[-1, 1]`-scaled GASF and mirrors multi-modality imaging.
- **Alternatives Rejected & Trade-offs:**
  - *Raw closing prices only*: Rejected as default because trend dominates shape. Trade-off: computing $W$ daily log-returns requires $W + 1$ raw closing prices (`31` prices for a `30x30` GAF image), explicitly documented in `backend/app/schemas.py`.

### ADR-003: Mandatory $W + H$ Purge Gap + Pre-Window Raw Splitting
- **Decision:** Always split the **raw price series first** and discard a mandatory purge gap of at least `W + H` untouched trading days (default `30 + 5 = 35`) between consecutive splits (chronological 70/15/15 and expanding/rolling walk-forward folds). Enforced at config validation (`src/finsight/config.py`) and runtime (`assert_no_temporal_leakage` in `src/finsight/data/windowing.py`).
- **Rationale (Why):**
  1. Generating overlapping sliding windows ($S=1$) before splitting leaks both input prices and forward $H$-day target labels across split boundaries.
  2. Removing $W + H$ untouched days guarantees zero overlap in raw prices, log-returns, and target horizons while buffering short-horizon autocorrelation.
  3. Also fixed an off-by-one bug from the original spec (`prices[i + W + H]` looked $H+1$ days ahead of `prices[i + W - 1]`); our implementation aligns decision day $t$ strictly to future day $t + H$.
- **Alternatives Rejected & Trade-offs:**
  - *Random split*: Catastrophic temporal leakage; rejected.
  - *Adjacent raw split with purge gap $= H$ only*: Prevents label overlap but leaves adjacent return windows correlated; `W + H` costs only ~2.8% of a 10-year series (70 days across two boundaries) for airtight separation.

### ADR-004: Primary Direction Task + Secondary Realized Volatility Regime Task
- **Decision:** Keep 5-day directional classification (`UP`/`DOWN`, `configs/default.yaml`) as the primary task, and add a config-driven secondary task (`configs/volatility.yaml`): 5-day realized volatility regime (`High`/`Low`), with the quantile threshold fit **strictly on the training split**.
- **Rationale (Why):**
  1. Raw daily equity 5-day direction is close to weak-form efficient (~50–54% realistic ceiling); claiming >58% accuracy / >0.60 AUC without strong tabular baselines is a red flag to quant/MLE reviewers.
  2. Realized volatility exhibits strong clustering/autocorrelation, giving GAF-CNN a genuinely learnable regime-classification benchmark alongside honest directional comparisons against Majority, Logistic Regression, LightGBM, 1D-CNN, and ResNet-18.
- **Alternatives Rejected & Trade-offs:**
  - *Exact return regression (MSE)*: Dominated by market noise; rejected.
  - *Global median volatility threshold*: Leaks future regime shifts into training labels; rejected and prevented by design (`test_volatility_regime_threshold_fit_strictly_on_train`).

### ADR-005: Adjusted Prices Enforced (`auto_adjust=True`)
- **Decision:** Enforce `auto_adjust=True` in `src/finsight/data/acquisition.py` (passing `auto_adjust=False` raises `ValueError`).
- **Rationale (Why):** Unadjusted `Close` prices create artificial single-day drops on stock splits and ex-dividend dates, corrupting both log-returns and $H$-day return labels.
- **Alternatives Rejected & Trade-offs:** Using raw `Close` + separate `Adj Close` scaling was rejected as error-prone when `yfinance` handles split/dividend adjustment directly.

### ADR-006: CIFAR-Stem ResNet-18 (Planned for Phase 3/4)
- **Decision:** Replace torchvision ResNet-18's `7x7 stride=2` conv + `3x3 stride=2` maxpool stem with a CIFAR-style `3x3 stride=1` conv (no initial maxpool) and adapt input channels (`in_channels=2` for GASF+GADF).
- **Rationale (Why):** Standard ResNet-18 downsamples by $32\times$, collapsing a `30x30` GAF image to a `1x1` feature map at `layer4`, which destroys spatial information and renders Grad-CAM meaningless. A CIFAR-style stem preserves spatial resolution ($\ge 4\times 4$ / $8\times 8$ depending on stride choices) for meaningful Grad-CAM overlays.
- **Alternatives Rejected & Trade-offs:** Upsampling `30x30` to `224x224` wastes ~55× compute on CPU for zero added signal.

### ADR-007: Pydantic JSON API Contract, Thread-Safe Grad-CAM & Dual Model Loader (Planned for Phase 5/6)
- **Decision:**
  1. Standardize `POST /predict` on a strict Pydantic v2 JSON schema (`backend/app/schemas.py`: `PredictRequest` with `prices: list[float]`, optional `ticker`, and `include_gradcam: bool = True`).
  2. Protect Grad-CAM forward/backward hooks with an explicit threading lock so concurrent FastAPI requests never corrupt shared model hook state.
  3. Use MLflow **Model Aliases** (`@production`) instead of deprecated Stages, and support `MODEL_SOURCE=mlflow|local` (`configs/default.yaml`) so Docker Compose uses MLflow Registry locally while GCP Cloud Run stays stateless and self-contained.
- **Alternatives Rejected & Trade-offs:**
  - *Raw CSV upload directly to `/predict`*: Ambiguous column parsing at the API layer; instead, the Streamlit UI parses CSVs (or fetches tickers) and sends clean JSON to FastAPI.
  - *Always-on hosted MLflow server for Cloud Run*: Unnecessary 24/7 cloud cost for a portfolio project.

---

## 2. Data & Feature Engineering Spec

### Acquisition & Configuration (`src/finsight/data/acquisition.py`, `configs/`)
| Parameter | `configs/default.yaml` | `configs/volatility.yaml` |
|---|---|---|
| Ticker(s) | `SPY` | `SPY` |
| Date range | `2010-01-01` to `2025-12-31` | `2010-01-01` to `2025-12-31` |
| Interval & adjustment | `1d`, `auto_adjust=True` (enforced) | `1d`, `auto_adjust=True` (enforced) |
| Task | `direction` (5-day UP/DOWN) | `volatility_regime` (5-day High/Low) |
| Window length $W$ | `30` log-returns (`31` raw prices) | `30` log-returns (`31` raw prices) |
| Forecast horizon $H$ | `5` trading days | `5` trading days |
| Stride $S$ | `1` trading day | `1` trading day |
| Split strategy | `chronological` (`70% / 15% / 15%`) | `walk_forward` (`expanding`, `5` folds, `756` min train, `126` val/step) |
| Mandatory purge gap | `35` days ($\ge W + H$) | `35` days ($\ge W + H$) |
| GAF encoding | `log_returns`, `mode="both"` `(2, 30, 30)`, `float32`, `eps=1e-12` | `log_returns`, `mode="both"` `(2, 30, 30)`, `float32`, `eps=1e-12` |

Cleaning guarantees in `clean_ohlcv_dataframe`: flattens `yfinance >= 0.2.40` MultiIndex columns, strips timezone info, enforces monotonic increasing `DatetimeIndex`, drops duplicate dates (`keep="last"`), and removes NaN/non-finite/non-positive `Close` rows.

### Mathematical Definitions

1. **Window & Exact Horizon Alignment (`src/finsight/data/windowing.py`):**
   - For `input_representation="log_returns"`, sample starting at raw price index $i$ consumes `prices[i : i + W + 1]`:
     - Input feature vector (length $W$): $r_k = \ln(P_k / P_{k-1})$ for $k = i+1, \dots, i+W$.
     - Decision timestamp: $t = i + W$ (last observed day).
     - Target timestamp: $t + H = i + W + H$ (strictly $H$ trading days after $t$).
   - **Leakage Invariant (`assert_no_temporal_leakage`):** Between any earlier split $A$ and later split $B$,
     $$\min(\text{input\_start\_idx}_B) - \max(\text{future\_idx}_A) - 1 \ge \text{purge\_gap} \ge W + H$$
     and $\max(\text{future\_date}_A) < \min(\text{input\_start\_date}_B)$.

2. **Label Construction:**
   - **Directional (`task="direction"`):**
     $$R_{t \to t+H} = \frac{P_{t+H} - P_t}{P_t}, \qquad y_t = \mathbb{I}(R_{t \to t+H} > \tau)$$
     where $\tau = \text{return\_threshold}$ (default `0.0`), with optional neutral-zone filtering (`|R| <= tau` dropped when `drop_neutral_zone=True`).
   - **Realized Volatility Regime (`task="volatility_regime"`):**
     $$\hat{\sigma}_{t \to t+H} = \sqrt{\frac{252}{H}\sum_{j=1}^{H} r_{t+j}^2}, \qquad y_t = \mathbb{I}(\hat{\sigma}_{t \to t+H} > q_{\text{train}})$$
     where $q_{\text{train}} = \text{Quantile}_{0.5}(\hat{\sigma}_{\text{train}})$ is fit strictly on the training split and applied unchanged to val and test.

3. **Per-Window Normalization & Flat-Window Guard (`src/finsight/features/gaf.py`):**
   - Given window $x \in \mathbb{R}^W$ with $\text{span} = \max(x) - \min(x)$:
     $$\tilde{x}_k = \begin{cases} 0 & \text{if } \text{span} \le \epsilon \quad (\epsilon = 10^{-12}) \\ \text{clip}\!\left(\dfrac{2(x_k - \min(x))}{\text{span}} - 1,\; -1,\; 1\right) & \text{otherwise} \end{cases}$$
   - Flat windows map to $\tilde{x}_k = 0 \implies \phi_k = \pi/2 \implies \text{GASF} \equiv -1,\; \text{GADF} \equiv 0$ (zero NaNs/Infs).

4. **GASF & GADF Channel Layout:**
   - Let $s_k = \sqrt{\text{clip}(1 - \tilde{x}_k^2, 0, 1)} = \sin(\phi_k) \ge 0$ (in PyTorch with `requires_grad=True`, lower-clamped at `1e-15` to prevent $\sqrt{\cdot}'(0) = \infty \to \text{NaN}$):
     - **Channel 0 (GASF, symmetric):** $\text{GASF}_{i,j} = \cos(\phi_i + \phi_j) = \tilde{x}_i \tilde{x}_j - s_i s_j \in [-1, 1]$
     - **Channel 1 (GADF, skew-symmetric, 0 diagonal):** $\text{GADF}_{i,j} = \sin(\phi_i - \phi_j) = s_i \tilde{x}_j - \tilde{x}_i s_j \in [-1, 1]$
   - Note on temporal orientation: index `(0, 0)` (top-left) corresponds to the **oldest** timesteps in the window; index `(W-1, W-1)` (bottom-right) corresponds to the **most recent** timesteps.

### Dataset Sizes & Class Distributions

#### A. Verified Synthetic Fixture Run (`tests/conftest.py`, seed=42, 600 business days, $W=30, H=5, \text{purge}=35$)
| Split | Samples | Raw Price Indices | Input Start $\to$ Future End Dates | Positive Rate (`UP`) | GAF Tensor Shape |
|---|---:|---|---|---:|---|
| Train | 336 | `0 .. 370` | `2020-01-02` $\to$ `2021-06-03` | `52.68%` | `(336, 2, 30, 30)` |
| *Purge Gap 1* | *0 (35 days)* | `371 .. 405` | `2021-06-04` $\to$ `2021-07-22` | — | — |
| Validation | 44 | `406 .. 484` | `2021-07-23` $\to$ `2021-11-10` | `75.00%` | `(44, 2, 30, 30)` |
| *Purge Gap 2* | *0 (35 days)* | `485 .. 519` | `2021-11-11` $\to$ `2021-12-29` | — | — |
| Test | 45 | `520 .. 599` | `2021-12-30` $\to$ `2022-04-20` | `44.44%` | `(45, 2, 30, 30)` |

#### B. Live Market Dataset (`SPY`, `2010-01-01` to `2025-12-31`, `scripts/build_dataset.py`)
- *Pending first live execution of `python scripts/build_dataset.py --config configs/default.yaml` and `configs/volatility.yaml` (will be populated at the start of Phase 3).*

---

## 3. Modeling & Experiment Ledger

*Phases 3 & 4 pending. Planned architecture specs and benchmark table initialized below:*

### Planned Model Lineup
1. **Majority Baseline** — Predicts training split majority class (naive directional floor).
2. **Logistic Regression** — Tabular baseline on windowed return/momentum/volatility features.
3. **LightGBM** — Gradient-boosted tabular baseline on identical engineered window features.
4. **1D-CNN** — Direct 1D convolutional network over raw `(1, 30)` log-return sequences (tests whether 2D GAF projection adds value over 1D convolutions).
5. **Custom 2D GAF-CNN** — 3–4 Conv2d + BatchNorm + ReLU + MaxPool blocks + global pooling + classifier head on `(2, 30, 30)` GASF+GADF inputs, keeping final conv feature map $\ge 7\times 7$ for Grad-CAM.
6. **CIFAR-Stem ResNet-18** — Modified `3x3 stride=1` stem (no initial maxpool), `in_channels=2`, adapted for `30x30` GAF inputs.

### Experiment Benchmark Table (Held-Out / Walk-Forward Out-of-Sample)
| Task | Model | Params | ROC-AUC | F1 | Accuracy | Brier Score | Net Sharpe (10 bps) | MLflow Run / Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `direction` | Majority Baseline | 0 | — | — | — | — | — | Pending Phase 3 |
| `direction` | Logistic Regression | — | — | — | — | — | — | Pending Phase 3 |
| `direction` | LightGBM | — | — | — | — | — | — | Pending Phase 3 |
| `direction` | 1D-CNN | — | — | — | — | — | — | Pending Phase 3 |
| `direction` | Custom 2D GAF-CNN | — | — | — | — | — | — | Pending Phase 3 |
| `direction` | CIFAR-Stem ResNet-18 | — | — | — | — | — | — | Pending Phase 4 |
| `volatility_regime` | Majority / Tabular / GAF-CNN | — | — | — | — | — | — | Pending Phase 3/4 |

---

## 4. Serving, MLOps & Testing

### API Contracts Implemented (`backend/app/schemas.py`)
- `POST /predict`:
  - Request (`PredictRequest`): `prices: list[float]` (min length 3, strictly finite & positive; `W + 1` prices for `log_returns`), `ticker: str | None`, `include_gradcam: bool = True`.
  - Response (`PredictResponse`): `task`, `label`, `label_id`, `confidence`, `probabilities`, `latency_ms`, `model_version`, `gradcam_image_base64: str | None`.
- `POST /encode`: `EncodeRequest(prices, mode)` $\to$ `EncodeResponse(shape, mode, gaf_image_base64)`.
- `GET /health`: `HealthResponse(status, model_source, model_version, task)`.
- *FastAPI routes, thread-safe Grad-CAM locking, MLflow `@production` alias loading, drift telemetry (`/metrics`), and CPU latency benchmarks (`p50`/`p95`/`p99`) will be implemented and recorded in Phases 5–6.*

### Quality Gate & `pytest` Invariant Suite (Last Run: Phases 1 & 2)
- **Tooling status:**
  - `ruff check src backend frontend scripts tests`: **All checks passed**
  - `ruff format --check src backend frontend scripts tests`: **21 files already formatted**
  - `mypy src backend`: **Success: no issues found in 13 source files**
  - `pytest -v --cov=finsight`: **26 passed in 3.19s**, **88% total coverage** (`config.py` 97%, `windowing.py` 88%, `gaf.py` 88%, `acquisition.py` 77%)
  - CI pipeline configured in `.github/workflows/ci.yml` to run all four checks on every push/PR to `main`.

| Test File | Test / Invariant | Bug Prevented |
|---|---|---|
| `tests/test_config.py` | YAML loading + `purge_gap < W + H` & split-ratio rejection | Silent misconfiguration causing temporal overlap or invalid split fractions |
| `tests/test_config.py` | `PredictRequest` finite positive price validation | NaN, Inf, or negative prices crashing log-returns at inference time |
| `tests/test_acquisition.py` | `auto_adjust=True` enforcement + MultiIndex flattening + dedup/sort + cache | Split/dividend price jumps, `yfinance >= 0.2.40` MultiIndex column bugs, unsorted/duplicate dates |
| `tests/test_windowing.py` | `test_exact_horizon_alignment_fixes_off_by_one_for_prices_and_log_returns` | Original spec's off-by-one bug (`price[t + H + 1]` instead of `price[t + H]`) |
| `tests/test_windowing.py` | `test_chronological_split_enforces_mandatory_purge_gap` & `test_assert_no_temporal_leakage_catches_overlapping_splits` | Overlapping sliding windows or target horizons leaking future prices across train/val/test |
| `tests/test_windowing.py` | `test_walk_forward_splits_enforce_purge_gap_and_mode` (`expanding` & `rolling`) | Broken rolling/expanding fold boundaries or missing purge buffer between folds |
| `tests/test_windowing.py` | `test_volatility_regime_threshold_fit_strictly_on_train` | Target-threshold look-ahead leakage when classifying High/Low realized volatility regimes |
| `tests/test_gaf.py` | `test_gaf_matches_explicit_trigonometric_definition` & `test_gaf_mathematical_invariants` | Formula sign errors; verifies symmetry (GASF), skew-symmetry & zero diagonal (GADF), `[-1, 1]` bounds, and positive affine invariance |
| `tests/test_gaf.py` | `test_flat_window_division_by_zero_guard_numpy_and_torch` | `0 / 0 = NaN` crash on constant/flat windows |
| `tests/test_gaf.py` | `test_numpy_and_torch_parity_and_autograd` | Drift between NumPy and PyTorch implementations; caught and fixed `sqrt'(0) = inf -> NaN` autograd bug at normalized endpoints `±1` |
| `tests/test_gaf.py` | `test_training_serving_skew_zero` | Any discrepancy between offline pre-windowed training tensors and online raw-price serving tensors (verified bitwise equal) |

---

## 5. Conceptual Recap (Plain-English Walkthrough)

### Phases 1 & 2 — Foundation, Leak-Proof Data Pipeline & Vectorized GAF Encoder
- **What we built:** A clean, Git-initialized Python package (`src/finsight/`) with config validation (`configs/`), market data acquisition (`acquisition.py`), leak-proof temporal windowing (`windowing.py`), a pure NumPy/PyTorch Gramian Angular Field encoder (`gaf.py`), Pydantic API schemas (`backend/app/schemas.py`), and GitHub Actions CI.
- **Why we fixed the spec before coding:** We caught three critical flaws early—an off-by-one target index bug ($H+1$ instead of $H$), boundary overlap leakage across train/val/test windows, and unrealistic alpha expectations on raw daily closing prices—and resolved all three directly in code and tests.
- **How the data flows without leaking:** We fetch split/dividend-adjusted prices (`auto_adjust=True`), split the raw series chronologically **first**, throw away a mandatory `W + H = 35`-day purge buffer between splits, and only *then* build overlapping `30`-day log-return windows (`31` raw prices $\to$ `30` returns) paired with exact `5`-day forward labels (`direction` or `volatility_regime`). For volatility regime, the High/Low cutoff is learned strictly on the training split.
- **How a 1D return sequence becomes a 2D image:** Each 30-day return window is min-max scaled independently to $[-1, 1]$ (with flat windows safely mapped to `0`), interpreted as polar angles $\phi_i = \arccos(\tilde{x}_i)$, and turned into two $30 \times 30$ channels via fast outer-product math: **GASF** ($\cos(\phi_i + \phi_j)$, symmetric correlations) and **GADF** ($\sin(\phi_i - \phi_j)$, skew-symmetric temporal transitions).
- **Zero training–serving skew:** Both offline dataset generation and future FastAPI inference share the exact same `GAFEncoder` class—verified by a test asserting bitwise-identical `(2, 30, 30)` float32 tensors from raw prices vs. pre-windowed returns.
- **Real bug our tests already caught:** Our PyTorch autograd test immediately exposed a subtle `NaN` gradient caused by $\frac{d}{du}\sqrt{u}\big|_{u=0} = \infty$ at the window min/max points where $\tilde{x} = \pm 1$; we added a `1e-15` lower clamp when autograd is active so inference stays exact and backprop stays finite.
- **Where we stand:** Every mathematical invariant, leakage guard, linter (`ruff`), strict type checker (`mypy`), and test (`26/26 pytest`, 88% coverage) is green—giving us a rock-solid, interview-defensible foundation for Phase 3 (baselines & CNN modeling).
