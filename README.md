# FinSight

End-to-end machine learning system for financial time-series classification using **Gramian Angular Fields (GAF)** and **Convolutional Neural Networks (CNNs)**.

## Architecture Highlights
- **Tasks**: Primary 5-day directional classification (`UP`/`DOWN`) with config switch (`configs/volatility.yaml`) for 5-day realized volatility regime (`High`/`Low`).
- **Leak-Proof Data Pipeline**: `yfinance` (`auto_adjust=True`), exact $t \to t+H$ label alignment, and chronological 70/15/15 or expanding/rolling walk-forward validation with a mandatory $W + H$ purge gap.
- **Vectorized GAF Encoder**: Pure NumPy & PyTorch GASF / GADF / 2-channel GASF+GADF encoding on log-returns with flat-window division-by-zero guards.
- **Serving & MLOps**: Pydantic-validated FastAPI JSON contract (`POST /predict` with optional `include_gradcam`), MLflow Model Aliases (`@production`), and `MODEL_SOURCE=mlflow|local` for stateless Cloud Run deployments.

## Project Layout
```text
FINSIGHT_PROJECT/
├── configs/           # YAML experiment configs (direction & volatility regime)
├── src/finsight/      # Core ML package (data, features, models, training, explainability)
├── backend/           # FastAPI inference service & Pydantic schemas
├── frontend/          # Streamlit web application
├── scripts/           # CLI entrypoints for dataset construction & training
├── tests/             # Unit, temporal-leakage, GAF-invariant, and skew tests
└── .github/workflows/ # GitHub Actions CI (ruff, mypy, pytest)
```

## Quickstart
```bash
pip install -e ".[ml,serving,ui,dev]"
pytest -v
```
