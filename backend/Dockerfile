FROM python:3.11-slim

ARG INSTALL_VISION=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    MODEL_SOURCE=local \
    ENABLE_RESEARCH_VISION=true \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY backend ./backend
COPY configs ./configs

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "numpy>=1.26,<3.0" "pandas>=2.1" "pydantic>=2.6" "pydantic-settings>=2.2" "pyyaml>=6.0" \
        "scikit-learn>=1.4" "joblib>=1.3" "fastapi>=0.111" "uvicorn[standard]>=0.29" && \
    if [ "$INSTALL_VISION" = "true" ]; then \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
        pip install --no-cache-dir "matplotlib>=3.8" "pillow>=10.0" "mlflow>=2.12"; \
    fi && \
    pip install --no-cache-dir --no-deps -e .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
