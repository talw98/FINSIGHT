"""FinSight Streamlit Dashboard — Production Volatility Forecast & Drift Telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import streamlit as st

# Ensure project root is importable when invoked via `streamlit run frontend/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from frontend.api_client import (  # noqa: E402
    APIClientError,
    APIConnectionError,
    APIValidationError,
    FinSightAPIClient,
)
from frontend.charts import (  # noqa: E402
    build_attributions_chart,
    build_price_and_returns_chart,
    build_telemetry_latency_chart,
)
from frontend.data_utils import (  # noqa: E402
    CSVValidationError,
    load_sample_windows,
    parse_uploaded_csv,
    sample_window_to_csv_bytes,
    summarize_top_drivers_text,
)
from frontend.standalone_engine import StandaloneProductionEngine  # noqa: E402


class InferenceBackend(Protocol):
    """Common interface satisfied by ``FinSightAPIClient`` and ``StandaloneProductionEngine``."""

    def health(self) -> dict[str, Any]: ...

    def predict(
        self,
        prices: list[float],
        *,
        ticker: str | None = None,
        include_vision_gradcam: bool = False,
        top_k_features: int = 5,
    ) -> dict[str, Any]: ...

    def metrics(self) -> dict[str, Any]: ...


def _window_fingerprint(prices: list[float], ticker: str) -> str:
    payload = json.dumps({"ticker": ticker, "prices": [round(p, 6) for p in prices]}).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _resolve_api_base_url() -> str | None:
    """Resolve optional API_BASE_URL from environment variable or Streamlit Cloud secrets."""
    env_url = os.getenv("API_BASE_URL", "").strip()
    if env_url:
        return env_url
    try:
        secret_url = str(st.secrets.get("API_BASE_URL", "")).strip()
        if secret_url:
            return secret_url
    except Exception:
        pass
    return None


def _get_standalone_engine() -> StandaloneProductionEngine:
    key = "finsight_standalone_engine"
    engine = st.session_state.get(key)
    if not isinstance(engine, StandaloneProductionEngine):
        engine = StandaloneProductionEngine()
        st.session_state[key] = engine
    return engine


def _render_sidebar_input() -> tuple[list[str], list[float], str, str] | None:
    st.sidebar.header("Market Window Input")
    samples = load_sample_windows()

    mode = st.sidebar.radio(
        "Input Source",
        options=["Upload Custom CSV", "Sample SPY Regimes"],
        index=1,
        horizontal=False,
    )

    if mode == "Sample SPY Regimes":
        label_map = {s.label: s for s in samples}
        selected_label = st.sidebar.selectbox(
            "Historical SPY Regime",
            options=list(label_map.keys()),
            index=0,
        )
        sample = label_map[selected_label] if selected_label is not None else samples[0]
        st.sidebar.caption(
            f"**{sample.start_date} → {sample.end_date}** · "
            f"Vol: **{sample.annualized_vol_pct:.1f}%** · "
            f"30d: **{sample.cumulative_return_pct:+.1f}%**"
        )
        st.sidebar.caption(sample.description)

        st.sidebar.download_button(
            label="Download sample CSV",
            data=sample_window_to_csv_bytes(sample),
            file_name=f"spy_{sample.id}_31d.csv",
            mime="text/csv",
            width="stretch",
        )
        return (
            list(sample.dates),
            list(sample.prices),
            sample.ticker,
            sample.label,
        )

    # Custom CSV upload mode (immediately visible at top of sidebar)
    uploaded = st.sidebar.file_uploader(
        "Upload CSV (min 31 closing prices)",
        type=["csv"],
        help="Auto-detects Adj Close, Close, close, or price columns.",
    )
    st.sidebar.download_button(
        label="Download sample CSV",
        data=sample_window_to_csv_bytes(samples[0]),
        file_name=f"spy_{samples[0].id}_31d.csv",
        mime="text/csv",
        width="stretch",
    )
    if uploaded is None:
        st.sidebar.info("Upload a CSV above or switch to **Sample SPY Regimes**.")
        return None

    try:
        parsed = parse_uploaded_csv(uploaded.getvalue())
    except CSVValidationError as exc:
        st.sidebar.error(str(exc))
        return None

    with st.sidebar.container(border=True):
        st.success(f"Parsed `{parsed.source_column}` ({len(parsed.prices)} rows)")
        if parsed.dropped_na_rows > 0:
            st.caption(f"Dropped {parsed.dropped_na_rows} NaN/non-numeric row(s).")
        if len(parsed.prices) > 31:
            st.caption("Using the latest 31 prices for inference.")
        preview_df = pd.DataFrame(
            {
                "Date": parsed.used_window_dates[-5:],
                "Price": [round(p, 4) for p in parsed.used_window_prices[-5:]],
            }
        )
        st.dataframe(preview_df, width="stretch", hide_index=True)

    ticker_label = Path(uploaded.name).stem.upper()[:12] or "CUSTOM"
    return (
        parsed.used_window_dates,
        parsed.used_window_prices,
        ticker_label,
        f"Uploaded CSV ({uploaded.name})",
    )


def _resolve_backend_and_render_health() -> tuple[InferenceBackend, dict[str, Any]]:
    """Probe FastAPI backend first; seamlessly fall back to embedded @production LogReg on Cloud."""
    st.sidebar.divider()
    configured_url = _resolve_api_base_url()
    probe_url = configured_url or "http://localhost:8000"
    api_client = FinSightAPIClient(base_url=probe_url, timeout=2.5)

    try:
        health = api_client.health()
        with st.sidebar.expander("Backend Health — Connected", expanded=False):
            st.success("FastAPI Connected (`200 OK`)")
            st.markdown(f"**Endpoint:** `{api_client.base_url}`")
            st.markdown(f"**Source:** `{health.get('model_source', 'unknown')}`")
            st.markdown(f"**Task:** `{health.get('task', 'volatility_regime')}`")
            st.markdown(
                f"**@{health.get('production_alias', 'production')}:** "
                f"`{health.get('production_model_version', 'N/A')}`"
            )
        return api_client, health
    except (APIConnectionError, APIClientError) as exc:
        engine = _get_standalone_engine()
        health = engine.health()
        with st.sidebar.expander("Backend Health — Standalone Cloud", expanded=False):
            st.info(
                "Running in **Standalone Cloud Mode** (embedded 23-param `@production` LogReg)."
            )
            st.markdown(f"**Model:** `{health['production_model_version']}`")
            st.markdown(f"**Task:** `{health['task']}`")
            if configured_url:
                st.caption(f"Configured `API_BASE_URL` (`{configured_url}`) was unreachable: {exc}")
            else:
                st.caption(
                    "Set `API_BASE_URL` in Streamlit Secrets or run FastAPI locally on port 8000 "
                    "to switch automatically to remote HTTP serving."
                )
        return engine, health


def _render_production_tab(
    *,
    dates: list[str],
    prices: list[float],
    ticker: str,
    window_label: str,
    prod_resp: dict[str, Any],
) -> None:
    st.subheader(f"5-Day Volatility Regime Forecast — {window_label}")

    regime = str(prod_resp["regime"])
    prob_hv = float(prod_resp["probability_high_vol"])
    threshold = float(prod_resp["threshold"])
    delta_vs_th = prob_hv - threshold
    latency_ms = float(prod_resp["latency_ms"])
    model_version = str(prod_resp["model_version"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Predicted Regime",
            value=regime,
            delta="Elevated risk" if regime == "HIGH_VOL" else "Contained risk",
            delta_color="inverse" if regime == "HIGH_VOL" else "normal",
            border=True,
        )
    with c2:
        st.metric(
            label="High-Vol Prob.",
            value=f"{prob_hv:.1%}",
            delta=f"{delta_vs_th:+.1%} vs {threshold:.0%}",
            delta_color="inverse",
            border=True,
        )
    with c3:
        st.metric(
            label="Active Model",
            value="LogReg (23p)",
            delta="@production",
            delta_color="off",
            help=f"Loaded artifact: {model_version}",
            border=True,
        )
    with c4:
        st.metric(
            label="Latency",
            value=f"{latency_ms:.2f} ms",
            delta="CPU inference",
            delta_color="off",
            border=True,
        )

    st.caption(
        f"Artifact: `{model_version}` · Decision threshold: `{threshold:.2f}` · "
        f"Source: `{prod_resp.get('model_source', 'local')}`"
    )

    st.plotly_chart(
        build_price_and_returns_chart(dates, prices, ticker=ticker),
        width="stretch",
    )

    st.markdown("### Exact White-Box Feature Attributions")
    attributions = prod_resp["attributions"]
    st.info(summarize_top_drivers_text(attributions, regime))

    st.plotly_chart(
        build_attributions_chart(attributions, top_n=10),
        width="stretch",
    )

    with st.expander("Exact Additive Log-Odds Decomposition (Audit Table)", expanded=False):
        intercept = float(attributions["intercept"])
        raw_logit = float(attributions["raw_logit"])
        contrib_sum = sum(float(c["contribution"]) for c in attributions["contributions"])
        st.markdown(
            f"**Exact Identity:** `intercept ({intercept:+.4f}) + sum(22 contributions) "
            f"({contrib_sum:+.4f}) = raw_logit ({raw_logit:+.4f})` → "
            f"`sigmoid({raw_logit:+.4f}) = {prob_hv:.4f}`"
        )
        contrib_df = pd.DataFrame(attributions["contributions"])
        contrib_df = contrib_df.rename(
            columns={
                "name": "Feature",
                "raw_value": "Raw Value",
                "scaled_value": "Scaled (z)",
                "coefficient": "Weight (β)",
                "contribution": "Log-Odds Contrib",
            }
        )
        st.dataframe(contrib_df, width="stretch", hide_index=True)


def _render_telemetry_tab(backend: InferenceBackend) -> None:
    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.subheader("Live Telemetry & Input Drift Monitor")
    with top_r:
        st.button("Refresh Telemetry", width="stretch", key="refresh_telemetry_btn")

    try:
        metrics = backend.metrics()
    except APIClientError as exc:
        st.error(f"Could not fetch `/metrics`: {exc}")
        return

    req_count = int(metrics.get("request_count", 0))
    err_count = int(metrics.get("error_count", 0))
    err_rate = (err_count / req_count * 100.0) if req_count > 0 else 0.0
    prod_lat = metrics.get("production_latency", {})
    p50_ms = float(prod_lat.get("p50_ms", 0.0))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Requests", value=f"{req_count:,}", border=True)
    with k2:
        st.metric("Predictions", value=f"{int(metrics.get('predict_count', 0)):,}", border=True)
    with k3:
        st.metric(
            "Median Latency",
            value=f"{p50_ms:.2f} ms",
            delta="p50 (@production)",
            delta_color="off",
            border=True,
        )
    with k4:
        st.metric(
            "Errors",
            value=f"{err_count:,}",
            delta=f"{err_rate:.1f}% rate",
            delta_color="inverse" if err_count > 0 else "off",
            border=True,
        )

    # Drift Status Card
    drift = metrics.get("drift", {})
    alert_active = bool(drift.get("drift_alert_active", False))
    st.markdown("### Live Input Drift Detection (vs. Training Reference)")
    with st.container(border=True):
        if alert_active:
            st.warning(
                f"**Drift Alert Active:** {drift.get('last_alert_reason', 'Out-of-distribution window detected.')}"
            )
        else:
            st.success("Input Distribution Nominal — within training reference bounds.")

        d1, d2, d3, d4 = st.columns(4)
        vol_z = drift.get("latest_vol_z_score")
        mean_z = drift.get("latest_return_mean_z_score")
        d1.metric(
            "Vol Z-Score",
            value=f"{float(vol_z):+.2f}σ" if vol_z is not None else "—",
            help="Window daily return std vs training mean/std (±3σ triggers alert).",
        )
        d2.metric(
            "Return Z-Score",
            value=f"{float(mean_z):+.2f}σ" if mean_z is not None else "—",
        )
        d3.metric(
            "Vol Out-of-Band",
            value=f"{int(drift.get('out_of_range_vol_count', 0)):,}",
            help="Count of windows outside training [q05, q95] daily volatility band.",
        )
        d4.metric(
            "Feature ±3σ Alerts",
            value=f"{int(drift.get('out_of_range_feature_alert_count', 0)):,}",
        )

        q05 = drift.get("reference_window_vol_q05")
        q95 = drift.get("reference_window_vol_q95")
        recent_vol = drift.get("recent_window_vol_mean")
        if q05 is not None and q95 is not None:
            recent_str = f"{float(recent_vol):.5f}" if recent_vol is not None else "—"
            st.caption(
                f"Training Reference Daily Vol Band `[q05, q95]`: "
                f"`[{float(q05):.5f}, {float(q95):.5f}]` · Rolling Mean Incoming Daily Vol: `{recent_str}`"
            )

    # Latency & Label Distribution
    col_lat, col_dist = st.columns([1.4, 1.0])
    with col_lat:
        st.plotly_chart(
            build_telemetry_latency_chart(
                prod_lat,
                metrics.get("vision_latency", {}),
            ),
            width="stretch",
        )
    with col_dist:
        st.markdown("#### Predicted Regime Distribution")
        dist_map = metrics.get("label_distribution", {})
        if dist_map:
            dist_df = pd.DataFrame([{"Regime": k, "Count": int(v)} for k, v in dist_map.items()])
            st.dataframe(dist_df, width="stretch", hide_index=True)
        else:
            st.caption("No predictions recorded yet.")


def main() -> None:
    st.set_page_config(
        page_title="FinSight — Volatility Regime Forecasting",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("FinSight — 5-Day Financial Volatility Regime Forecaster")
    st.caption(
        "Production 23-parameter white-box Logistic Regression (`@production`, 0.8240 pooled OOS AUC) "
        "with exact log-odds feature attributions and live input drift telemetry."
    )

    # Input controls & CSV uploader at the very top of sidebar; Backend Health tucked below
    selected_window = _render_sidebar_input()
    backend, _health = _resolve_backend_and_render_health()

    if selected_window is None:
        st.info(
            "Upload a CSV with at least 31 prices or select a sample SPY regime in the sidebar."
        )
        return

    dates, prices, ticker, window_label = selected_window
    window_sig = _window_fingerprint(prices, ticker)

    # Automatically run fast sub-millisecond @production forecast on active window
    prod_cache_key = "production_forecast_cache"
    cached_prod: dict[str, Any] | None = st.session_state.get(prod_cache_key)
    if cached_prod is None or cached_prod.get("window_sig") != window_sig:
        try:
            prod_resp = backend.predict(prices, ticker=ticker, include_vision_gradcam=False)
        except (APIValidationError, ValueError) as exc:
            st.error(f"Input rejected by validation: {exc}")
            return
        except APIClientError as exc:
            st.error(f"Production inference request failed: {exc}")
            return
        st.session_state[prod_cache_key] = {"window_sig": window_sig, "resp": prod_resp}
    else:
        prod_resp = cached_prod["resp"]

    tab_prod, tab_metrics = st.tabs(
        [
            "Production Volatility Forecast",
            "Live Telemetry & Drift Monitor",
        ]
    )

    with tab_prod:
        _render_production_tab(
            dates=dates,
            prices=prices,
            ticker=ticker,
            window_label=window_label,
            prod_resp=prod_resp,
        )

    with tab_metrics:
        _render_telemetry_tab(backend)


if __name__ == "__main__":
    main()
