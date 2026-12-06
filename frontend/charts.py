"""Interactive Plotly visualizations for the FinSight Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_price_and_returns_chart(
    dates: list[str],
    prices: list[float],
    *,
    ticker: str = "SPY",
) -> go.Figure:
    """Two-panel Plotly figure showing the 31-day closing price path and 30 daily log-returns."""
    price_arr = np.asarray(prices, dtype=np.float64)
    log_rets_pct = np.diff(np.log(price_arr)) * 100.0
    ret_dates = (
        dates[1:]
        if len(dates) == len(prices)
        else [f"t-{len(prices) - 1 - i}" for i in range(1, len(prices))]
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=(f"{ticker} 31-Day Adjusted Closing Price Window", "Daily Log-Returns (%)"),
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=price_arr,
            mode="lines+markers",
            name="Adj Close",
            line={"color": "#0F4C81", "width": 2.4},
            marker={"size": 5},
            fill="tozeroy",
            fillcolor="rgba(15, 76, 129, 0.08)",
            hovertemplate="%{x}<br>Price: $%{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    bar_colors = ["#1B9E77" if r >= 0.0 else "#D9534F" for r in log_rets_pct]
    fig.add_trace(
        go.Bar(
            x=ret_dates,
            y=log_rets_pct,
            name="Log-Return (%)",
            marker_color=bar_colors,
            hovertemplate="%{x}<br>Log-Return: %{y:+.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Return (%)", zeroline=True, zerolinecolor="#8892A0", row=2, col=1)
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 36, "b": 10},
        showlegend=False,
        hovermode="x unified",
    )
    return fig


def build_attributions_chart(
    attributions: dict[str, Any],
    *,
    top_n: int = 10,
) -> go.Figure:
    """Horizontal diverging bar chart of exact Logistic Regression log-odds feature contributions."""
    contribs = list(attributions.get("contributions", []))[:top_n]
    # Reverse so largest absolute driver appears at top
    contribs_display = list(reversed(contribs))

    names = [str(c["name"]) for c in contribs_display]
    vals = [float(c["contribution"]) for c in contribs_display]
    colors = ["#D9534F" if v >= 0.0 else "#1F7A8C" for v in vals]
    custom_data = [
        [float(c["raw_value"]), float(c["scaled_value"]), float(c["coefficient"])]
        for c in contribs_display
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                marker_color=colors,
                customdata=custom_data,
                text=[f"{v:+.3f}" for v in vals],
                textposition="outside",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Contribution: %{x:+.4f} log-odds<br>"
                    "Raw value: %{customdata[0]:.5f}<br>"
                    "Scaled z: %{customdata[1]:+.2f}<br>"
                    "Coefficient: %{customdata[2]:+.4f}<extra></extra>"
                ),
            )
        ]
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color="#475569")
    fig.update_layout(
        title="Top Feature Contributions (Log-Odds: Red = High-Vol Driver, Teal = Calming Driver)",
        xaxis_title="Exact Additive Log-Odds Contribution (coef × scaled feature)",
        yaxis_title="",
        height=390,
        margin={"l": 10, "r": 40, "t": 44, "b": 30},
    )
    return fig


def build_latency_comparison_chart(prod_ms: float, vision_ms: float) -> go.Figure:
    """Side-by-side latency bar chart comparing @production LogReg vs @research-vision ResNet-18."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=[
                    "@production LogReg\n(White-Box)",
                    "@research-vision ResNet-18\n(4-ch GAF + Grad-CAM + PNG)",
                ],
                y=[prod_ms, vision_ms],
                marker_color=["#0F4C81", "#E07A5F"],
                text=[f"{prod_ms:.2f} ms", f"{vision_ms:.2f} ms"],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Live Request Latency Comparison (ms)",
        yaxis_title="Latency (ms)",
        height=300,
        margin={"l": 10, "r": 10, "t": 42, "b": 20},
    )
    return fig


def build_telemetry_latency_chart(
    prod_latency: dict[str, Any],
    vision_latency: dict[str, Any],
) -> go.Figure:
    """Grouped bar chart of rolling p50 / p95 / p99 latencies from GET /metrics."""
    percentiles = ["p50", "p95", "p99"]
    prod_vals = [
        float(prod_latency.get("p50_ms", 0.0)),
        float(prod_latency.get("p95_ms", 0.0)),
        float(prod_latency.get("p99_ms", 0.0)),
    ]
    vis_vals = [
        float(vision_latency.get("p50_ms", 0.0)),
        float(vision_latency.get("p95_ms", 0.0)),
        float(vision_latency.get("p99_ms", 0.0)),
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="@production LogReg",
            x=percentiles,
            y=prod_vals,
            marker_color="#0F4C81",
            text=[f"{v:.2f} ms" for v in prod_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="@research-vision Grad-CAM",
            x=percentiles,
            y=vis_vals,
            marker_color="#E07A5F",
            text=[f"{v:.2f} ms" for v in vis_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Rolling Serving Latency Percentiles (ms)",
        yaxis_title="Latency (ms)",
        height=330,
        margin={"l": 10, "r": 10, "t": 42, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig
