from __future__ import annotations

import json
import os
import hmac
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv

from src.gemini_service import (
    analyse_news,
    company_brief,
    generate_competitors,
    peer_comparison_commentary,
)
from src.market_data import fetch_company_data, fetch_price_history, market_snapshot, search_tickers
from src.news import fetch_company_news
from src.ratios import (
    RATIO_DEFINITIONS,
    calculate_historical_ratios,
    calculate_valuation_ratios,
    latest_ratio_record,
    ratio_metadata,
)

load_dotenv(override=False)

st.set_page_config(
    page_title="EquityLens | Investor Research Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _configured_value(name: str, default: str = "") -> str:
    """Read Streamlit Community Cloud secrets first, then local environment values."""
    try:
        value = st.secrets.get(name, None)
    except Exception:
        # st.secrets raises when no secrets file/settings are configured.
        value = None
    if value is not None and str(value).strip():
        return str(value).strip()
    return os.getenv(name, default).strip()


# Streamlit Community Cloud injects values through st.secrets. Mirror only the
# configured service settings into this app process for existing service modules
# that read environment variables. Never commit actual values to the repository.
for _setting_name in (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_FALLBACK_MODEL",
    "X_BEARER_TOKEN",
    "APP_ACCESS_PASSWORD",
):
    _setting_value = _configured_value(_setting_name)
    if _setting_value:
        os.environ[_setting_name] = _setting_value

# Optional password gate. Leave APP_ACCESS_PASSWORD unset for an open portfolio demo.
_expected_access_password = _configured_value("APP_ACCESS_PASSWORD")
if _expected_access_password and not st.session_state.get("dashboard_authenticated", False):
    st.markdown("## EquityLens dashboard access")
    st.caption("Enter the access password configured when this dashboard was launched.")
    with st.form("dashboard_access_form"):
        _entered_access_password = st.text_input("Access password", type="password")
        _login_submitted = st.form_submit_button("Unlock dashboard", type="primary")
    if _login_submitted:
        if hmac.compare_digest(_entered_access_password, _expected_access_password):
            st.session_state["dashboard_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect access password.")
    st.stop()

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
      .hero {padding: 1.2rem 1.4rem; border-radius: 16px; background: linear-gradient(120deg,#101c35,#1e4260); color: #fff; margin-bottom: 1.2rem;}
      .hero h1 {margin: 0; font-size: 2rem; color: #fff;}
      .hero p {margin: .3rem 0 0 0; color: #d9e7f5;}
      .small-muted {font-size: .82rem; color: #728096;}
      div[data-testid="stMetric"] {background: rgba(120,140,160,.08); border: 1px solid rgba(120,140,160,.18); padding: 12px 14px; border-radius: 12px;}
      a {text-decoration: none;}
      div[data-testid="stTabs"] button {font-weight: 600;}
      div[data-testid="stPlotlyChart"] {border: 1px solid rgba(120,140,160,.15); border-radius: 12px; padding: 4px;}
    </style>
    <div class="hero">
      <h1>EquityLens</h1>
      <p>Fundamental research • Financial ratios • News intelligence • Peer benchmarking</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_search(query: str):
    return search_tickers(query, max_results=12)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_company_data(symbol: str):
    return fetch_company_data(symbol)


@st.cache_data(ttl=900, show_spinner=False)
def cached_news(symbol: str, name: str, days: int, x_token_is_configured: bool):
    # The boolean is part of the cache key so adding an X token refreshes the feed.
    return fetch_company_news(symbol, name, limit=30, days=days, include_x=x_token_is_configured)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_price_history(symbol: str, period: str = "5y"):
    """Cache adjusted daily prices used by the investor performance charts."""
    return fetch_price_history(symbol, period=period)


def _safe_float(value: Any) -> float | None:
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass
    return None


def _normalise_label(value: Any) -> str:
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


def _statement_series(frame: pd.DataFrame | None, aliases: list[str]) -> pd.Series:
    """Return one annual statement row, preferring exact normalized labels."""
    if frame is None or frame.empty:
        return pd.Series(dtype="float64")
    rows = { _normalise_label(row): row for row in frame.index }
    selected = None
    for alias in aliases:
        key = _normalise_label(alias)
        if key in rows:
            selected = rows[key]
            break
    if selected is None:
        for alias in aliases:
            key = _normalise_label(alias)
            candidates = [original for norm, original in rows.items() if key and (key in norm or norm in key)]
            if candidates:
                selected = candidates[0]
                break
    if selected is None:
        return pd.Series(dtype="float64")
    try:
        return pd.to_numeric(frame.loc[selected], errors="coerce")
    except Exception:
        return pd.Series(dtype="float64")


def _year_label(period: Any) -> str:
    try:
        return str(pd.Timestamp(period).year)
    except Exception:
        return str(period)


def _annual_financials(company: dict[str, Any]) -> pd.DataFrame:
    """Combine selected annual income, balance-sheet and cash-flow items by year."""
    income = company.get("income")
    balance = company.get("balance")
    cashflow = company.get("cashflow")
    records: dict[str, dict[str, Any]] = {}
    statement_rows = [
        (income, "Revenue", ["Total Revenue", "Operating Revenue", "Revenue"], False),
        (income, "Operating income", ["Operating Income", "Operating Profit"], False),
        (income, "Net income", ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"], False),
        (cashflow, "Operating cash flow", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"], False),
        (cashflow, "Capital expenditure", ["Capital Expenditure", "Capital Expenditures", "Purchase Of PPE"], True),
        (cashflow, "Free cash flow", ["Free Cash Flow"], False),
        (balance, "Total debt", ["Total Debt"], False),
        (balance, "Short-term debt", ["Current Debt And Capital Lease Obligation", "Short Term Debt", "Current Debt"], False),
        (balance, "Long-term debt", ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], False),
        (balance, "Cash and equivalents", ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash Financial"], False),
        (balance, "Total equity", ["Stockholders Equity", "Total Equity Gross Minority Interest", "Total Stockholder Equity", "Common Stock Equity"], False),
    ]
    for frame, label, aliases, absolute_value in statement_rows:
        series = _statement_series(frame, aliases)
        for period, raw_value in series.items():
            value = _safe_float(raw_value)
            if value is None:
                continue
            year = _year_label(period)
            records.setdefault(year, {"Period": year})[label] = abs(value) if absolute_value else value
    for row in records.values():
        if row.get("Total debt") is None and (row.get("Short-term debt") is not None or row.get("Long-term debt") is not None):
            row["Total debt"] = (row.get("Short-term debt") or 0) + (row.get("Long-term debt") or 0)
        if row.get("Free cash flow") is None and row.get("Operating cash flow") is not None and row.get("Capital expenditure") is not None:
            row["Free cash flow"] = row["Operating cash flow"] - row["Capital expenditure"]
        if row.get("Total debt") is not None and row.get("Cash and equivalents") is not None:
            row["Net debt"] = row["Total debt"] - row["Cash and equivalents"]
    if not records:
        return pd.DataFrame()
    out = pd.DataFrame(records.values())
    out["_year_sort"] = pd.to_numeric(out["Period"], errors="coerce")
    out = out.sort_values("_year_sort").drop(columns="_year_sort").reset_index(drop=True)
    return out


def _format_large_value(value: Any, currency: str = "") -> str:
    number = _safe_float(value)
    if number is None:
        return "N/A"
    code = (currency or "").upper()
    if code == "INR":
        if abs(number) >= 1e7:
            return f"₹{number / 1e7:,.2f} Cr"
        return f"₹{number:,.2f}"
    if abs(number) >= 1e12:
        return f"{currency} {number / 1e12:,.2f}T".strip()
    if abs(number) >= 1e9:
        return f"{currency} {number / 1e9:,.2f}B".strip()
    if abs(number) >= 1e6:
        return f"{currency} {number / 1e6:,.2f}M".strip()
    return f"{currency} {number:,.2f}".strip()


def _format_percent(value: Any, signed: bool = False) -> str:
    number = _safe_float(value)
    if number is None:
        return "N/A"
    return f"{number:+.1%}" if signed else f"{number:.1%}"


def _price_window(prices: pd.DataFrame, horizon: str) -> pd.DataFrame:
    if prices is None or prices.empty or "Close" not in prices.columns:
        return pd.DataFrame()
    data = prices.copy()
    data.index = pd.to_datetime(data.index)
    try:
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)
    except Exception:
        pass
    days = {"1M": 31, "6M": 183, "1Y": 366, "3Y": 1096, "5Y": 1826}.get(horizon, 366)
    cutoff = data.index.max() - pd.Timedelta(days=days)
    return data.loc[data.index >= cutoff].dropna(subset=["Close"])


def _price_statistics(prices: pd.DataFrame) -> dict[str, float | None]:
    if prices is None or prices.empty or "Close" not in prices.columns:
        return {"period_return": None, "volatility": None, "max_drawdown": None, "latest": None}
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    if len(close) < 2 or _safe_float(close.iloc[0]) in (None, 0.0):
        return {"period_return": None, "volatility": None, "max_drawdown": None, "latest": _safe_float(close.iloc[-1]) if len(close) else None}
    returns = close.pct_change().dropna()
    annual_vol = _safe_float(returns.std() * np.sqrt(252)) if len(returns) > 1 else None
    drawdown = close / close.cummax() - 1
    return {
        "period_return": _safe_float(close.iloc[-1] / close.iloc[0] - 1),
        "volatility": annual_vol,
        "max_drawdown": _safe_float(drawdown.min()),
        "latest": _safe_float(close.iloc[-1]),
    }


def _render_price_panel(company: dict[str, Any], result: dict[str, Any]) -> None:
    symbol = company.get("symbol") or ""
    currency = company.get("currency") or ""
    prices = result.get("price_history", pd.DataFrame())
    if prices is None or prices.empty:
        st.info("Daily price history is unavailable for this listing. Fundamental statements and ratios are still available below.")
        return

    horizon = st.selectbox("Price chart period", ["1M", "6M", "1Y", "3Y", "5Y"], index=2, key=f"price_horizon_{symbol}")
    window = _price_window(prices, horizon)
    if window.empty:
        st.info("No price observations are available for the selected time window.")
        return
    close = pd.to_numeric(window["Close"], errors="coerce")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24])
    fig.add_trace(go.Scatter(x=window.index, y=close, name="Adjusted price", mode="lines", line=dict(width=2.4)), row=1, col=1)
    for period, label in [(20, "20-day SMA"), (50, "50-day SMA"), (200, "200-day SMA")]:
        if len(prices) >= period:
            sma = pd.to_numeric(prices["Close"], errors="coerce").rolling(period).mean().reindex(window.index)
            fig.add_trace(go.Scatter(x=window.index, y=sma, name=label, mode="lines", line=dict(width=1.2)), row=1, col=1)
    if "Volume" in window.columns:
        volume = pd.to_numeric(window["Volume"], errors="coerce").fillna(0)
        fig.add_trace(go.Bar(x=window.index, y=volume, name="Volume", opacity=0.35), row=2, col=1)
    fig.update_layout(
        title=f"{symbol} — adjusted price and trading volume",
        height=500,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_yaxes(title_text=f"Price ({currency})", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
    st.plotly_chart(fig, use_container_width=True)

    stats = _price_statistics(window)
    info = company.get("info") or {}
    beta = _safe_float(info.get("beta"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{horizon} price return", _format_percent(stats["period_return"], signed=True))
    c2.metric("Annualised volatility", _format_percent(stats["volatility"]))
    c3.metric("Maximum drawdown", _format_percent(stats["max_drawdown"]))
    c4.metric("Beta", f"{beta:.2f}" if beta is not None else "N/A")
    st.caption("Volatility is annualised from daily returns; maximum drawdown is the largest peak-to-trough decline in the selected window. Beta is Yahoo Finance's reported estimate and can change over time.")

    # 52-week range position is a visual context marker, not a buy/sell signal.
    trailing = prices.tail(252)
    trailing_close = pd.to_numeric(trailing["Close"], errors="coerce").dropna()
    if not trailing_close.empty:
        low, high = _safe_float(trailing_close.min()), _safe_float(trailing_close.max())
        live_price = _safe_float(trailing_close.iloc[-1])
        if low is not None and high is not None and high > low and live_price is not None:
            position = min(1.0, max(0.0, (live_price - low) / (high - low)))
            st.caption(f"52-week range: {currency} {low:,.2f} — {currency} {high:,.2f} · Current position within range: {position:.0%}")
            st.progress(position)


def _render_investor_dashboard(result: dict[str, Any]) -> None:
    company = result["company"]
    symbol = company.get("symbol") or ""
    currency = company.get("currency") or ""
    snapshot = market_snapshot(company)
    latest = result.get("latest", {})
    history = result.get("history", pd.DataFrame())

    st.subheader("Market snapshot")
    price_return_1y = None
    prices = result.get("price_history", pd.DataFrame())
    if prices is not None and not prices.empty:
        one_year = _price_window(prices, "1Y")
        price_return_1y = _price_statistics(one_year).get("period_return")
    market_metrics = [
        ("Share price", _format_large_value(snapshot.get("Price"), currency)),
        ("Market capitalisation", _format_large_value(snapshot.get("Market cap"), currency)),
        ("1-year price return", _format_percent(price_return_1y, signed=True)),
        ("Trailing P/E", _format_ratio("Price / earnings (P/E)", latest.get("Price / earnings (P/E)"))),
        ("ROE", _format_percent(latest.get("Return on equity (ROE)"))),
        ("Dividend yield", _format_percent(latest.get("Dividend yield"))),
    ]
    metric_cols = st.columns(6)
    for col, (label, value) in zip(metric_cols, market_metrics):
        col.metric(label, value)
    st.caption("Quote and valuation fields are from Yahoo Finance and may have different timestamps from annual financial statements.")

    st.markdown("### Share-price performance and risk")
    _render_price_panel(company, result)

    # Relative performance against a broad-market benchmark, normalized to 100.
    default_benchmark = "^NSEI" if (currency.upper() == "INR" or symbol.endswith(".NS") or symbol.endswith(".BO")) else "^GSPC"
    benchmark = st.text_input("Benchmark ticker for relative performance", value=default_benchmark, key=f"benchmark_symbol_{symbol}").strip().upper()
    if benchmark and prices is not None and not prices.empty and benchmark != symbol.upper():
        with st.spinner(f"Loading benchmark history: {benchmark}..."):
            try:
                benchmark_prices = cached_price_history(benchmark, "5y")
            except Exception:
                benchmark_prices = pd.DataFrame()
        if benchmark_prices is not None and not benchmark_prices.empty and "Close" in benchmark_prices:
            stock_window = _price_window(prices, "5Y")[["Close"]].rename(columns={"Close": "Stock"})
            bench_window = _price_window(benchmark_prices, "5Y")[["Close"]].rename(columns={"Close": "Benchmark"})
            relative = stock_window.join(bench_window, how="inner").dropna()
            if len(relative) >= 2:
                indexed = relative / relative.iloc[0] * 100
                indexed.index.name = "Date"
                plot_data = indexed.reset_index()
                fig = px.line(plot_data, x="Date", y=["Stock", "Benchmark"], markers=False,
                              title=f"5-year relative performance — {symbol} vs {benchmark}")
                fig.update_layout(height=340, template="plotly_white", yaxis_title="Growth of 100", margin=dict(l=10, r=10, t=55, b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("There are not enough overlapping dates to compare the stock and benchmark.")
        else:
            st.caption(f"Benchmark data for {benchmark} was unavailable. You can enter another Yahoo Finance index ticker.")

    st.markdown("### Business performance over time")
    financials = _annual_financials(company)
    left, right = st.columns(2)
    if not financials.empty:
        currency_code = currency.upper()
        if currency_code == "INR":
            scale, unit = 1e7, "₹ crore"
        elif currency_code == "USD":
            scale, unit = 1e9, "USD billion"
        else:
            scale, unit = 1e6, f"{currency or 'Reporting currency'} million"
        with left:
            st.markdown("**Revenue and net income**")
            available = [metric for metric in ["Revenue", "Net income"] if metric in financials and financials[metric].notna().any()]
            if available:
                chart_data = financials[["Period"] + available].copy()
                for metric in available:
                    chart_data[metric] = pd.to_numeric(chart_data[metric], errors="coerce") / scale
                fig = px.bar(chart_data, x="Period", y=available, barmode="group", labels={"value": unit, "variable": "Metric"}, title="Annual financial performance")
                fig.update_layout(height=370, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Revenue/net-income line items were not available in the returned statements.")
        with right:
            st.markdown("**Profitability and returns**")
            trend_metrics = [metric for metric in ["Operating margin", "Net profit margin", "Return on equity (ROE)", "Return on invested capital (ROIC)"] if metric in history.columns]
            if not history.empty and trend_metrics:
                chart_data = history[["Period"] + trend_metrics].copy()
                chart_data = chart_data.sort_values("Period")
                for metric in trend_metrics:
                    chart_data[metric] = pd.to_numeric(chart_data[metric], errors="coerce") * 100
                fig = px.line(chart_data, x="Period", y=trend_metrics, markers=True, title="Profitability and capital returns", labels={"value": "%", "variable": "Ratio"})
                fig.update_layout(height=370, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Historical margin/return ratios are not available.")

        left2, right2 = st.columns(2)
        with left2:
            st.markdown("**Cash generation and reinvestment**")
            cash_metrics = [metric for metric in ["Operating cash flow", "Capital expenditure", "Free cash flow"] if metric in financials and financials[metric].notna().any()]
            if cash_metrics:
                chart_data = financials[["Period"] + cash_metrics].copy()
                for metric in cash_metrics:
                    chart_data[metric] = pd.to_numeric(chart_data[metric], errors="coerce") / scale
                fig = px.bar(chart_data, x="Period", y=cash_metrics, barmode="group", title="Cash-flow profile", labels={"value": unit, "variable": "Metric"})
                fig.update_layout(height=370, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Cash-flow statement coverage is limited for this ticker.")
        with right2:
            st.markdown("**Debt, cash and net debt**")
            balance_metrics = [metric for metric in ["Total debt", "Cash and equivalents", "Net debt"] if metric in financials and financials[metric].notna().any()]
            if balance_metrics:
                chart_data = financials[["Period"] + balance_metrics].copy()
                for metric in balance_metrics:
                    chart_data[metric] = pd.to_numeric(chart_data[metric], errors="coerce") / scale
                fig = px.bar(chart_data, x="Period", y=balance_metrics, barmode="group", title="Balance-sheet funding", labels={"value": unit, "variable": "Metric"})
                fig.update_layout(height=370, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Debt/cash line items were not available in the returned balance sheet.")

        with st.expander("View annual financial statement data used in these charts"):
            st.dataframe(financials, hide_index=True, use_container_width=True)
            st.download_button("Download annual financial data (CSV)", financials.to_csv(index=False).encode("utf-8"), f"{symbol}_annual_financials.csv", "text/csv")
    else:
        st.info("Yahoo Finance did not return enough annual financial statement data to build the historical charts.")

    st.markdown("### Financial health checklist")
    checklist = [
        ("Revenue growth", latest.get("Revenue growth"), "Check whether sales growth is consistent and supported by the company's segment commentary."),
        ("Net profit margin", latest.get("Net profit margin"), "Compare margins across years and with companies that have similar business models."),
        ("ROIC", latest.get("Return on invested capital (ROIC)"), "Compare returns on invested capital with the company's cost of capital; this dashboard does not estimate WACC."),
        ("Current ratio", latest.get("Current ratio"), "Assess short-term balance-sheet liquidity; sector context matters."),
        ("Debt-to-equity", latest.get("Debt-to-equity"), "Review leverage alongside cash generation, debt maturities and interest costs."),
        ("Interest coverage", latest.get("Interest coverage"), "Check whether operating earnings comfortably cover interest expense."),
        ("Operating cash flow / net income", latest.get("Operating cash flow / Net income"), "Compare cash generated from operations with accounting profit over multiple years."),
        ("Free cash flow yield", latest.get("Free cash flow yield"), "Review whether free cash flow is positive and repeatable before relying on the yield."),
    ]
    rows = []
    for metric, value, interpretation in checklist:
        if metric in {"Revenue growth", "Net profit margin", "ROIC", "Free cash flow yield"}:
            display_value = _format_percent(value)
        else:
            display_value = _format_ratio(metric, value)
        rows.append({"Indicator": metric, "Latest value": display_value, "What to investigate": interpretation})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("These are research prompts, not automatic pass/fail ratings. A ratio can be strong or weak for reasons specific to the industry, accounting model or business cycle.")


def _format_ratio(metric: str, value: Any) -> str:
    value = _safe_float(value)
    if value is None:
        return "N/A"
    if metric in {
        "Gross profit margin", "Operating margin", "EBITDA margin", "Net profit margin",
        "Return on assets (ROA)", "Return on equity (ROE)", "Return on invested capital (ROIC)",
        "Free cash flow margin", "Debt-to-assets", "Equity ratio", "Free cash flow yield",
        "Earnings yield", "Dividend yield", "Dividend payout ratio", "Capex / Revenue",
        "Revenue growth", "Operating income growth", "Net income growth", "Free cash flow growth",
    }:
        return f"{value:.1%}"
    if metric.startswith("Days ") or metric == "Cash conversion cycle (CCC)":
        return f"{value:,.1f} days"
    if metric in {"Price / earnings (P/E)", "PEG ratio", "Forward P/E", "Price / book (P/B)", "Price / sales (P/S)", "EV / EBITDA", "EV / Sales", "EV / FCF", "Price / operating cash flow", "Debt-to-equity", "Net debt / EBITDA"}:
        return f"{value:,.2f}x"
    return f"{value:,.2f}"


def _prepare_ratio_table(latest: dict[str, Any], period: str) -> pd.DataFrame:
    rows = []
    metadata = ratio_metadata()
    for metric, meta in metadata.items():
        value = latest.get(metric)
        rows.append({
            "Pillar": meta["pillar"],
            "Ratio": metric,
            "Latest value": _format_ratio(metric, value),
            "Period": "Market snapshot" if meta["pillar"] == "Valuation" else period,
            "Formula": meta["formula"],
            "Investor interpretation": meta["interpretation"],
        })
    return pd.DataFrame(rows)


def _build_peer_row(company: dict[str, Any]) -> dict[str, Any]:
    history = calculate_historical_ratios(
        company.get("income"), company.get("balance"), company.get("cashflow"), company.get("info") or {}
    )
    valuation = calculate_valuation_ratios(company.get("info") or {}, history.iloc[0] if not history.empty else None)
    latest = latest_ratio_record(history, valuation)
    row = {
        "Company": company.get("name") or company.get("symbol"),
        "Ticker": company.get("symbol"),
        "Sector": company.get("sector") or "",
        "Industry": company.get("industry") or "",
        "Period": latest.get("Period", "N/A"),
    }
    for metric in RATIO_DEFINITIONS:
        row[metric] = _safe_float(latest.get(metric))
    return row


def _json_safe(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj) if not isinstance(obj, (dict, list, tuple)) else False:
        return None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _fetch_peer(symbol: str):
    company = cached_company_data(symbol)
    row = _build_peer_row(company)
    if not any(row.get(metric) is not None for metric in ["Net profit margin", "Current ratio", "Debt-to-equity", "Asset turnover"]):
        raise ValueError("Financial statements returned too few usable ratios.")
    return row


def _run_research(symbol: str, gemini_key: str, gemini_model: str, days: int, manual_peers: list[str]):
    company = cached_company_data(symbol)
    try:
        price_history = cached_price_history(symbol, "5y")
    except Exception:
        price_history = pd.DataFrame()
    history = calculate_historical_ratios(
        company.get("income"), company.get("balance"), company.get("cashflow"), company.get("info") or {}
    )
    valuation = calculate_valuation_ratios(company.get("info") or {}, history.iloc[0] if not history.empty else None)
    latest = latest_ratio_record(history, valuation)
    period = str(latest.get("Period", "Not available"))

    brief = company_brief(company, api_key=gemini_key, model=gemini_model)
    articles = cached_news(symbol, company.get("name") or symbol, days, bool(os.getenv("X_BEARER_TOKEN", "").strip()))
    news_analysis = analyse_news(company.get("name") or symbol, symbol, articles, api_key=gemini_key, model=gemini_model)

    competitor_error = None
    try:
        competitor_suggestions = generate_competitors(company, api_key=gemini_key, model=gemini_model, limit=10)
    except Exception as exc:
        competitor_suggestions = []
        competitor_error = str(exc)

    # Explicit user-provided symbols are appended and take precedence over duplicate AI suggestions.
    candidates = []
    seen = {symbol.upper()}
    for peer_symbol in manual_peers:
        peer_symbol = peer_symbol.strip().upper()
        if peer_symbol and peer_symbol not in seen:
            candidates.append({"name": peer_symbol, "ticker": peer_symbol, "exchange": "User supplied", "reason": "Manually added by user"})
            seen.add(peer_symbol)
    for item in competitor_suggestions:
        peer_symbol = item.get("ticker", "").upper().strip()
        if peer_symbol and peer_symbol not in seen and len(candidates) < 10:
            candidates.append(item)
            seen.add(peer_symbol)

    peer_rows, peer_errors = [], []
    if candidates:
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_candidate = {
                executor.submit(_fetch_peer, item["ticker"]): item for item in candidates[:10]
            }
            for future in as_completed(future_to_candidate):
                candidate = future_to_candidate[future]
                try:
                    row = future.result()
                    row["AI suggested name"] = candidate.get("name", "")
                    row["Why considered a peer"] = candidate.get("reason", "")
                    peer_rows.append(row)
                except Exception as exc:
                    peer_errors.append({"ticker": candidate.get("ticker"), "name": candidate.get("name"), "error": str(exc)})

    # Put the target firm first, followed by peers, for every peer-ratio view.
    target_row = _build_peer_row(company)
    comparison_rows = [target_row] + sorted(peer_rows, key=lambda row: row.get("Company", ""))
    comparison_payload = {
        "target_company": target_row,
        "peer_companies": peer_rows,
        "metric_definitions": {k: {"pillar": v[0], "formula": v[1]} for k, v in RATIO_DEFINITIONS.items()},
    }
    commentary = peer_comparison_commentary(company.get("name") or symbol, _json_safe(comparison_payload), api_key=gemini_key, model=gemini_model)

    return {
        "company": company,
        "price_history": price_history,
        "history": history,
        "valuation": valuation,
        "latest": latest,
        "period": period,
        "brief": brief,
        "articles": articles,
        "news_analysis": news_analysis,
        "competitor_suggestions": competitor_suggestions,
        "competitor_error": competitor_error,
        "peer_rows": peer_rows,
        "peer_errors": peer_errors,
        "comparison_rows": comparison_rows,
        "commentary": commentary,
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


# ----------------------------- Sidebar controls -----------------------------
with st.sidebar:
    if _expected_access_password and st.button("Log out", use_container_width=True):
        st.session_state["dashboard_authenticated"] = False
        st.rerun()
    st.header("Research inputs")
    gemini_key = st.text_input(
        "Gemini API key",
        value=_configured_value("GEMINI_API_KEY"),
        type="password",
        help="Use a key from Google AI Studio. It is used for this session and is not written to the project files.",
    )
    if gemini_key.strip():
        os.environ["GEMINI_API_KEY"] = gemini_key.strip()
    gemini_model = st.text_input("Gemini model", value=_configured_value("GEMINI_MODEL", "gemini-flash-latest"))
    gemini_fallback_model = st.text_input(
        "Gemini fallback model",
        value=_configured_value("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"),
        help="Used automatically only when the primary model returns HTTP 503 after retries. A stable Flash-Lite model is selected by default.",
    )
    if gemini_fallback_model.strip():
        os.environ["GEMINI_FALLBACK_MODEL"] = gemini_fallback_model.strip()
    x_token = st.text_input(
        "X API bearer token (optional)",
        value=_configured_value("X_BEARER_TOKEN"),
        type="password",
        help="Optional. X recent-search access depends on your X developer plan. News still works without it.",
    )
    if x_token.strip():
        os.environ["X_BEARER_TOKEN"] = x_token.strip()
    st.divider()
    st.caption("News lookback")
    news_days = st.select_slider("Look back (days)", options=[7, 14, 30, 60, 90], value=30)
    st.caption("Peer symbols")
    manual_peer_text = st.text_area(
        "Optional: add or override peer tickers",
        placeholder="Example: MSFT, ORCL, SAP",
        height=80,
        help="These are added before Gemini's peer suggestions. Enter Yahoo Finance symbols, separated by commas.",
    )
    st.caption("Data source: Yahoo Finance via yfinance; qualitative analysis: Gemini.")

if not gemini_key.strip():
    st.warning("Add your Gemini API key in the sidebar to enable the company brief, competitor discovery and AI news/peer analysis. Financial ratios and raw news retrieval can still run without it.")

# ----------------------------- Search workflow -----------------------------
st.subheader("1. Find a listed company")
with st.form("company_search_form", clear_on_submit=False):
    query = st.text_input("Company name or Yahoo Finance ticker", placeholder="e.g. Infosys, Reliance Industries, AAPL, MSFT")
    search_submitted = st.form_submit_button("Search company", type="primary")

if search_submitted:
    st.session_state.pop("research_result", None)
    with st.spinner("Searching Yahoo Finance listings..."):
        try:
            matches = cached_search(query)
            st.session_state["ticker_matches"] = matches
            st.session_state["ticker_query"] = query
        except Exception as exc:
            st.error(f"Search failed: {exc}")

matches = st.session_state.get("ticker_matches", [])
if matches:
    labels = [f"{m['name']}  |  {m['symbol']}  |  {m.get('exchange', '')}" for m in matches]
    selected_label = st.selectbox("Select the correct listed company", labels, index=0)
    selected_index = labels.index(selected_label)
    selected_ticker = matches[selected_index]["symbol"]
    selected_meta = matches[selected_index]
    st.caption(f"Selected listing: {selected_meta.get('name')} · {selected_meta.get('type')} · {selected_meta.get('exchange')}")
    manual_peers = [p.strip().upper() for p in manual_peer_text.split(",") if p.strip()]
    run = st.button("Run full investor research", type="primary", use_container_width=True)
    if run:
        if not gemini_key.strip():
            st.warning("For the complete workflow, add a Gemini API key in the sidebar. You can still run the numeric and raw-news sections without Gemini, but company brief/competitors/AI summaries will be limited.")
        with st.spinner("Collecting financial statements, calculating ratios, reviewing news and benchmarking peers. This can take a few minutes..."):
            try:
                result = _run_research(selected_ticker, gemini_key.strip(), gemini_model.strip() or "gemini-flash-latest", news_days, manual_peers)
                st.session_state["research_result"] = result
                st.session_state["research_ticker"] = selected_ticker
            except Exception as exc:
                st.error(f"Could not complete the analysis for {selected_ticker}: {exc}")
                st.exception(exc)

result = st.session_state.get("research_result")
if result and matches:
    active_symbol = matches[selected_index]["symbol"]
    if result["company"].get("symbol") != active_symbol:
        result = None

if result:
    company = result["company"]
    name = company.get("name") or company.get("symbol")
    symbol = company.get("symbol")
    st.divider()
    st.markdown(f"## {name} <span class='small-muted'>({symbol})</span>", unsafe_allow_html=True)
    st.caption(f"{company.get('sector') or 'Sector not reported'} · {company.get('industry') or 'Industry not reported'} · {company.get('country') or ''} · Research generated {result['created_at']}")
    st.info("This dashboard is a screening and research aid, not personalised investment advice. Verify key figures against audited annual reports, exchange filings and company disclosures before investing.")

    tabs = st.tabs(["Investor dashboard", "Company overview", "Financial ratios", "News intelligence", "Peer comparison", "Methodology & caveats"])

    # ----------------------------- Investor dashboard -----------------------------
    with tabs[0]:
        st.caption("A retail-investor view of price action, business performance, cash generation, leverage and valuation context.")
        _render_investor_dashboard(result)

    # ----------------------------- Company overview -----------------------------
    with tabs[1]:
        st.subheader("What the company does")
        st.write(result["brief"])
        snapshot = market_snapshot(company)
        columns = st.columns(4)
        metrics = [
            ("Share price", snapshot.get("Price"), company.get("currency", "")),
            ("Market capitalisation", snapshot.get("Market cap"), company.get("currency", "")),
            ("52-week high", snapshot.get("52-week high"), company.get("currency", "")),
            ("52-week low", snapshot.get("52-week low"), company.get("currency", "")),
        ]
        for col, (label, value, currency) in zip(columns, metrics):
            if value is None:
                display = "N/A"
            elif label == "Market capitalisation":
                try:
                    n = float(value)
                    if abs(n) >= 1e12:
                        display = f"{currency} {n/1e12:,.2f}T"
                    elif abs(n) >= 1e9:
                        display = f"{currency} {n/1e9:,.2f}B"
                    elif abs(n) >= 1e7:
                        display = f"{currency} {n/1e7:,.2f}Cr"
                    else:
                        display = f"{currency} {n:,.2f}"
                except Exception:
                    display = str(value)
            else:
                display = f"{currency} {value:,.2f}" if isinstance(value, (int, float)) else str(value)
            col.metric(label, display)
        left, right = st.columns(2)
        with left:
            st.markdown("**Business information**")
            st.write(f"- **Website:** {company.get('website') or 'Not reported'}")
            st.write(f"- **Employees:** {company.get('employees') or 'Not reported'}")
            st.write(f"- **Exchange:** {company.get('exchange') or 'Not reported'}")
            st.write(f"- **Reporting currency:** {company.get('currency') or 'Not reported'}")
        with right:
            st.markdown("**Market snapshot**")
            snapshot_df = pd.DataFrame([{"Metric": k, "Value": str(v) if v is not None else "N/A"} for k, v in snapshot.items()])
            st.dataframe(snapshot_df, hide_index=True, use_container_width=True)
        if company.get("business_summary"):
            with st.expander("View original Yahoo Finance business description"):
                st.write(company["business_summary"])

    # ----------------------------- Financial ratios -----------------------------
    with tabs[2]:
        st.subheader("Five-pillar financial ratio analysis")
        st.caption("Annual ratios are calculated from reported statements. Valuation ratios are based on the latest available market quote and quote statistics, so their date may differ from the annual statement period.")
        latest_table = _prepare_ratio_table(result["latest"], result["period"])
        pillar_filter = st.multiselect("Filter pillars", ["Profitability", "Liquidity", "Solvency", "Efficiency", "Valuation"], default=["Profitability", "Liquidity", "Solvency", "Efficiency", "Valuation"])
        filtered = latest_table[latest_table["Pillar"].isin(pillar_filter)]
        st.dataframe(filtered, hide_index=True, use_container_width=True, height=650)
        st.download_button(
            "Download all latest ratios (CSV)",
            data=latest_table.to_csv(index=False).encode("utf-8"),
            file_name=f"{symbol}_latest_ratios.csv",
            mime="text/csv",
        )

        history = result["history"].copy()
        if not history.empty and len(history.columns) > 1:
            st.markdown("### Historical trend")
            annual_metrics = [c for c in history.columns if c != "Period"]
            chosen_metric = st.selectbox("Choose ratio to trend", annual_metrics, index=annual_metrics.index("Net profit margin") if "Net profit margin" in annual_metrics else 0)
            chart_df = history[["Period", chosen_metric]].copy()
            chart_df[chosen_metric] = pd.to_numeric(chart_df[chosen_metric], errors="coerce")
            chart_df = chart_df.dropna().sort_values("Period")
            if not chart_df.empty:
                fig = px.line(chart_df, x="Period", y=chosen_metric, markers=True, title=f"{chosen_metric} — annual trend")
                fig.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig, use_container_width=True)
            hist_display = history.copy()
            for col in annual_metrics:
                hist_display[col] = hist_display[col].apply(lambda x: _format_ratio(col, x))
            st.markdown("### Historical ratio table")
            st.dataframe(hist_display, hide_index=True, use_container_width=True)
            st.download_button(
                "Download historical financial ratios (CSV)",
                data=history.to_csv(index=False).encode("utf-8"),
                file_name=f"{symbol}_historical_ratios.csv",
                mime="text/csv",
            )
        else:
            st.warning("Historical annual statement data is limited. Check the exchange listing or refer to the company's annual reports.")

        st.markdown("### Quick interpretation guide")
        st.write("A ratio is a signal, not a standalone verdict. Compare trends across several years, peer distributions, business models, accounting policies and the economic cycle.")

    # ----------------------------- News intelligence -----------------------------
    with tabs[3]:
        st.subheader("Recent news and investor relevance")
        news_analysis = result["news_analysis"]
        tone = news_analysis.get("overall_tone", "Insufficient data")
        st.metric("Overall news tone (Gemini assessment)", tone)
        st.write(news_analysis.get("executive_summary", "No news summary available."))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Potential catalysts**")
            catalysts = news_analysis.get("potential_catalysts") or []
            if catalysts:
                for item in catalysts:
                    st.write(f"- {item}")
            else:
                st.caption("None identified from the retrieved sample.")
        with c2:
            st.markdown("**Risks to monitor**")
            risks = news_analysis.get("risks_to_monitor") or []
            if risks:
                for item in risks:
                    st.write(f"- {item}")
            else:
                st.caption("None identified from the retrieved sample.")

        article_assessments = {str(item.get("id")): item for item in news_analysis.get("items", []) if isinstance(item, dict)}
        articles = result.get("articles", [])
        st.markdown(f"### Retrieved articles and posts ({len(articles)})")
        if not articles:
            st.warning("No articles were returned. Try extending the lookback window or checking the company spelling/ticker.")
        for idx, article in enumerate(articles, 1):
            assessment = article_assessments.get(str(idx), {})
            headline = article.get("title", "Untitled")
            source = article.get("source", "Unknown source")
            date = article.get("published", "Date not provided")
            impact = assessment.get("impact", "Not assessed")
            sentiment = assessment.get("sentiment", "Not assessed")
            with st.expander(f"{idx}. {headline}  |  {impact} impact · {sentiment}"):
                st.caption(f"{source} · {date}")
                if article.get("summary"):
                    st.write(article["summary"])
                if assessment.get("why_it_matters"):
                    st.write(f"**Why it may matter:** {assessment['why_it_matters']}")
                st.markdown(f"[Open original source]({article.get('url')})")
        if articles:
            news_export = pd.DataFrame(articles)
            st.download_button("Download news feed (CSV)", news_export.to_csv(index=False).encode("utf-8"), f"{symbol}_news.csv", "text/csv")
        if not gemini_key.strip():
            st.caption("Add a Gemini API key to enable article-level impact and sentiment assessments. Raw source links are shown above.")
        st.caption("Coverage note: this is a public-web news sample, not an exhaustive archive. Social posts may be unavailable without eligible X API access.")

    # ----------------------------- Peer comparison -----------------------------
    with tabs[4]:
        st.subheader("Direct competitor benchmarking")
        suggestions = result.get("competitor_suggestions", [])
        if result.get("competitor_error"):
            st.warning(f"Gemini competitor discovery could not be completed: {result['competitor_error']}")
        if suggestions:
            st.markdown("**Gemini's suggested direct competitors**")
            suggestions_df = pd.DataFrame(suggestions)
            st.dataframe(suggestions_df, hide_index=True, use_container_width=True)
        else:
            st.info("No AI competitor suggestions are available. Add competitor ticker symbols in the sidebar and run the analysis again.")

        peer_rows = result.get("peer_rows", [])
        peer_errors = result.get("peer_errors", [])
        if peer_rows:
            st.markdown(f"### Verified peer financials ({len(peer_rows)} peers + target company)")
            st.caption("A peer is included in the ratio matrix only when Yahoo Finance returned usable annual statements. Ticker existence alone is not treated as financial validation.")
            comparison_df = pd.DataFrame(result["comparison_rows"])
            identity_cols = ["Company", "Ticker", "Sector", "Period"]
            ratio_cols = list(RATIO_DEFINITIONS.keys())
            all_cols = identity_cols + ratio_cols
            compare_pillar = st.selectbox("Compare pillar", ["All pillars", "Profitability", "Liquidity", "Solvency", "Efficiency", "Valuation"])
            if compare_pillar == "All pillars":
                selected_ratio_cols = ratio_cols
            else:
                selected_ratio_cols = [m for m, meta in RATIO_DEFINITIONS.items() if meta[0] == compare_pillar]
            view_cols = identity_cols + selected_ratio_cols
            display_df = comparison_df[[c for c in view_cols if c in comparison_df.columns]].copy()
            for metric in selected_ratio_cols:
                if metric in display_df.columns:
                    display_df[metric] = display_df[metric].apply(lambda x: _format_ratio(metric, x))
            st.dataframe(display_df, hide_index=True, use_container_width=True, height=540)
            st.download_button(
                "Download full peer ratio matrix (CSV)",
                data=comparison_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{symbol}_peer_comparison.csv",
                mime="text/csv",
            )
            st.markdown("### Peer comparison — selected indicators")
            chart_metrics = [m for m in ["Net profit margin", "Return on equity (ROE)", "Current ratio", "Debt-to-equity", "Asset turnover", "Price / earnings (P/E)"] if m in comparison_df.columns]
            chart_metric = st.selectbox("Metric to compare", chart_metrics)
            chart_data = comparison_df[["Company", chart_metric]].copy()
            chart_data[chart_metric] = pd.to_numeric(chart_data[chart_metric], errors="coerce")
            chart_data = chart_data.dropna()
            if not chart_data.empty:
                fig = px.bar(chart_data, x="Company", y=chart_metric, title=f"Peer comparison: {chart_metric}", text_auto=".2f")
                fig.update_layout(height=380, xaxis_tickangle=-25, margin=dict(l=10, r=10, t=50, b=80))
                st.plotly_chart(fig, use_container_width=True)
            if {"Price / earnings (P/E)", "Return on equity (ROE)"}.issubset(comparison_df.columns):
                st.markdown("### Valuation vs returns — peer map")
                scatter = comparison_df[["Company", "Price / earnings (P/E)", "Return on equity (ROE)"]].copy()
                scatter["Price / earnings (P/E)"] = pd.to_numeric(scatter["Price / earnings (P/E)"], errors="coerce")
                scatter["Return on equity (ROE)"] = pd.to_numeric(scatter["Return on equity (ROE)"], errors="coerce")
                scatter = scatter.dropna()
                scatter = scatter[(scatter["Price / earnings (P/E)"] > 0) & (scatter["Price / earnings (P/E)"] < 150)]
                if len(scatter) > 1:
                    fig = px.scatter(scatter, x="Price / earnings (P/E)", y="Return on equity (ROE)", text="Company", hover_name="Company", title="P/E vs ROE")
                    fig.update_traces(textposition="top center")
                    fig.update_layout(height=400, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10), yaxis_tickformat=".0%")
                    st.plotly_chart(fig, use_container_width=True)
            st.markdown("### Gemini's peer interpretation")
            st.write(result.get("commentary", "No comparison commentary available."))
        else:
            st.warning("No competitor financial statements could be validated. Add Yahoo Finance ticker symbols in the sidebar, check exchange suffixes (for example, .NS for NSE India), and rerun.")
        if peer_errors:
            with st.expander(f"Peer tickers not included ({len(peer_errors)}) — see retrieval issues"):
                st.dataframe(pd.DataFrame(peer_errors), hide_index=True, use_container_width=True)

    # ----------------------------- Methodology -----------------------------
    with tabs[5]:
        st.subheader("Ratio definitions and calculation notes")
        metadata = ratio_metadata()
        definitions_df = pd.DataFrame([
            {"Pillar": meta["pillar"], "Ratio": metric, "Formula": meta["formula"], "What it indicates": meta["interpretation"]}
            for metric, meta in metadata.items()
        ])
        st.dataframe(definitions_df, hide_index=True, use_container_width=True, height=680)
        st.markdown("### Important limitations")
        limitations = [
            "**Five pillars:** Profitability, liquidity, solvency, efficiency and valuation. Some investment frameworks use different pillar groupings; valuation is included as the fifth pillar because it is essential to an investor's entry-price decision.",
            "**Source coverage:** yfinance is an open-source interface to Yahoo Finance's publicly available data. Coverage, refresh timing, statement labels and historical depth vary by company and exchange. It is not an official exchange feed.",
            "**Accounting differences:** Ratios can be distorted by one-off gains/losses, acquisitions, leases, exceptional items, different fiscal year ends, currency translation or changes in accounting policy.",
            "**Sector comparability:** Current/quick ratios and debt/equity can be less meaningful for banks, insurers, NBFCs, brokers, REITs and other financial businesses. Inventory/receivable/payable ratios are generally not meaningful for many service and financial firms.",
            "**Averages:** Where possible, turnover and return ratios use average opening/closing balance-sheet values. If the previous year is unavailable, the current closing balance is used, which can reduce comparability.",
            "**Cash conversion cycle:** Uses cost of revenue as a proxy for purchases in payable turnover and may not reflect supplier purchases exactly.",
            "**Valuation:** P/E, P/B, P/S and EV multiples use Yahoo quote fields where available. FCF yield / earnings yield may use statement or quote data with different reporting periods. Always check the as-of date and definitions.",
            "**Negative values:** Negative earnings, equity, EBITDA or working capital can make common multiples mathematically calculable but economically misleading. Interpret them with care.",
            "**News:** Yahoo Finance, Google News RSS and GDELT coverage is a retrieved sample. X integration is optional and depends on your API access. Gemini only sees headlines/snippets passed to it; it does not independently verify the underlying story.",
            "**AI-generated content:** Gemini's company descriptions, competitor suggestions and qualitative interpretations can contain errors. Competitor tickers are checked by attempting to retrieve statements, but strategic relevance still requires human review.",
            "**No investment recommendation:** This dashboard does not calculate intrinsic value, forecast cash flows or assess your risk tolerance. It is not a buy/sell signal or investment advice.",
        ]
        for item in limitations:
            st.markdown(f"- {item}")
        st.markdown("### Sources and verification")
        st.markdown("- [Yahoo Finance](https://finance.yahoo.com/) — quotes, company profile, statements and news.")
        st.markdown("- [yfinance documentation](https://ranaroussi.github.io/yfinance/) — Python interface documentation and usage limitations.")
        st.markdown("- [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/) — Gemini API client documentation.")
        st.markdown("- [GDELT Project](https://www.gdeltproject.org/) — public global news data.")

else:
    st.markdown("### How to use the dashboard")
    st.write("1. Add your Gemini API key in the sidebar. 2. Search for a company name or ticker. 3. Select the correct exchange listing. 4. Run the analysis. 5. Review ratios, news and peers, then export the tables as CSV.")
    st.write("For Indian listings, Yahoo Finance symbols often use `.NS` (NSE) or `.BO` (BSE), for example `RELIANCE.NS` or `TCS.NS`. Always confirm that the selected listing is the right share class and exchange.")
    st.info("Tip: You can enter up to 10 direct peer tickers in the sidebar to supplement or override Gemini's peer suggestions.")
