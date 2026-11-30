"""Yahoo Finance data retrieval helpers (via yfinance)."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def search_tickers(query: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search Yahoo Finance and return likely listed-equity matches."""
    query = (query or "").strip()
    if not query:
        return []
    try:
        results = yf.Search(query, max_results=max_results, news_count=0).quotes or []
    except Exception as exc:
        logger.warning("Yahoo Finance search failed for %s: %s", query, exc)
        results = []
    cleaned = []
    for quote in results:
        quote_type = str(quote.get("quoteType", "")).upper()
        if quote_type and quote_type not in {"EQUITY", "ETF"}:
            continue
        symbol = quote.get("symbol")
        if not symbol:
            continue
        cleaned.append({
            "symbol": symbol,
            "name": quote.get("longname") or quote.get("shortname") or quote.get("name") or symbol,
            "exchange": quote.get("exchDisp") or quote.get("exchange") or "",
            "type": quote_type or "EQUITY",
            "industry": quote.get("industry") or "",
        })
    return cleaned


def _safe_statement(ticker: yf.Ticker, primary: str, fallback: str) -> pd.DataFrame:
    try:
        value = getattr(ticker, primary)
        if isinstance(value, pd.DataFrame) and not value.empty:
            return value
    except Exception:
        pass
    try:
        value = getattr(ticker, fallback)
        if isinstance(value, pd.DataFrame):
            return value
    except Exception:
        pass
    return pd.DataFrame()


def fetch_company_data(symbol: str) -> dict[str, Any]:
    """Fetch profile, annual statements, and current quote data for a ticker."""
    symbol = (symbol or "").strip().upper()
    if not symbol:
        raise ValueError("Please provide a valid Yahoo Finance ticker symbol.")

    ticker = yf.Ticker(symbol)
    info: dict[str, Any] = {}
    try:
        info = ticker.get_info() or {}
    except Exception as exc:
        logger.warning("Could not retrieve full quote info for %s: %s", symbol, exc)
        try:
            info = ticker.info or {}
        except Exception:
            info = {}

    income = _safe_statement(ticker, "income_stmt", "financials")
    balance = _safe_statement(ticker, "balance_sheet", "balancesheet")
    cashflow = _safe_statement(ticker, "cashflow", "cash_flow")

    # A listed share with no statement data is still useful to identify, but not to analyse.
    if income.empty and balance.empty:
        raise ValueError(
            f"Yahoo Finance returned no annual financial statements for {symbol}. "
            "Check the ticker/exchange or try another listed share class."
        )

    try:
        fast_info = dict(ticker.fast_info or {})
    except Exception:
        fast_info = {}

    return {
        "symbol": symbol,
        "name": info.get("longName") or info.get("shortName") or symbol,
        "info": info,
        "fast_info": fast_info,
        "income": income,
        "balance": balance,
        "cashflow": cashflow,
        "business_summary": info.get("longBusinessSummary") or "",
        "sector": info.get("sector") or "",
        "industry": info.get("industry") or "",
        "country": info.get("country") or "",
        "currency": info.get("currency") or fast_info.get("currency") or "",
        "exchange": info.get("exchange") or info.get("fullExchangeName") or "",
        "website": info.get("website") or "",
        "employees": info.get("fullTimeEmployees"),
    }


def market_snapshot(company: dict[str, Any]) -> dict[str, Any]:
    info = company.get("info") or {}
    fast = company.get("fast_info") or {}
    def pick(*keys):
        for key in keys:
            value = info.get(key)
            if value is not None:
                return value
            value = fast.get(key)
            if value is not None:
                return value
        return None
    return {
        "Price": pick("currentPrice", "lastPrice", "regularMarketPrice"),
        "Market cap": pick("marketCap", "market_cap"),
        "Enterprise value": pick("enterpriseValue"),
        "52-week high": pick("fiftyTwoWeekHigh", "yearHigh"),
        "52-week low": pick("fiftyTwoWeekLow", "yearLow"),
        "Beta": pick("beta"),
        "Average volume": pick("averageVolume"),
        "Currency": company.get("currency") or "",
        "Exchange": company.get("exchange") or "",
    }



def fetch_price_history(symbol: str, period: str = "5y") -> pd.DataFrame:
    """Fetch daily split/dividend-adjusted OHLCV history for charting and return analysis."""
    symbol = (symbol or "").strip().upper()
    if not symbol:
        return pd.DataFrame()
    try:
        history = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True, actions=False)
    except Exception as exc:
        logger.warning("Could not retrieve price history for %s: %s", symbol, exc)
        return pd.DataFrame()
    if not isinstance(history, pd.DataFrame) or history.empty:
        return pd.DataFrame()
    keep = [column for column in ["Open", "High", "Low", "Close", "Volume"] if column in history.columns]
    history = history[keep].copy()
    history.index = pd.to_datetime(history.index)
    try:
        if history.index.tz is not None:
            history.index = history.index.tz_localize(None)
    except Exception:
        pass
    history = history[~history.index.duplicated(keep="last")].sort_index()
    return history
