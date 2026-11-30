"""Public news aggregation: Yahoo Finance, Google News RSS, GDELT, optional X API."""
from __future__ import annotations

import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import requests
import yfinance as yf

logger = logging.getLogger(__name__)
USER_AGENT = "StockResearchDashboard/1.0 (educational research tool)"


def _normalise_article(title: str, source: str, url: str, published: Any = None, summary: str = "") -> dict[str, Any] | None:
    title = re.sub(r"\s+", " ", str(title or "")).strip()
    if not title or not url:
        return None
    if isinstance(published, (int, float)):
        try:
            published = datetime.fromtimestamp(published, tz=timezone.utc).isoformat()
        except Exception:
            published = None
    return {
        "title": title[:300],
        "source": str(source or "Unknown"),
        "url": str(url),
        "published": str(published or "Date not provided"),
        "summary": re.sub(r"\s+", " ", str(summary or "")).strip()[:1200],
    }


def _yahoo_news(symbol: str, limit: int = 20) -> list[dict[str, Any]]:
    items = []
    try:
        raw = yf.Ticker(symbol).get_news(count=limit) or []
    except Exception as exc:
        logger.warning("Yahoo news retrieval failed: %s", exc)
        return items
    for item in raw:
        content = item.get("content", item) if isinstance(item, dict) else {}
        title = content.get("title") or item.get("title")
        canonical = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        url = canonical.get("url") if isinstance(canonical, dict) else canonical
        if not url:
            url = item.get("link") or item.get("url")
        provider = content.get("provider") or {}
        source = provider.get("displayName") if isinstance(provider, dict) else provider
        pub = content.get("pubDate") or content.get("displayTime") or item.get("providerPublishTime")
        summary = content.get("summary") or content.get("description") or ""
        article = _normalise_article(title, source or "Yahoo Finance", url, pub, summary)
        if article:
            items.append(article)
    return items


def _google_news(query: str, limit: int = 15) -> list[dict[str, Any]]:
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    items = []
    try:
        response = requests.get(url, timeout=15, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for node in root.findall("./channel/item")[:limit]:
            title = node.findtext("title")
            link = node.findtext("link")
            pub = node.findtext("pubDate")
            source = node.findtext("source") or "Google News"
            description = node.findtext("description") or ""
            article = _normalise_article(title, source, link, pub, description)
            if article:
                items.append(article)
    except Exception as exc:
        logger.warning("Google News RSS retrieval failed: %s", exc)
    return items


def _gdelt_news(query: str, limit: int = 15, days: int = 30) -> list[dict[str, Any]]:
    params = {
        "query": f'"{query}"',
        "mode": "ArtList",
        "format": "json",
        "maxrecords": min(max(limit, 1), 50),
        "sort": "HybridRel",
        "timespan": f"{days}d",
    }
    items = []
    try:
        response = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params=params,
            timeout=20,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
        payload = response.json()
        for row in payload.get("articles", []):
            pub = row.get("seendate")
            if pub and len(pub) == 14:
                pub = datetime.strptime(pub, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).isoformat()
            article = _normalise_article(
                row.get("title"), row.get("domain") or row.get("sourceCountry") or "GDELT",
                row.get("url"), pub, row.get("description") or row.get("snippet") or "",
            )
            if article:
                items.append(article)
    except Exception as exc:
        logger.warning("GDELT retrieval failed: %s", exc)
    return items


def _x_api_news(symbol: str, company_name: str, limit: int = 10) -> list[dict[str, Any]]:
    """Optional X recent-search integration; requires an eligible X API bearer token."""
    token = os.getenv("X_BEARER_TOKEN", "").strip()
    if not token:
        return []
    query = f'("{company_name}" OR ${symbol}) -is:retweet lang:en'
    url = "https://api.x.com/2/tweets/search/recent"
    try:
        response = requests.get(
            url,
            headers={"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT},
            params={"query": query, "max_results": max(10, min(limit, 100)), "tweet.fields": "created_at,public_metrics,lang"},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        items = []
        for tweet in payload.get("data", []):
            tweet_id = tweet.get("id")
            likes = (tweet.get("public_metrics") or {}).get("like_count", 0)
            title = (tweet.get("text") or "").replace("\n", " ")
            article = _normalise_article(
                title, f"X post ({likes} likes)", f"https://x.com/i/web/status/{tweet_id}",
                tweet.get("created_at"), "",
            )
            if article:
                items.append(article)
        return items
    except Exception as exc:
        logger.warning("X API retrieval failed: %s", exc)
        return []


def fetch_company_news(symbol: str, company_name: str, limit: int = 30, days: int = 30, include_x: bool = True) -> list[dict[str, Any]]:
    """Collect and deduplicate recent public articles/posts across available sources."""
    symbol = (symbol or "").upper().strip()
    company_name = (company_name or symbol).strip()
    sources = []
    sources.extend(_yahoo_news(symbol, limit=limit))
    sources.extend(_google_news(f'"{company_name}" stock OR company', limit=limit))
    sources.extend(_gdelt_news(company_name, limit=limit, days=days))
    if include_x:
        sources.extend(_x_api_news(symbol, company_name, limit=min(20, limit)))

    deduped: dict[str, dict[str, Any]] = {}
    for item in sources:
        key = re.sub(r"[^a-z0-9]", "", item["title"].lower())[:180]
        if key and key not in deduped:
            deduped[key] = item
    results = list(deduped.values())

    def _sort_key(article):
        value = article.get("published", "")
        try:
            # ISO timestamps and common RFC date strings sort reasonably after conversion.
            from email.utils import parsedate_to_datetime
            dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if "T" in value else parsedate_to_datetime(value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            return 0
    results.sort(key=_sort_key, reverse=True)
    return results[:limit]
