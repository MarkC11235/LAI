"""Web search (SearXNG -> DuckDuckGo), live weather (Open-Meteo), and SSRF-safe webpage fetch."""

from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from jarvis.server.db import JarvisDB

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_DDG_LINK_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_DDG_SNIPPET_RE = re.compile(
    r'class="result__snippet"[^>]*>(.*?)</(?:a|div|span)>',
    re.DOTALL | re.IGNORECASE,
)

_WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _is_disallowed_ip(addr: str) -> bool:
    """Anything that is not a globally routable unicast address.

    `is_global` rather than `is_private`: the private ranges omit 100.64.0.0/10
    (CGNAT), which is where Tailscale puts this host and every tailnet device.
    IPv4-mapped IPv6 is unwrapped so ::ffff:10.0.0.1 is judged as 10.0.0.1.
    """
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


def assert_public_url(url: str) -> str:
    """Validate that `url` is public http(s) and does not resolve to loopback/private/link-local IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("url must start with http:// or https://")

    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError("Refusing to fetch local or private network addresses.")

    try:
        if _is_disallowed_ip(host):
            raise ValueError("Refusing to fetch loopback, private, or link-local IP addresses.")
        return url.strip()
    except ValueError as exc:
        if "Refusing" in str(exc):
            raise

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host '{host}': {exc}") from exc

    resolved_ips = {info[4][0] for info in infos if info[4]}
    if not resolved_ips:
        raise ValueError(f"Host '{host}' did not resolve to an IP address.")
    for ip_str in resolved_ips:
        if _is_disallowed_ip(ip_str):
            raise ValueError(f"Refusing to fetch non-public address ({ip_str}).")
    return url.strip()


async def web_search(searxng_url: str, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("query cannot be empty")
    max_results = max(1, min(int(args.get("max_results") or 5), 10))
    diagnostics: list[str] = []

    # 1. Prefer local SearXNG if running (12s timeout so multi-engine queries finish)
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(
                f"{searxng_url.rstrip('/')}/search",
                params={"q": query, "format": "json"},
                headers={"Accept": "application/json"},
            )
            if resp.status_code == 200:
                payload = resp.json()
                raw_results = payload.get("results") or []
                if raw_results:
                    return {
                        "engine": "searxng",
                        "query": query,
                        "results": [
                            {
                                "title": str(r.get("title") or "").strip(),
                                "url": str(r.get("url") or "").strip(),
                                "snippet": str(r.get("content") or "").strip()[:320],
                            }
                            for r in raw_results[:max_results]
                        ],
                    }
                unresp = payload.get("unresponsive_engines") or []
                diagnostics.append(f"searxng returned 0 results (unresponsive_engines={unresp[:6]})")
            else:
                diagnostics.append(f"searxng HTTP {resp.status_code}")
    except (httpx.HTTPError, ValueError) as exc:
        diagnostics.append(f"searxng unreachable ({type(exc).__name__})")

    # 2. DuckDuckGo HTML fallback when SearXNG is offline or empty
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            resp = await client.get("https://html.duckduckgo.com/html/", params={"q": query})
            body = resp.text
            if resp.status_code == 202 or "anomaly-modal" in body or "challenge" in body.lower():
                diagnostics.append(f"duckduckgo bot-check (HTTP {resp.status_code})")
            elif resp.status_code == 200:
                links = _DDG_LINK_RE.findall(body)
                snippets = _DDG_SNIPPET_RE.findall(body)
                results: list[dict[str, str]] = []
                for idx, (raw_href, raw_title) in enumerate(links[:max_results]):
                    href = html.unescape(raw_href)
                    parsed = urlparse(href)
                    qs = parse_qs(parsed.query)
                    final_url = unquote(qs["uddg"][0]) if qs.get("uddg") else href
                    title = _WS_RE.sub(" ", _HTML_TAG_RE.sub(" ", html.unescape(raw_title))).strip()
                    snip = ""
                    if idx < len(snippets):
                        snip = _WS_RE.sub(
                            " ", _HTML_TAG_RE.sub(" ", html.unescape(snippets[idx])),
                        ).strip()
                    if title or final_url:
                        results.append({"title": title, "url": final_url, "snippet": snip[:320]})
                if results:
                    return {"engine": "duckduckgo", "query": query, "results": results}
                diagnostics.append("duckduckgo returned 0 parsed results")
            else:
                diagnostics.append(f"duckduckgo HTTP {resp.status_code}")
    except httpx.HTTPError as exc:
        diagnostics.append(f"duckduckgo error ({type(exc).__name__})")

    return {
        "engine": "none",
        "query": query,
        "results": [],
        "error": (
            "No search backend returned results ("
            + "; ".join(diagnostics)
            + "). Do not keep retrying web_search — report the issue concisely to the user."
        ),
    }


async def get_weather(db: JarvisDB, args: dict[str, Any]) -> dict[str, Any]:
    settings = db.get_settings()
    location = str(args.get("location") or settings.get("default_location") or "").strip()
    if not location:
        return {
            "error": (
                "No location specified and Default Location is not set yet. "
                "Ask the user what city to check (or mention Default Location in Settings)."
            ),
        }
    days = max(1, min(int(args.get("days") or 3), 7))

    async with httpx.AsyncClient(timeout=10.0) as client:
        geo = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        )
        geo.raise_for_status()
        geo_results = (geo.json() or {}).get("results") or []
        if not geo_results:
            return {"error": f"Could not find geographic coordinates for '{location}'."}

        place = geo_results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        place_label = ", ".join(
            str(p) for p in (place.get("name"), place.get("admin1"), place.get("country")) if p
        )

        fc = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "timezone": "auto",
                "forecast_days": days,
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
            },
        )
        fc.raise_for_status()
        data = fc.json()

    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    precips = daily.get("precipitation_probability_max") or []

    def _f_to_c(f: Any) -> float | None:
        return round((float(f) - 32.0) * 5.0 / 9.0, 1) if isinstance(f, (int, float)) else None

    forecast = []
    for i, dt in enumerate(dates):
        code = int(codes[i]) if i < len(codes) and codes[i] is not None else -1
        hi_f = highs[i] if i < len(highs) else None
        lo_f = lows[i] if i < len(lows) else None
        forecast.append({
            "date": dt,
            "condition": _WMO_CODES.get(code, f"code {code}"),
            "high_f": hi_f,
            "low_f": lo_f,
            "high_c": _f_to_c(hi_f),
            "low_c": _f_to_c(lo_f),
            "precip_chance_pct": precips[i] if i < len(precips) else None,
        })

    cur_code = int(cur.get("weather_code")) if cur.get("weather_code") is not None else -1
    return {
        "location": place_label,
        "timezone": data.get("timezone"),
        "current": {
            "condition": _WMO_CODES.get(cur_code, f"code {cur_code}"),
            "temp_f": cur.get("temperature_2m"),
            "temp_c": _f_to_c(cur.get("temperature_2m")),
            "feels_like_f": cur.get("apparent_temperature"),
            "wind_mph": cur.get("wind_speed_10m"),
        },
        "daily_forecast": forecast,
    }


async def fetch_webpage(args: dict[str, Any]) -> dict[str, Any]:
    url = await asyncio.to_thread(assert_public_url, str(args.get("url") or ""))
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0"}

    async def _guard_redirect(request: httpx.Request) -> None:
        await asyncio.to_thread(assert_public_url, str(request.url))

    async with httpx.AsyncClient(
        timeout=12.0,
        follow_redirects=True,
        max_redirects=5,
        headers=headers,
        event_hooks={"request": [_guard_redirect]},
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        raw = resp.text

    if "html" in ctype.lower() or "<html" in raw[:500].lower():
        stripped = _SCRIPT_STYLE_RE.sub(" ", raw)
        stripped = _HTML_TAG_RE.sub(" ", stripped)
        text = _WS_RE.sub(" ", html.unescape(stripped)).strip()
    else:
        text = raw.strip()
    return {
        "url": str(resp.url),
        "status": resp.status_code,
        "content": text[:7000] + ("\n...[truncated]" if len(text) > 7000 else ""),
    }
