"""Plain HTTP clients for Tavily and Firecrawl, with timeouts and retries."""
import ipaddress
import logging
import time
from urllib.parse import urlparse

import requests

from app.config import settings

log = logging.getLogger("web")
RETRY_STATUS = {429, 500, 502, 503, 504}


class ToolError(Exception):
    """An expected failure that can be shown to the model and the user."""


def post_json(url, *, headers, body, timeout=30, attempts=3, sleep=time.sleep):
    for attempt in range(1, attempts + 1):
        try:
            response = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.RequestException as exc:
            error, retry_after = type(exc).__name__, None
        else:
            if response.ok:
                try:
                    return response.json()
                except ValueError:
                    raise ToolError("service returned invalid JSON")
            if response.status_code not in RETRY_STATUS:
                raise ToolError(f"service returned HTTP {response.status_code}")
            error, retry_after = f"HTTP {response.status_code}", response.headers.get("Retry-After")
        if attempt < attempts:
            delay = float(retry_after) if str(retry_after).isdigit() else 2 ** attempt
            log.warning("%s; retrying in %ss", error, delay)
            sleep(min(delay, 30))
    raise ToolError(f"request failed after {attempts} attempts ({error})")


def is_public_url(url):
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or "." not in host or host.endswith((".local", ".internal")):
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return True  # a domain name, not a raw IP


def tavily_search(query, max_results=5):
    if not settings.tavily_api_key:
        raise ToolError("TAVILY_API_KEY is not set")
    data = post_json("https://api.tavily.com/search",
                     headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
                     body={"query": query, "max_results": max_results})
    return [{"url": r["url"], "title": r.get("title") or r["url"], "content": r.get("content") or ""}
            for r in data.get("results", []) if is_public_url(r.get("url", ""))]


def firecrawl_scrape(url):
    if not is_public_url(url):
        raise ToolError("only public http(s) URLs can be read")
    if not settings.firecrawl_api_key:
        raise ToolError("FIRECRAWL_API_KEY is not set; use search snippets instead")
    data = post_json("https://api.firecrawl.dev/v2/scrape",
                     headers={"Authorization": f"Bearer {settings.firecrawl_api_key}"},
                     body={"url": url, "formats": ["markdown"]}, timeout=60)
    markdown = (data.get("data") or {}).get("markdown") or ""
    if not markdown.strip():
        raise ToolError("page had no readable text")
    return markdown[:40000]
