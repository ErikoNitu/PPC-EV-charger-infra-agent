"""Shared download helper for the data fetchers.

Raw responses are cached on disk so reruns are idempotent and do not hit the source again.
Cache files live under `data/` and are gitignored; nothing downloaded is ever committed.
"""
from __future__ import annotations

import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "gridsight-data-fetcher/0.1"
TIMEOUT_S = 120


def build_url(base: str, params: dict[str, object]) -> str:
    """Return `base` with `params` as a query string. `base` must be a fixed, documented constant."""
    return f"{base}?{urllib.parse.urlencode(params)}"


def cached_get(url: str, cache_path: Path | None, *, timeout: float = TIMEOUT_S) -> bytes:
    """GET `url` and return the body; reuse `cache_path` when it already exists."""
    if cache_path is not None and cache_path.exists():
        return cache_path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed documented URLs only
        body = response.read()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(body)
    return body


def sha256_hex(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()
