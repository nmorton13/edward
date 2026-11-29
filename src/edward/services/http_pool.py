"""Process-wide HTTP client for model API calls (LLM answers and hosted classifiers).

Reusing one client keeps TCP/TLS connections to the same API host warm across a
processing run instead of reconnecting for every request. It stores no cookies, so
nothing a response sets is replayed on a later request to any host.

Not for fetching arbitrary public URLs: those go through ``network.safe_fetch_url``
with its own SSRF-guarded transport.
"""

from __future__ import annotations

import atexit
import threading
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx

_client: httpx.Client | None = None
_lock = threading.Lock()


def _no_cookie_jar() -> CookieJar:
    return CookieJar(policy=DefaultCookiePolicy(allowed_domains=[]))


def shared_http_client() -> httpx.Client:
    """Return the shared client, creating it on first use.

    Callers pass their own per-request ``timeout``.
    """
    global _client
    with _lock:
        if _client is None or _client.is_closed:
            _client = httpx.Client(cookies=_no_cookie_jar())
        return _client


def close_shared_http_client() -> None:
    """Close the shared client; the next ``shared_http_client`` call opens a new one."""
    global _client
    with _lock:
        if _client is not None:
            _client.close()
            _client = None


atexit.register(close_shared_http_client)
