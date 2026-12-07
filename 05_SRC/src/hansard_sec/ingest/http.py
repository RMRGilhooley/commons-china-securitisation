"""Polite HTTP client: fixed minimum delay between requests, retries with backoff, atomic writes.

Every setting comes from params["ingest"]["http"]. Bot-protection pages (e.g. a Cloudflare
challenge) are treated as a hard failure, never retried or worked around.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)


class FetchError(RuntimeError):
    """A request failed in a way that retrying will not fix."""


class BlockedError(FetchError):
    """The server answered with a bot-protection challenge. We do not circumvent these."""


def _looks_like_challenge(resp: requests.Response) -> bool:
    if resp.status_code not in (403, 503):
        return False
    head = resp.text[:2000] if resp.content else ""
    return "Just a moment" in head or "cf_chl" in head or "challenge-platform" in head


class PoliteSession:
    def __init__(self, http_params: dict):
        self.delay_s = float(http_params["delay_s"])
        self.timeout_s = float(http_params["timeout_s"])
        self._last = 0.0
        self.n_requests = 0
        retry = Retry(
            total=int(http_params["retries"]),
            backoff_factor=float(http_params["backoff_s"]),
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        self.s = requests.Session()
        self.s.headers["User-Agent"] = http_params["user_agent"]
        self.s.mount("https://", HTTPAdapter(max_retries=retry))
        self.s.mount("http://", HTTPAdapter(max_retries=retry))

    def _wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.delay_s:
            time.sleep(self.delay_s - gap)
        self._last = time.monotonic()

    def get(self, url: str, *, params: dict | None = None, allow_404: bool = False,
            method: str = "GET") -> requests.Response | None:
        self._wait()
        self.n_requests += 1
        try:
            resp = self.s.request(method, url, params=params, timeout=self.timeout_s)
        except requests.RequestException as e:
            raise FetchError(f"{method} {url} failed: {e}") from e
        if _looks_like_challenge(resp):
            raise BlockedError(f"{url} returned a bot-protection challenge (HTTP {resp.status_code}).")
        if resp.status_code == 404 and allow_404:
            return None
        if resp.status_code != 200:
            raise FetchError(f"{method} {url} -> HTTP {resp.status_code}: {resp.text[:200]!r}")
        return resp

    def get_json(self, url: str, *, params: dict | None = None, allow_404: bool = False):
        resp = self.get(url, params=params, allow_404=allow_404)
        if resp is None:
            return None
        try:
            return resp.json()
        except ValueError as e:
            raise FetchError(f"{url} did not return JSON: {resp.text[:200]!r}") from e


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temporary file + os.replace so a killed job never leaves a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_connectivity(session: PoliteSession, urls: list[str]) -> None:
    """Fail fast (with a clear message) if this node cannot reach the sources.

    SCRTP compute nodes may have no outbound internet access.
    """
    for url in urls:
        try:
            session.get(url, method="HEAD")
        except FetchError as e:
            raise FetchError(
                f"Cannot reach {url} from this machine ({e}). If this is an SCRTP compute node "
                "without outbound internet access, the ingest stage cannot run here; see the "
                "notes in 05_SRC/hpc/slurm/ingest.sbatch."
            ) from e
    log.info("connectivity OK: %s", ", ".join(urls))
