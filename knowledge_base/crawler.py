"""Polite, resumable crawler for official Qatar government sources.

Features: domain allowlist, robots.txt compliance, conservative rate limiting per host, timeouts,
bounded retries with backoff, canonical-URL de-duplication, content hashing + change detection,
structured JSONL crawl log, failed-page report, resumable state, optional PDF text extraction.

It never logs in, never submits forms, never bypasses CAPTCHAs or access controls and only issues
GET requests to public pages on allow-listed government domains.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional
from urllib.parse import urlparse

from .textutil import canonical_url, sha256_text

ALLOWED_DOMAINS = (
    "hukoomi.gov.qa", "gov.qa", "moi.gov.qa", "data.gov.qa", "moci.gov.qa", "mol.gov.qa", "moj.gov.qa",
    "km.com.qa", "km.qa", "mme.gov.qa", "edu.gov.qa", "mot.gov.qa", "customs.gov.qa", "dhareeba.gov.qa",
    "sak.gov.qa", "grsia.gov.qa", "pp.gov.qa", "ashghal.gov.qa", "qatarpost.qa", "visitqatar.qa",
)
DEFAULT_UA = "QatarOne-KB/1.0 (+public service information research; contact: project maintainers)"


def domain_allowed(url: str, allowed: Iterable[str] = ALLOWED_DOMAINS) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in allowed)


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: Optional[int]
    content_type: Optional[str]
    body: bytes = b""
    error: Optional[str] = None
    elapsed_s: float = 0.0
    sha256: Optional[str] = None


@dataclass
class PoliteCrawler:
    state_path: Path
    log_path: Path
    user_agent: str = DEFAULT_UA
    min_delay_s: float = 1.5
    timeout_s: float = 30.0
    max_retries: int = 2
    allowed_domains: tuple = ALLOWED_DOMAINS
    _robots: Dict[str, urllib.robotparser.RobotFileParser] = field(default_factory=dict)
    _last_hit: Dict[str, float] = field(default_factory=dict)
    state: Dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.state_path = Path(self.state_path)
        self.log_path = Path(self.log_path)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    # -- policy -----------------------------------------------------------
    def robots_ok(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        rp = self._robots.get(base)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser(base + "/robots.txt")
            try:
                req = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    rp.parse(r.read().decode("utf-8", "replace").splitlines())
            except Exception:  # unreachable robots -> be conservative but allow (standard behaviour)
                rp.parse([])
            self._robots[base] = rp
        return rp.can_fetch(self.user_agent, url)

    def _throttle(self, host: str) -> None:
        wait = self.min_delay_s - (time.monotonic() - self._last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    # -- fetching ---------------------------------------------------------
    def fetch(self, url: str) -> FetchResult:
        url = canonical_url(url)
        if not domain_allowed(url, self.allowed_domains):
            return FetchResult(url, url, None, None, error="domain_not_allowlisted")
        if not self.robots_ok(url):
            return FetchResult(url, url, None, None, error="robots_disallowed")
        host = urlparse(url).netloc
        last_err = None
        for attempt in range(self.max_retries + 1):
            self._throttle(host)
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.user_agent,
                                                           "Accept-Language": "en,ar;q=0.8"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    body = r.read()
                    return FetchResult(url, r.geturl(), r.status, r.headers.get("Content-Type"), body,
                                       elapsed_s=time.monotonic() - t0, sha256=sha256_text(body.decode("utf-8", "replace")))
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404, 410):   # never retry access-control or gone
                    return FetchResult(url, url, e.code, None, error=f"http_{e.code}", elapsed_s=time.monotonic() - t0)
                last_err = f"http_{e.code}"
            except Exception as e:  # timeouts, resets
                last_err = type(e).__name__ + ": " + str(e)[:200]
            time.sleep(2 ** attempt * self.min_delay_s)
        return FetchResult(url, url, None, None, error=last_err)

    # -- crawl loop -------------------------------------------------------
    def crawl(self, targets: Iterable[dict], handle: Callable[[dict, FetchResult], Optional[dict]],
              refresh: bool = False, limit: Optional[int] = None) -> dict:
        """targets: dicts with 'key' and 'url'. ``handle`` returns the record to keep (or None)."""
        stats = {"fetched": 0, "skipped_done": 0, "changed": 0, "unchanged": 0, "failed": 0}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as log:
            for i, t in enumerate(targets):
                if limit is not None and stats["fetched"] >= limit:
                    break
                prev = self.state.get(t["key"])
                if prev and prev.get("ok") and not refresh:
                    stats["skipped_done"] += 1
                    continue
                res = self.fetch(t["url"])
                stats["fetched"] += 1
                entry = {"ts": datetime.now(timezone.utc).isoformat(), "key": t["key"], "url": res.url,
                         "final_url": res.final_url, "status": res.status, "error": res.error,
                         "sha256": res.sha256, "elapsed_s": round(res.elapsed_s, 2)}
                if res.error:
                    stats["failed"] += 1
                    entry["ok"] = False
                else:
                    changed = not prev or prev.get("sha256") != res.sha256
                    stats["changed" if changed else "unchanged"] += 1
                    entry["ok"] = True
                    entry["changed"] = changed
                    handle(t, res)
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                self.state[t["key"]] = entry
                if i % 20 == 0:
                    self.save()
        self.save()
        return stats

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)


def pdf_to_text(data: bytes) -> str:
    """Extract text from a PDF (requires ``pypdf``); returns '' if unavailable."""
    try:
        import io
        from pypdf import PdfReader
    except ImportError:
        return ""
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)
