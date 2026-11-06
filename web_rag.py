"""Browser-based RAG: a live, official-sources-only fallback behind the local knowledge base.

    user query -> local RAG (matching.resolve_query)
               -> assess()            is the local answer relevant / does it cover what was asked?
               -> search              official portal index, only when the local answer is not enough
               -> evidence retrieval  fetch the official page (English + Arabic), extract cited fields
               -> grounded reply      conversation.py drafts from this evidence; Qwen only rewords it
               -> workflow            the service joins the plan as a task marked "retrieved live"

Rules this module enforces:

* **Official sources only.** Every URL must be on the government allow-list (``crawler.ALLOWED_DOMAINS``),
  before the request and again after redirects. robots.txt is respected and requests are rate-limited.
* **The user's words are not sent to a search engine.** The default search provider matches the query
  locally against the official portal's public sitemap; only the chosen official pages are requested.
* **Nothing is invented.** Fields are extracted with the same parsers that built the knowledge base. A
  field the page does not publish stays empty. When two sources state different fee amounts, both are
  reported with their links and neither is chosen.
* **Cached.** Pages and the sitemap are cached in SQLite with a TTL; failures are cached briefly; when the
  network fails a stale copy is served and labelled with its retrieval date.

Configuration: ``QATARONE_WEB_RAG`` (``1`` default, ``0`` off), ``QATARONE_WEB_TTL_HOURS`` (default 24),
``QATARONE_WEB_TIMEOUT`` (seconds per request, default 12).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

import facts as F
import matching
import storage
from knowledge_base.crawler import ALLOWED_DOMAINS, DEFAULT_UA, domain_allowed
from knowledge_base.textutil import hukoomi_slug, tokenize

log = logging.getLogger("qatarone.web_rag")

SITEMAP_URL = "https://hukoomi.gov.qa/en/df/sitemap.xml"
SITEMAP_TTL = 7 * 24 * 3600
FAILURE_TTL = 15 * 60
MIN_COVERAGE = 0.7              # same gate the local search uses
MAX_PAGES = 3                   # official pages fetched for one query (each in English + Arabic)
NOT_AN_ANSWER = ("not_a_service_page", "http_404", "http_410")     # the page was reached; it just is not a service
TOPIC_FIELD = {"fees": "fees", "time": "processing_time", "documents": "documents", "steps": "steps"}


def enabled() -> bool:
    return os.getenv("QATARONE_WEB_RAG", "1") != "0"


def _ttl() -> float:
    try:
        return max(0.0, float(os.getenv("QATARONE_WEB_TTL_HOURS", "24"))) * 3600
    except ValueError:
        return 24 * 3600


def _now() -> float:
    return time.time()


# --------------------------------------------------------------------------- fetching
@dataclass
class Page:
    url: str                     # final URL after redirects (always allow-listed)
    status: Optional[int]
    text: str = ""
    error: Optional[str] = None


class Fetcher(Protocol):
    def fetch(self, url: str) -> Page: ...


class OfficialFetcher:
    """GET-only client for allow-listed government pages: robots.txt, per-host delay, timeout, no cookies."""

    def __init__(self, min_delay: float = 1.0):
        self.min_delay = min_delay
        self._last: dict[str, float] = {}
        self._robots: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _robots_ok(self, url: str) -> bool:
        import urllib.request
        import urllib.robotparser
        from urllib.parse import urlparse
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        parser = self._robots.get(base)
        if parser is None:
            parser = urllib.robotparser.RobotFileParser(base + "/robots.txt")
            try:
                request = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": DEFAULT_UA})
                with urllib.request.urlopen(request, timeout=_timeout()) as response:
                    parser.parse(response.read().decode("utf-8", "replace").splitlines())
            except Exception:
                parser.parse([])                         # unreachable robots.txt: standard behaviour is to allow
            self._robots[base] = parser
        return parser.can_fetch(DEFAULT_UA, url)

    def fetch(self, url: str) -> Page:
        import urllib.error
        import urllib.request
        from urllib.parse import urlparse
        if not url.startswith("https://") or not domain_allowed(url):
            return Page(url, None, error="domain_not_allowlisted")
        with self._lock:                                 # one polite request at a time
            try:
                if not self._robots_ok(url):
                    return Page(url, None, error="robots_disallowed")
                host = urlparse(url).netloc
                wait = self.min_delay - (time.monotonic() - self._last.get(host, 0.0))
                if wait > 0:
                    time.sleep(wait)
                self._last[host] = time.monotonic()
                request = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA, "Accept-Language": "en,ar;q=0.8"})
                with urllib.request.urlopen(request, timeout=_timeout()) as response:
                    final = response.geturl()
                    if not final.startswith("https://") or not domain_allowed(final):
                        return Page(final, None, error="redirected_off_allowlist")
                    return Page(final, response.status, response.read(3_000_000).decode("utf-8", "replace"))
            except urllib.error.HTTPError as exc:
                return Page(url, exc.code, error=f"http_{exc.code}")
            except Exception as exc:                     # timeout, DNS, reset
                return Page(url, None, error=type(exc).__name__)


def _timeout() -> float:
    try:
        return max(2.0, float(os.getenv("QATARONE_WEB_TIMEOUT", "12")))
    except ValueError:
        return 12.0


_FETCHER: Optional[Fetcher] = None


def set_fetcher(fetcher: Optional[Fetcher]) -> None:
    global _FETCHER
    _FETCHER = fetcher


def get_fetcher() -> Fetcher:
    global _FETCHER
    if _FETCHER is None:
        _FETCHER = OfficialFetcher()
    return _FETCHER


# --------------------------------------------------------------------------- cache
_CACHE_LOCK = threading.Lock()


def _db() -> sqlite3.Connection:
    path = storage.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("CREATE TABLE IF NOT EXISTS web_cache (key TEXT PRIMARY KEY, stored_at REAL NOT NULL, ok INTEGER NOT NULL, "
                 "payload TEXT NOT NULL)")
    return conn


def cache_get(key: str) -> Optional[tuple[float, bool, Any]]:
    """``(stored_at, ok, payload)`` or None. Freshness is the caller's decision."""
    with _CACHE_LOCK:
        conn = _db()
        try:
            row = conn.execute("SELECT stored_at, ok, payload FROM web_cache WHERE key = ?", (key,)).fetchone()
        finally:
            conn.close()
    return (row[0], bool(row[1]), json.loads(row[2])) if row else None


def cache_put(key: str, ok: bool, payload: Any) -> None:
    with _CACHE_LOCK:
        conn = _db()
        try:
            with conn:
                conn.execute("INSERT INTO web_cache (key, stored_at, ok, payload) VALUES (?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                             "stored_at = excluded.stored_at, ok = excluded.ok, payload = excluded.payload",
                             (key, _now(), int(ok), json.dumps(payload, ensure_ascii=False)))
        finally:
            conn.close()


def cache_clear() -> None:
    with _CACHE_LOCK:
        conn = _db()
        try:
            with conn:
                conn.execute("DELETE FROM web_cache")
        finally:
            conn.close()


def _cached(key: str, ttl: float, produce) -> tuple[Any, dict]:
    """Value from cache when fresh, else ``produce()`` -> ``(ok, payload)``. Serves a stale success on failure.

    Returns ``(payload or None, {"cache": hit|miss|stale|negative, "stored_at": ts})``.
    """
    entry = cache_get(key)
    if entry:
        stored_at, ok, payload = entry
        age = _now() - stored_at
        if ok and age <= ttl:
            return payload, {"cache": "hit", "stored_at": stored_at}
        if not ok and age <= FAILURE_TTL:
            return None, {"cache": "negative", "stored_at": stored_at, "error": payload}
    ok, payload = produce()
    if ok:
        cache_put(key, True, payload)
        return payload, {"cache": "miss", "stored_at": _now()}
    if entry and entry[1]:                               # network failed: an older good copy is better than nothing
        return entry[2], {"cache": "stale", "stored_at": entry[0], "error": payload}
    cache_put(key, False, payload)
    return None, {"cache": "miss", "stored_at": _now(), "error": payload}


# --------------------------------------------------------------------------- search
_SPELLING = {"licence": "license", "licenc": "license", "licens": "license", "centre": "center", "programme": "program"}


class SearchProvider(Protocol):
    def search(self, query: str, limit: int) -> list[dict]: ...      # [{"url", "coverage"}], best first


class OfficialSitemapSearch:
    """Match the query against the official portal's public index of service pages, on this machine."""

    def _slugs(self) -> tuple[list[str], dict]:
        def produce():
            page = get_fetcher().fetch(SITEMAP_URL)
            if page.error or page.status != 200:
                return False, page.error or f"http_{page.status}"
            slugs = sorted({s for s in (hukoomi_slug(u) for u in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", page.text)) if s
                            and re.fullmatch(r"[a-z0-9][a-z0-9-]{2,150}", s)})
            return (True, slugs) if slugs else (False, "empty_sitemap")
        slugs, meta = _cached("sitemap:hukoomi", SITEMAP_TTL, produce)
        return slugs or [], meta

    def search(self, query: str, limit: int = MAX_PAGES) -> list[dict]:
        tokens = [_SPELLING.get(t, t) for t in matching.content_tokens(query)]
        slugs, meta = self._slugs()
        if not tokens or not slugs:
            return []
        scored = []
        for slug in slugs:
            words = {_SPELLING.get(w, w) for w in tokenize(slug.replace("-", " "), drop_stop=False)}
            coverage = sum(1 for t in tokens if t in words) / len(tokens)
            if coverage >= MIN_COVERAGE:
                scored.append((-coverage, len(words), slug))
        scored.sort()
        return [{"url": f"https://hukoomi.gov.qa/en/services/{slug}", "coverage": round(-c, 2)} for c, _, slug in scored[:limit]]


_SEARCH: Optional[SearchProvider] = None


def set_search(provider: Optional[SearchProvider]) -> None:
    global _SEARCH
    _SEARCH = provider


def get_search() -> SearchProvider:
    global _SEARCH
    if _SEARCH is None:
        _SEARCH = OfficialSitemapSearch()
    return _SEARCH


# --------------------------------------------------------------------------- evidence extraction
def _extract(html: str, url: str) -> Optional[dict]:
    """Structured, quotable facts from one official service page. None when the page is not a service page."""
    from knowledge_base.enrich import (clean_step, extract_document_requirements, extract_fees, extract_steps,
                                       is_phase_header, make_chunks, parse_page_sections)
    from knowledge_base.hukoomi import extract_from_html
    try:
        page = extract_from_html(html, url)
        if page.get("error"):
            return None
        sections = parse_page_sections(page)
        slug = hukoomi_slug(url) or "page"
        chunks = make_chunks("web." + slug, "web." + slug, slug, sections, None)
        fees = extract_fees(chunks, sections.meta.get("ServiceFee")).model_dump(mode="json")
        steps, phases = [], 0
        for line, _ in extract_steps(chunks):
            if is_phase_header(line):
                phases += 1
                if phases > 1 and steps:
                    break                                 # one channel's steps; the page link has the others
                continue
            steps.append(clean_step(line))
        documents = [r.document_name for r in extract_document_requirements("web." + slug, chunks)]
    except Exception as exc:                              # a changed page layout must never break the chat
        log.warning("web_extract_failed reason=%s", type(exc).__name__)
        return None
    title = (page.get("service_name") or page.get("name") or "").strip()
    if not title:
        return None
    apply_url = next((link["href"] for link in sections.apply_links if str(link.get("href", "")).startswith("https://")
                      and domain_allowed(link["href"])), None)
    fee_lines = [ln.lstrip("-• ").strip() for ln in sections.texts.get("fees", [])]
    return {
        "lang": page.get("lang") or "en", "title": title, "provider": (sections.meta.get("ProvidedBy") or page.get("ministry_name") or "").strip() or None,
        "summary": " ".join(sections.texts.get("description", []))[:600] or (page.get("meta_description") or ""),
        "steps": steps[:8], "documents": documents[:8], "fees": fees,
        "fee_quote": "; ".join(x for x in fee_lines if x)[:300] or None,
        "processing_time": " ".join(sections.texts.get("processing_time", []))[:300] or None, "apply_url": apply_url,
    }


def _amounts(fees: dict) -> list[float]:
    return sorted({float(i["amount_qar"]) for i in fees.get("items", []) if i.get("amount_qar") is not None})


def fetch_evidence(url: str) -> tuple[Optional[dict], dict]:
    """Cited facts from one official page (cache-aware). Returns ``(evidence or None, cache info)``."""
    def produce():
        page = get_fetcher().fetch(url)
        if page.error or page.status != 200:
            return False, page.error or f"http_{page.status}"
        if not domain_allowed(page.url):
            return False, "redirected_off_allowlist"
        facts = _extract(page.text, page.url)
        if facts is None:
            return False, "not_a_service_page"
        facts.update(url=page.url, retrieved_at=datetime.fromtimestamp(_now(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        return True, facts
    if not url.startswith("https://") or not domain_allowed(url):
        return None, {"cache": "miss", "error": "domain_not_allowlisted"}
    evidence, info = _cached("page:" + url, _ttl(), produce)
    log.info("web_rag_fetch host=%s cache=%s ok=%s error=%s", url.split("/")[2], info.get("cache"), evidence is not None, info.get("error") or "-")
    return evidence, info


def _fee_text(fees: dict) -> Optional[str]:
    import journey
    return journey.fee_text(fees)


def fee_conflict(sources: list[dict]) -> Optional[dict]:
    """``sources``: ``[{"label", "url", "fees", "quote"}]``. A conflict when two of them state different amounts.

    Only stated amounts are compared; a source that publishes no amount neither agrees nor disagrees.
    """
    stated = [s for s in sources if _amounts(s["fees"]) or s["fees"].get("is_free")]
    distinct: list[dict] = []
    for source in stated:
        key = (tuple(_amounts(source["fees"])), bool(source["fees"].get("is_free")))
        if key not in [d["key"] for d in distinct]:
            distinct.append({"key": key, "label": source["label"], "url": source["url"],
                             "text": source.get("quote") or _fee_text(source["fees"]) or "no fee"})
    if len(distinct) < 2:
        return None
    return {"field": "fees", "values": [{k: d[k] for k in ("label", "url", "text")} for d in distinct]}


def conflict_sentence(conflict: dict) -> str:
    parts = [f"{v['label']} says “{v['text'].rstrip('.')}” ([source]({v['url']}))" for v in conflict["values"]]
    return ("Official sources disagree on the fee: " + ", while ".join(parts)
            + ". I can't tell which is current, so confirm the amount with the agency before you pay.")


def _detail(en: dict, ar: Optional[dict], cache: dict, local_fee: Optional[dict] = None) -> dict:
    """A task detail in the same shape as ``journey.service_detail``, built only from fetched evidence."""
    slug = hukoomi_slug(en["url"]) or re.sub(r"[^a-z0-9]+", "-", en["url"].lower())[-60:]
    sources = [{"label": "The English official page", "url": en["url"], "fees": en["fees"], "quote": en.get("fee_quote")}]
    if ar:
        sources.append({"label": "the Arabic official page", "url": ar["url"], "fees": ar["fees"], "quote": ar.get("fee_quote")})
    if local_fee:
        sources.append(local_fee)
    conflict = fee_conflict(sources)
    fees_known = en["fees"].get("status") == "known" or en["fees"].get("is_free")
    retrieved = en["retrieved_at"]
    caveats = ["Retrieved live from the official page; it has not been reviewed like the saved records, and any prerequisites "
               "are not modelled. Read the official page before you apply."]
    if cache.get("cache") == "stale":
        caveats.append(f"The official site could not be reached just now, so this is the copy retrieved on {retrieved[:10]}.")
    if conflict:
        caveats.append(conflict_sentence(conflict))
    return {
        "id": "web:" + slug, "title": en["title"], "title_ar": ar["title"] if ar else None, "provider": en["provider"],
        "summary": en["summary"], "steps": en["steps"], "documents": en["documents"], "other_requirements": [],
        "doc_types": list(dict.fromkeys(t for text in en["documents"] for t in F.doc_types_in(text))),
        "fees": None if conflict else _fee_text(en["fees"]) if fees_known else None,
        "fee_is_paid": en["fees"].get("is_paid") if fees_known else None,
        "processing_time": en["processing_time"], "channels": [], "page_url": en["url"], "apply_url": en["apply_url"] or en["url"],
        "verification": "web_live", "metrash": None, "unknown": [], "caveats": caveats, "verified_on": retrieved[:10],
        "retrieved_at": retrieved, "cache": cache.get("cache"), "conflicts": [conflict] if conflict else [],
    }


def _arabic_url(url: str) -> Optional[str]:
    return url.replace("/en/services/", "/ar/services/", 1) if "hukoomi.gov.qa/en/services/" in url else None


def _relevance(query: str, evidence: dict) -> float:
    tokens = [_SPELLING.get(t, t) for t in matching.content_tokens(query)]
    if not tokens:
        return 0.0
    words = set(_SPELLING.get(w, w) for w in tokenize(evidence["title"] + " " + (hukoomi_slug(evidence["url"]) or "").replace("-", " "), drop_stop=False))
    return sum(1 for t in tokens if t in words) / len(tokens)


# --------------------------------------------------------------------------- the pipeline
def assess(resolved: dict) -> dict:
    """Is the local answer enough? ``{"sufficient", "reason"}`` for a ``matching.resolve_query`` result."""
    status = resolved.get("status")
    if status in ("resolved", "ambiguous"):
        return {"sufficient": True, "reason": "local_match"}
    return {"sufficient": False, "reason": "listing_without_procedure" if status == "listing_only" else "no_local_match"}


def lookup(query: str, hint_urls: Optional[list[str]] = None) -> dict:
    """Search official sources for ``query`` and retrieve cited evidence.

    Returns ``{"status": disabled|unavailable|not_found|found, "results": [detail, ...], "error"}``; results are
    ordered best first and contain only pages whose title actually matches the query.
    """
    if not enabled():
        return {"status": "disabled", "results": []}
    started = time.monotonic()
    candidates = [{"url": u, "coverage": 1.0} for u in (hint_urls or []) if u and u.startswith("https://") and domain_allowed(u)]
    try:
        candidates += [c for c in get_search().search(query, MAX_PAGES) if c["url"] not in {x["url"] for x in candidates}]
    except Exception as exc:
        log.warning("web_search_failed reason=%s", type(exc).__name__)
    results, errors, seen = [], [], set()
    for candidate in candidates[:MAX_PAGES]:
        english, cache = fetch_evidence(candidate["url"])
        if english is None:
            errors.append(cache.get("error") or "unreadable")
            continue
        score = _relevance(query, english)
        if score < MIN_COVERAGE or english["url"] in seen:
            continue                                      # a lexical accident in the index, not an answer
        seen.add(english["url"])
        arabic_url = _arabic_url(english["url"])
        arabic = fetch_evidence(arabic_url)[0] if arabic_url else None
        detail = _detail(english, arabic, cache)
        detail["relevance"] = round(score, 2)
        results.append(detail)
    results.sort(key=lambda d: -d["relevance"])
    tried = candidates[:MAX_PAGES]
    if results:
        status = "found"
    elif (tried and len(errors) == len(tried) and any(e not in NOT_AN_ANSWER for e in errors)) or (not tried and _sitemap_down()):
        status = "unavailable"                            # nothing could be read: say so, do not claim "no such service"
    else:
        status = "not_found"
    log.info("web_rag_lookup status=%s candidates=%s results=%s cache=%s elapsed_ms=%s", status, len(candidates), len(results),
             ",".join(r["cache"] or "-" for r in results) or "-", int((time.monotonic() - started) * 1000))
    return {"status": status, "results": results, "error": errors[0] if errors and not results else None}


def _sitemap_down() -> bool:
    entry = cache_get("sitemap:hukoomi")
    return entry is None or not entry[1]


def refresh(detail: dict) -> Optional[dict]:
    """Live copy of a saved service's own official page, for when the saved record lacks what was asked.

    The saved record's fee is compared with the live page; a difference is reported, never resolved here.
    """
    url = detail.get("page_url") or ""
    if not enabled() or not url.startswith("https://") or not domain_allowed(url):
        return None
    english, cache = fetch_evidence(url)
    if english is None:
        return None
    local_fee = None
    if detail.get("fees") and detail.get("verification") != "web_live":
        from knowledge_base.enrich import amounts_in
        amounts = amounts_in(detail["fees"])
        local_fee = {"label": "my saved record" + (f" (checked {detail['verified_on']})" if detail.get("verified_on") else ""),
                     "url": url, "quote": detail["fees"],
                     "fees": {"items": [{"amount_qar": a} for a in amounts], "is_free": "no fee" in detail["fees"].lower()}}
    arabic_url = _arabic_url(english["url"])
    return _detail(english, fetch_evidence(arabic_url)[0] if arabic_url else None, cache, local_fee)


def can_refresh(detail: dict) -> bool:
    """True when ``refresh`` would attempt a live check for this saved record."""
    url = detail.get("page_url") or ""
    return enabled() and url.startswith("https://") and domain_allowed(url)


def is_official(url: str) -> bool:
    return bool(url) and url.startswith("https://") and domain_allowed(url, ALLOWED_DOMAINS)
