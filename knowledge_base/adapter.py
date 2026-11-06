"""Optional bridge to the QatarOne app's existing record format (``data/services.json``).

The app's ``knowledge.py`` / ``workflows.py`` use small curated records shaped like::

    {"id", "title", "agency", "summary", "source_url", "service_url", "requirements", "verified_on", "keywords"}

``to_app_record`` renders a knowledge-base service in that shape so the app can show many more services without
changing its contract. Only evidence-backed text is used; ``requirements`` lists official sentences verbatim, and
gaps are surfaced through ``unknown_fields`` and ``caveats`` instead of being filled in.

Nothing here modifies the app. Wiring it into ``knowledge.py`` is left to that file's owner.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from .loader import KnowledgeBase
from .models import FactStatus, Necessity, RequirementKind


def to_app_record(kb: KnowledgeBase, service_id: str, max_requirements: int = 8) -> Optional[Dict[str, Any]]:
    rec = kb.get_service(service_id, include_evidence=False)
    if rec is None:
        return None
    sid = rec["service_id"]
    urls = rec["official_urls"]
    reqs: List[str] = []
    for r in kb.get_requirements(sid, as_models=True):
        if r.necessity not in (Necessity.mandatory, Necessity.conditional):
            continue
        if r.kind not in (RequirementKind.document, RequirementKind.eligibility, RequirementKind.precondition_state,
                          RequirementKind.account):
            continue
        text = r.text_en or r.document_name
        if text and text not in reqs:
            reqs.append(text.lstrip("- ").strip())
        if len(reqs) >= max_requirements:
            break
    caveats = []
    if rec["verification_status"] in ("catalog_only", "stale"):
        caveats.append("No current official service page was available; details are not verified.")
    if rec["conflicts"]:
        caveats.append("Official sources disagree on: " + ", ".join(sorted({c["field"] for c in rec["conflicts"]})) + ".")
    if rec["fees"]["status"] == FactStatus.unknown.value:
        caveats.append("Fees are not published in the official source.")
    verified = rec.get("last_verified_at") or ""
    source_url = urls.get("page_en") or urls.get("page_ar") or urls.get("catalog_page_en")
    # Legacy HTTP/port links remain in raw provenance, never live app links.
    def safe_url(url):
        try:
            parsed = urlsplit(url or "")
            return bool(parsed.scheme == "https" and parsed.hostname and not parsed.username
                        and not parsed.password and parsed.port in (None, 443))
        except ValueError:
            return False
    if not safe_url(source_url):
        source_url = None
    service_url = next((u for u in (urls.get("apply_en"), urls.get("external_en"), source_url) if safe_url(u)), source_url)
    if source_url:
        source_url = urlsplit(source_url)._replace(scheme="https").geturl()
    if service_url:
        service_url = urlsplit(service_url)._replace(scheme="https").geturl()
    if rec["verification_status"] == "reviewed":
        caveats.append("AI-reviewed against source text; not reviewed by a government official or domain expert.")
    return {
        "id": sid,
        "title": rec["title_en"] or rec["title_ar"],
        "title_ar": rec["title_ar"],
        "agency": rec["provider_en"],
        "summary": rec["description_en"]["value_en"] or "",
        "source_url": source_url,
        "service_url": service_url,
        "requirements": reqs,
        "verified_on": verified[:10] if verified else None,
        "keywords": (rec["search_terms"] or [])[:15],
        "metrash": rec["metrash"],
        "verification_status": rec["verification_status"],
        "unknown_fields": rec["unknown_fields"],
        "caveats": caveats,
    }


def search_app_records(kb: KnowledgeBase, query: str, limit: int = 3, **filters) -> List[Dict[str, Any]]:
    """``knowledge.search_services``-style call returning app-shaped records (current, non-stale services first)."""
    if limit <= 0 or not query.strip():
        return []
    flt = {"current_only": True, "min_verification": "source_extracted", **filters}
    hits = kb.search_multi_intent(query, flt, limit=limit)["merged"] if len(query.split()) > 6 else kb.search_services(query, flt, limit)
    return [r for r in (to_app_record(kb, h["service_id"]) for h in hits[:limit]) if r and r["source_url"]]
