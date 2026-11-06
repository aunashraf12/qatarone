"""Verified Qatar government source records and simple, inspectable retrieval."""
import json
import re
from functools import lru_cache
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "services.json"

with DATA_FILE.open(encoding="utf-8") as file:
    SERVICES = json.load(file)
SERVICES_BY_ID = {service["id"]: service for service in SERVICES}


def get_service(service_id):
    if service_id in SERVICES_BY_ID:
        return SERVICES_BY_ID[service_id]
    from knowledge_base.adapter import to_app_record
    record = to_app_record(get_knowledge_base(), service_id)
    if record is None:
        raise KeyError(service_id)
    return record


@lru_cache(maxsize=1)
def get_knowledge_base():
    from knowledge_base import KnowledgeBase
    return KnowledgeBase.load()


def search_services(query, limit=3):
    """Search current evidence-backed EN/AR records via the KB adapter."""
    from knowledge_base.adapter import search_app_records
    if limit <= 0 or not query.strip():
        return []
    results = search_app_records(get_knowledge_base(), query, limit=limit)
    # The scoped PHCC records carry directly checked agency sources, which
    # should remain discoverable ahead of the broader portal's health results.
    if any(term in query.lower() for term in ("phcc", "health card", "health center", "health centre", "بطاقة صحية", "مركز صحي")):
        curated = [r for r in search_curated_services(query) if r["id"].startswith("phcc_")]
        results = curated + results
    seen = set()
    return [r for r in results if not (r["id"] in seen or seen.add(r["id"]))][:limit]


def search_curated_services(query, limit=3):
    """Legacy retrieval retained for diagnostics; guided workflows keep their IDs."""
    words = set(re.findall(r"[\w\u0600-\u06ff]+", query.lower()))
    results = []
    for service in SERVICES:
        text = " ".join([service["title"], service["agency"], service["summary"]] + service["keywords"]).lower()
        terms = set(re.findall(r"[\w\u0600-\u06ff]+", text))
        overlap = len(words & terms)
        if overlap:
            results.append((overlap, service))
    results.sort(key=lambda pair: pair[0], reverse=True)
    return [service for _, service in results[:limit]]
