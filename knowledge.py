"""Verified Qatar government source records and simple, inspectable retrieval."""
import json
import re
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "services.json"

with DATA_FILE.open(encoding="utf-8") as file:
    SERVICES = json.load(file)
SERVICES_BY_ID = {service["id"]: service for service in SERVICES}


def get_service(service_id):
    return SERVICES_BY_ID[service_id]


def search_services(query, limit=3):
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
