"""QatarOne government-services knowledge base.

Module-level convenience functions use a lazily loaded default ``KnowledgeBase``::

    from knowledge_base import search_services, get_service, retrieve_evidence, get_requirements, get_dependencies
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from .loader import KnowledgeBase
from .models import SCHEMA_VERSION

_KB: Optional[KnowledgeBase] = None


def default_kb() -> KnowledgeBase:
    global _KB
    if _KB is None:
        _KB = KnowledgeBase.load()
    return _KB


def search_services(query: str, filters: Optional[Dict[str, Any]] = None, limit: int = 10) -> List[Dict[str, Any]]:
    return default_kb().search_services(query, filters, limit)


def get_service(service_id: str) -> Optional[Dict[str, Any]]:
    return default_kb().get_service(service_id)


def retrieve_evidence(query: str, service_ids: Optional[Iterable[str]] = None, limit: int = 8) -> List[Dict[str, Any]]:
    return default_kb().retrieve_evidence(query, service_ids, limit)


def get_requirements(service_id: str) -> List[Dict[str, Any]]:
    return default_kb().get_requirements(service_id)


def get_dependencies(service_id: str, include_unverified: bool = False) -> List[Dict[str, Any]]:
    return default_kb().get_dependencies(service_id, include_unverified)


def build_journey(goal_service_ids: List[str], user_states: Iterable[str] = (), react_flow: bool = False) -> Dict[str, Any]:
    return default_kb().build_journey(goal_service_ids, user_states, react_flow=react_flow)


__all__ = ["KnowledgeBase", "SCHEMA_VERSION", "search_services", "get_service", "retrieve_evidence",
           "get_requirements", "get_dependencies", "build_journey", "default_kb"]
