"""KnowledgeBase: load the dataset and expose the retrieval API used by agents.

    from knowledge_base import KnowledgeBase
    kb = KnowledgeBase.load()                      # reads ./data (or $QATARONE_KB_DATA)
    kb.search_services("renew my qid", limit=5)
    kb.get_service("svc.residency-renewal-application-through-metrash")
    kb.retrieve_evidence("driving license renewal fee", service_ids=[...])
    kb.get_requirements(service_id); kb.get_dependencies(service_id)
    kb.build_journey([...goal service ids...], user_states=["state:has_valid_qid"])

Works fully offline. Optional vector index (data/index/...) is used when present.
"""
from __future__ import annotations

import json
import math
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .graph import DependencyGraph, Journey, to_react_flow
from .jsonl import DATA, data_exists, load_jsonl
from .models import (Conflict, Dependency, EvidenceChunk, FactStatus, Requirement, Service, Source, StateNode,
                     VerificationStatus)
from .search import BM25, fuse, query_tokens
from .textutil import tokenize

_VS_RANK = {"reviewed": 3, "source_extracted": 2, "stale": 0, "catalog_only": 1, "unverified": 0}


def _service_doc(s: Service) -> str:
    parts = [s.title_en or "", s.title_ar or ""] * 3
    parts += (s.alt_names + s.search_terms) * 2
    parts += [s.provider_en or "", s.provider_ar or "", s.category_en or "", s.category_ar or ""]
    parts += s.subcategories_en + s.subcategories_ar
    parts += [(s.description_en.value_en or "")[:600], (s.description_ar.value_ar or "")[:600]]
    return "\n".join(p for p in parts if p)


class KnowledgeBase:
    def __init__(self, data_dir: Path | str = DATA):
        self.data_dir = Path(data_dir)
        enriched = self.data_dir / "enriched" / "services.jsonl"
        src = enriched if data_exists(enriched) else self.data_dir / "catalog" / "services.jsonl"
        self.services: Dict[str, Service] = {d["service_id"]: Service.model_validate(d) for d in load_jsonl(src)}
        self.requirements: Dict[str, Requirement] = {
            d["requirement_id"]: Requirement.model_validate(d) for d in load_jsonl(self.data_dir / "enriched" / "requirements.jsonl")}
        self.chunks: Dict[str, EvidenceChunk] = {
            d["chunk_id"]: EvidenceChunk.model_validate(d) for d in load_jsonl(self.data_dir / "evidence" / "chunks.jsonl")}
        self.sources: Dict[str, Source] = {
            d["source_id"]: Source.model_validate(d) for d in load_jsonl(self.data_dir / "provenance" / "sources.jsonl")}
        if not self.sources:
            self.sources = {d["source_id"]: Source.model_validate(d)
                            for d in load_jsonl(self.data_dir / "provenance" / "dataset_source.jsonl")}
        dep_file = self.data_dir / "graph" / "dependencies.jsonl"
        if not data_exists(dep_file):
            dep_file = self.data_dir / "graph" / "pattern_dependencies.jsonl"
        self.dependencies: List[Dependency] = [Dependency.model_validate(d) for d in load_jsonl(dep_file)]
        self.states: Dict[str, StateNode] = {
            d["node_id"]: StateNode.model_validate(d) for d in load_jsonl(self.data_dir / "graph" / "state_nodes.jsonl")}
        self.conflicts: List[Conflict] = [Conflict.model_validate(d) for d in load_jsonl(self.data_dir / "conflicts" / "conflicts.jsonl")]
        self.aliases: Dict[str, str] = {a: sid for sid, sv in self.services.items() for a in sv.aliases}
        self._req_by_service: Dict[str, List[str]] = {}
        for r in self.requirements.values():
            self._req_by_service.setdefault(r.service_id, []).append(r.requirement_id)
        self._chunks_by_service: Dict[str, List[str]] = {}
        for c in self.chunks.values():
            self._chunks_by_service.setdefault(c.service_id or "", []).append(c.chunk_id)

    @classmethod
    def load(cls, data_dir: Path | str | None = None) -> "KnowledgeBase":
        return cls(data_dir or DATA)

    # ------------------------------------------------------------------ indexes
    @cached_property
    def _svc_ids(self) -> List[str]:
        return sorted(self.services)

    @cached_property
    def _svc_bm25(self) -> BM25:
        return BM25([tokenize(_service_doc(self.services[i])) for i in self._svc_ids])

    @cached_property
    def _chunk_ids(self) -> List[str]:
        return sorted(self.chunks)

    @cached_property
    def _chunk_bm25(self) -> BM25:
        docs = []
        for cid in self._chunk_ids:
            c = self.chunks[cid]
            s = self.services.get(c.service_id or "")
            head = f"{s.title_en or ''} {s.title_ar or ''}" if s else ""
            docs.append(tokenize(f"{head}\n{c.section_title or ''} {c.section}\n{c.text}"))
        return BM25(docs)

    @cached_property
    def _svc_vec(self):
        from .vector import VectorIndex
        for name in ("services_st", "services_hash"):
            p = self.data_dir / "index" / name
            if (p / "meta.json").exists():
                return VectorIndex.load(p, {i: _service_doc(self.services[i]) for i in self._svc_ids})
        return None

    @cached_property
    def _chunk_vec(self):
        from .vector import VectorIndex
        for name in ("chunks_st", "chunks_hash"):
            p = self.data_dir / "index" / name
            if (p / "meta.json").exists():
                return VectorIndex.load(p, {c: self.chunks[c].text for c in self._chunk_ids})
        return None

    @cached_property
    def graph(self) -> DependencyGraph:
        labels = {sid: (s.title_en or s.title_ar or sid) for sid, s in self.services.items()}
        return DependencyGraph(self.dependencies, self.states.values(), labels)

    # ------------------------------------------------------------------ API
    def _passes(self, s: Service, f: Dict[str, Any]) -> bool:
        if not f:
            return True
        if "provider" in f and f["provider"] not in (s.provider_code, s.provider_en):
            return False
        if "tier" in f and s.tier not in (f["tier"] if isinstance(f["tier"], (list, tuple, set)) else [f["tier"]]):
            return False
        if f.get("is_moi") is not None and s.is_moi != f["is_moi"]:
            return False
        if f.get("exclude_health") and s.is_health:
            return False
        if f.get("metrash") and s.metrash != "explicitly_supported":
            return False
        if "min_verification" in f and _VS_RANK.get(s.verification_status.value, 0) < _VS_RANK[f["min_verification"]]:
            return False
        if "applicant_type" in f and f["applicant_type"] not in [a.value for a in s.applicant_types]:
            return False
        if "category" in f and f["category"].lower() not in ((s.category_en or "").lower(), (s.category_ar or "")):
            return False
        if f.get("current_only") and s.lifecycle.in_current_portal is False:
            return False
        return True

    def search_services(self, query: str, filters: Optional[Dict[str, Any]] = None, limit: int = 10,
                        alpha: float = 0.8, expand: bool = True) -> List[Dict[str, Any]]:
        """Hybrid catalog search (EN/AR). Returns ranked compact service summaries with scores."""
        filters = filters or {}
        raw = self._svc_bm25.scores(query_tokens(query, expand))
        lex = {self._svc_ids[i]: v for i, v in raw.items()}
        vec = {}
        if self._svc_vec is not None:
            vec = self._svc_vec.search(query, k=100)
        hits = fuse(lex, vec, alpha)
        out = []
        for h in hits:
            s = self.services.get(h.id)
            if not s or not self._passes(s, filters):
                continue
            score = h.score
            if s.lifecycle.in_current_portal is False:
                score *= 0.85
            if s.verification_status == VerificationStatus.catalog_only:
                score *= 0.92
            pv = (s.usage.page_views if s.usage else 0) or 0
            score *= 1 + 0.02 * math.log10(1 + pv)
            out.append((score, h, s))
        out.sort(key=lambda t: (-t[0], t[2].service_id))
        return [self._summary(s, score, h) for score, h, s in out[:limit]]

    _SPLIT = None

    def split_intents(self, query: str) -> List[str]:
        """Split a multi-intent request into clauses (EN/AR conjunctions, commas, sentences)."""
        import re
        parts = re.split(r"[,;.!?،؛]|\b(?:and|also|plus|then|as well as)\b|\s+و(?=[\u0621-\u064A]{2,})", query or "")
        out = [p.strip() for p in parts if p and len(tokenize(p)) >= 1]
        return out or [query]

    def search_multi_intent(self, query: str, filters: Optional[Dict[str, Any]] = None, per_intent: int = 3,
                            limit: int = 10) -> Dict[str, Any]:
        """Decompose a request into intents, search each, and merge (round-robin) into one ranked list."""
        clauses = self.split_intents(query)
        groups = [{"clause": c, "results": self.search_services(c, filters, per_intent)} for c in clauses]
        merged, seen = [], set()
        for rank in range(per_intent):
            for g in groups:
                if rank < len(g["results"]) and g["results"][rank]["service_id"] not in seen:
                    seen.add(g["results"][rank]["service_id"])
                    merged.append(g["results"][rank])
        for h in self.search_services(query, filters, limit):
            if h["service_id"] not in seen:
                seen.add(h["service_id"])
                merged.append(h)
        return {"intents": groups, "merged": merged[:limit]}

    def _summary(self, s: Service, score: float = 0.0, h=None) -> Dict[str, Any]:
        return {"service_id": s.service_id, "title_en": s.title_en, "title_ar": s.title_ar,
                "provider_en": s.provider_en, "provider_code": s.provider_code, "category_en": s.category_en,
                "is_moi": s.is_moi, "metrash": s.metrash, "verification_status": s.verification_status.value,
                "confidence": s.confidence, "page_en": s.official_urls.get("page_en") or s.official_urls.get("catalog_page_en"),
                "score": round(score, 4), "lexical": round(h.lexical, 3) if h else None, "vector": round(h.vector, 3) if h else None}

    def resolve_id(self, service_id: str) -> str:
        """Map a legacy/alias ID (e.g. a renamed Hukoomi slug) to the canonical service ID."""
        return service_id if service_id in self.services else self.aliases.get(service_id, service_id)

    def get_service(self, service_id: str, include_evidence: bool = True) -> Optional[Dict[str, Any]]:
        """Full record: structured fields + requirements + dependencies + sources + unknown/conflict summary."""
        service_id = self.resolve_id(service_id)
        s = self.services.get(service_id)
        if not s:
            return None
        rec = s.model_dump(mode="json")
        rec["requirements"] = [r.model_dump(mode="json") for r in self.get_requirements(service_id, as_models=True)]
        rec["dependencies"] = [d.model_dump(mode="json") for d in self.get_dependencies(service_id, include_unverified=True, as_models=True)]
        rec["sources"] = [self.sources[x].model_dump(mode="json") for x in s.source_ids if x in self.sources]
        rec["conflicts"] = [c.model_dump(mode="json") for c in self.conflicts if c.service_id == service_id]
        rec["unknown_fields"] = [k for k, v in {
            "description": s.description_en.status if s.description_en.status != FactStatus.unknown else s.description_ar.status,
            "steps": s.steps_status, "fees": s.fees.status, "processing_time": s.processing_time.status,
            "eligibility": s.eligibility_status, "required_documents": s.documents_status}.items() if v == FactStatus.unknown]
        if include_evidence:
            rec["evidence"] = [self._cite(self.chunks[c]) for c in sorted(self._chunks_by_service.get(service_id, []))]
        return rec

    def get_requirements(self, service_id: str, as_models: bool = False) -> List[Any]:
        reqs = [self.requirements[r] for r in sorted(self._req_by_service.get(self.resolve_id(service_id), []))]
        return reqs if as_models else [r.model_dump(mode="json") for r in reqs]

    def get_dependencies(self, service_id: str, include_unverified: bool = False, as_models: bool = False) -> List[Any]:
        deps = self.graph.get_dependencies(self.resolve_id(service_id), include_unverified=include_unverified)
        return deps if as_models else [d.model_dump(mode="json") for d in deps]

    def _cite(self, c: EvidenceChunk, score: Optional[float] = None) -> Dict[str, Any]:
        src = self.sources.get(c.source_id)
        out = {"chunk_id": c.chunk_id, "service_id": c.service_id, "section": c.section, "language": c.language.value,
               "text": c.text, "source_id": c.source_id, "url": src.url if src else None,
               "source_title": src.title if src else None, "retrieved_at": str(src.retrieved_at) if src and src.retrieved_at else None,
               "license_class": src.license_class.value if src else None}
        if score is not None:
            out["score"] = round(score, 4)
        return out

    def retrieve_evidence(self, query: str, service_ids: Optional[Iterable[str]] = None, limit: int = 8,
                          language: Optional[str] = None, sections: Optional[Iterable[str]] = None,
                          alpha: float = 0.6) -> List[Dict[str, Any]]:
        """Passage-level retrieval with citations (optionally restricted to services / language / sections)."""
        allowed = None
        if service_ids:
            allowed = {c for sid in service_ids for c in self._chunks_by_service.get(sid, [])}
        secs = set(sections) if sections else None
        raw = self._chunk_bm25.scores(query_tokens(query))
        lex = {self._chunk_ids[i]: v for i, v in raw.items()}
        vec = self._chunk_vec.search(query, k=200, restrict=allowed) if self._chunk_vec is not None else {}
        out = []
        for h in fuse(lex, vec, alpha):
            if allowed is not None and h.id not in allowed:
                continue
            c = self.chunks[h.id]
            if language and c.language.value != language:
                continue
            if secs and c.section not in secs:
                continue
            out.append(self._cite(c, h.score))
            if len(out) >= limit:
                break
        if not out and allowed:   # restricted query with no lexical overlap -> return the services' passages
            for cid in sorted(allowed)[:limit]:
                out.append(self._cite(self.chunks[cid], 0.0))
        return out

    def build_journey(self, goal_service_ids: List[str], user_states: Iterable[str] = (),
                      include_unverified: bool = False, react_flow: bool = False) -> Dict[str, Any]:
        info = {sid: {"documents_status": s.documents_status.value, "eligibility_status": s.eligibility_status.value,
                      "fees_status": s.fees.status.value, "provider": s.provider_en, "metrash": s.metrash,
                      "page_en": s.official_urls.get("page_en"), "verification_status": s.verification_status.value}
                for sid, s in self.services.items()}
        j = self.graph.journey([self.resolve_id(g) for g in goal_service_ids], user_states, include_unverified=include_unverified, service_info=info)
        return to_react_flow(j) if react_flow else j.to_dict()

    def stats(self) -> Dict[str, Any]:
        from collections import Counter
        return {"services": len(self.services), "requirements": len(self.requirements), "chunks": len(self.chunks),
                "sources": len(self.sources), "dependencies": len(self.dependencies), "states": len(self.states),
                "conflicts": len(self.conflicts),
                "verification": dict(Counter(s.verification_status.value for s in self.services.values()))}
