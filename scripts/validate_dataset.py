#!/usr/bin/env python3
"""Validate the whole dataset: schema, referential integrity, citation integrity, dedup, graph.

Exit code 1 if any *error* is found (warnings never fail the build). Writes data/reports/validation_report.json.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.graph import DependencyGraph  # noqa: E402
from knowledge_base.jsonl import DATA, load_jsonl, write_json  # noqa: E402
from knowledge_base.models import (CatalogRecord, Conflict, Dependency, EvidenceChunk, FactStatus, Requirement,  # noqa: E402
                                   Service, Source, StateNode)
from knowledge_base.textutil import sha256_text  # noqa: E402

FILES = {
    "catalog/catalog_records.jsonl": CatalogRecord, "enriched/services.jsonl": Service,
    "enriched/requirements.jsonl": Requirement, "evidence/chunks.jsonl": EvidenceChunk,
    "provenance/sources.jsonl": Source, "graph/dependencies.jsonl": Dependency,
    "graph/state_nodes.jsonl": StateNode, "conflicts/conflicts.jsonl": Conflict,
}
ID_FIELD = {CatalogRecord: "record_id", Service: "service_id", Requirement: "requirement_id", EvidenceChunk: "chunk_id",
            Source: "source_id", Dependency: "dependency_id", StateNode: "node_id", Conflict: "conflict_id"}


def validate(data_dir: Path = DATA) -> dict:
    errors, warnings = [], []
    objs = {}
    for rel, model in FILES.items():
        rows = load_jsonl(data_dir / rel)
        if not rows:
            warnings.append(f"{rel}: missing or empty")
        parsed, ids = [], Counter()
        for i, r in enumerate(rows):
            try:
                o = model.model_validate(r)
                parsed.append(o)
                ids[getattr(o, ID_FIELD[model])] += 1
            except Exception as e:
                errors.append(f"{rel}:{i + 1}: schema: {str(e).splitlines()[0][:200]}")
        for k, n in ids.items():
            if n > 1:
                errors.append(f"{rel}: duplicate id {k} x{n}")
        objs[model] = parsed

    services = {s.service_id: s for s in objs[Service]}
    chunks = {c.chunk_id: c for c in objs[EvidenceChunk]}
    sources = {s.source_id: s for s in objs[Source]}
    states = {s.node_id: s for s in objs[StateNode]}

    def check_refs(owner: str, refs, require_quote=False):
        for e in refs:
            c = chunks.get(e.chunk_id)
            if c is None:
                errors.append(f"{owner}: evidence chunk {e.chunk_id} not found")
            elif e.quote and e.quote not in c.text:
                errors.append(f"{owner}: quote not found verbatim in {e.chunk_id}")
            elif require_quote and not e.quote:
                errors.append(f"{owner}: quote required")

    # chunks / sources
    for c in objs[EvidenceChunk]:
        if c.source_id not in sources:
            errors.append(f"chunk {c.chunk_id}: unknown source {c.source_id}")
        if c.service_id and c.service_id not in services:
            errors.append(f"chunk {c.chunk_id}: unknown service {c.service_id}")
        if c.sha256 != sha256_text(c.text):
            errors.append(f"chunk {c.chunk_id}: sha256 mismatch")
    # services
    page_urls = Counter()
    for s in objs[Service]:
        for x in s.source_ids:
            if x not in sources:
                errors.append(f"service {s.service_id}: unknown source {x}")
        for f in ("description_en", "description_ar", "processing_time", "validity"):
            check_refs(f"service {s.service_id}.{f}", getattr(s, f).evidence)
        check_refs(f"service {s.service_id}.fees", s.fees.evidence)
        for it in s.fees.items:
            check_refs(f"service {s.service_id}.fees.item", it.evidence, require_quote=True)
            if it.amount_qar is not None and it.evidence and it.evidence[0].quote:
                q = it.evidence[0].quote.replace(",", "")
                if not re.search(re.escape(str(int(it.amount_qar)) if it.amount_qar == int(it.amount_qar) else str(it.amount_qar)), q):
                    errors.append(f"service {s.service_id}: fee amount {it.amount_qar} not in quote")
        if s.metrash == "explicitly_supported":
            check_refs(f"service {s.service_id}.metrash", s.metrash_evidence, require_quote=True)
            if not any(re.search(r"metrash|مطراش", e.quote or "", re.I) for e in s.metrash_evidence):
                errors.append(f"service {s.service_id}: Metrash evidence does not mention Metrash")
        for st in s.application_steps:
            check_refs(f"service {s.service_id}.step{st.order}", st.evidence)
        check_refs(f"service {s.service_id}.applicants", s.applicant_types_evidence)
        if s.documents_status == FactStatus.not_applicable:
            warnings.append(f"service {s.service_id}: documents marked not_applicable - confirm source says none required")
        if s.verification_status.value in ("source_extracted", "reviewed") and not any(x.startswith("src.hukoomi") for x in s.source_ids):
            errors.append(f"service {s.service_id}: enriched status without an official page source")
        if s.official_urls.get("page_en"):
            page_urls[s.official_urls["page_en"]] += 1
        if not (s.title_en or s.title_ar):
            errors.append(f"service {s.service_id}: no title")
    for u, n in page_urls.items():
        if n > 1:
            errors.append(f"duplicate service page url {u} x{n}")
    # requirements
    for r in objs[Requirement]:
        if r.service_id not in services:
            errors.append(f"requirement {r.requirement_id}: unknown service")
        check_refs(f"requirement {r.requirement_id}", r.evidence)
        if r.state_node and r.state_node not in states and states:
            errors.append(f"requirement {r.requirement_id}: unknown state {r.state_node}")
    # dependencies + graph
    for d in objs[Dependency]:
        check_refs(f"dependency {d.dependency_id}", d.evidence, require_quote=d.blocking)
    graph = DependencyGraph(objs[Dependency], objs[StateNode])
    for e in graph.validate(set(services) | set(states)):
        errors.append("graph: " + e)
    # conflicts
    for c in objs[Conflict]:
        if c.service_id and c.service_id not in services:
            errors.append(f"conflict {c.conflict_id}: unknown service")

    vs = Counter(s.verification_status.value for s in objs[Service])
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {m.__name__: len(v) for m, v in objs.items()},
        "verification_status": vs,
        "errors": len(errors), "warnings": len(warnings),
        "error_samples": errors[:200], "warning_samples": warnings[:200],
        "arabic_title_coverage": round(sum(1 for s in objs[Service] if s.title_ar) / max(1, len(objs[Service])), 4),
        "chunks_by_language": Counter(c.language.value for c in objs[EvidenceChunk]),
        "claims_with_evidence": {
            "fee_items": sum(len(s.fees.items) for s in objs[Service]),
            "requirements": len(objs[Requirement]),
            "metrash_claims": sum(1 for s in objs[Service] if s.metrash == "explicitly_supported"),
            "blocking_dependencies": sum(d.blocking for d in objs[Dependency]),
        },
    }
    return report


def main():
    rep = validate()
    write_json(DATA / "reports" / "validation_report.json", rep)
    print(json.dumps({k: rep[k] for k in ("counts", "verification_status", "errors", "warnings")}, indent=1, default=str))
    for e in rep["error_samples"][:20]:
        print("ERROR", e)
    sys.exit(1 if rep["errors"] else 0)


if __name__ == "__main__":
    main()
