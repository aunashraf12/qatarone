#!/usr/bin/env python3
"""Build local vector indexes for semantic retrieval (services + evidence chunks).

    python scripts/build_embeddings.py                 # auto: sentence-transformers if installed, else hash fallback
    python scripts/build_embeddings.py --backend st --model intfloat/multilingual-e5-small
    python scripts/build_embeddings.py --backend hash  # dependency-light, fully offline

Index files are written to data/index/{services,chunks}_{st|hash}/ and are git-ignored build artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.jsonl import DATA, write_json  # noqa: E402
from knowledge_base.loader import KnowledgeBase, _service_doc  # noqa: E402
from knowledge_base.vector import DEFAULT_ST_MODEL, VectorIndex  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["auto", "st", "hash"], default="auto")
    ap.add_argument("--model", default=DEFAULT_ST_MODEL)
    args = ap.parse_args(argv)
    backend = args.backend
    if backend == "auto":
        try:
            import sentence_transformers  # noqa: F401
            backend = "st"
        except ImportError:
            backend = "hash"
            print("sentence-transformers not installed -> using hash fallback (pip install sentence-transformers faiss-cpu)")
    kb = KnowledgeBase.load()
    t0 = time.time()
    sids = sorted(kb.services)
    si = VectorIndex.build(sids, [_service_doc(kb.services[i]) for i in sids], backend, args.model)
    si.save(DATA / "index" / f"services_{backend}")
    cids = sorted(kb.chunks)
    ci = VectorIndex.build(cids, [kb.chunks[c].text for c in cids], backend, args.model)
    ci.save(DATA / "index" / f"chunks_{backend}")
    meta = {"backend": backend, "model": si.meta["model"], "services": len(sids), "chunks": len(cids),
            "seconds": round(time.time() - t0, 1)}
    write_json(DATA / "reports" / "embeddings_report.json", meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
