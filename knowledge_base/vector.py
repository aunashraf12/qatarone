"""Local vector index for semantic retrieval.

Backends
  * ``st``   - Hugging Face sentence-transformers model (default
               ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2``, supports Arabic+English),
               stored as normalised float32 vectors; FAISS (``faiss-cpu``) is used when installed,
               otherwise exact NumPy inner product (fast enough for <100k chunks).
  * ``hash`` - dependency-light fallback: hashed character n-gram TF-IDF vectors (NumPy only). It is
               NOT a neural embedding; it adds fuzzy/sub-word matching (Arabic morphology, typos) and
               keeps the hybrid pipeline runnable fully offline.

Index files: ``data/index/<name>/{vectors.npy, ids.json, meta.json}`` (reproducible, git-ignored).
"""
from __future__ import annotations

import json
import math
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .textutil import char_ngrams

DEFAULT_ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
HASH_DIM = 2 ** 11  # 2048 buckets: ~8 KB per document, keeps 10k+ chunks under ~100 MB


def _np():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


class HashEmbedder:
    name = "hash-char-ngram-tfidf"

    def __init__(self, dim: int = HASH_DIM, idf: Optional[Dict[int, float]] = None):
        self.dim, self.idf = dim, idf or {}

    def _buckets(self, text: str) -> Dict[int, float]:
        counts: Dict[int, float] = {}
        for g in char_ngrams(text):
            h = zlib.crc32(g.encode("utf-8")) % self.dim
            counts[h] = counts.get(h, 0.0) + 1.0
        return counts

    def fit(self, texts: Sequence[str]) -> "HashEmbedder":
        df: Dict[int, int] = {}
        for t in texts:
            for h in self._buckets(t):
                df[h] = df.get(h, 0) + 1
        n = len(texts)
        self.idf = {h: math.log((1 + n) / (1 + c)) + 1 for h, c in df.items()}
        return self

    def encode(self, texts: Sequence[str]):
        np = _np()
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for h, c in self._buckets(t).items():
                m[i, h] = (1 + math.log(c)) * self.idf.get(h, 1.0)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return m / norms


class STEmbedder:
    def __init__(self, model_name: str = DEFAULT_ST_MODEL):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]):
        return self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).astype("float32")


class VectorIndex:
    def __init__(self, ids: List[str], vectors, embedder, meta: dict):
        self.ids, self.vectors, self.embedder, self.meta = ids, vectors, embedder, meta
        self._faiss = None
        try:
            import faiss  # optional
            idx = faiss.IndexFlatIP(vectors.shape[1])
            idx.add(vectors)
            self._faiss = idx
        except Exception:
            pass

    @classmethod
    def build(cls, ids: List[str], texts: List[str], backend: str = "hash", model: str = DEFAULT_ST_MODEL) -> "VectorIndex":
        if backend == "st":
            emb = STEmbedder(model)
        else:
            emb = HashEmbedder().fit(texts)
        vecs = emb.encode(texts)
        return cls(ids, vecs, emb, {"backend": backend, "model": emb.name, "dim": int(vecs.shape[1]), "count": len(ids)})

    def save(self, path: Path) -> None:
        np = _np()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.meta["backend"] == "hash":
            # sparse-friendly storage: keep only idf, re-encode at load (vectors are cheap to recompute)
            (path / "idf.json").write_text(json.dumps(self.embedder.idf), encoding="utf-8")
        else:
            np.save(path / "vectors.npy", self.vectors)
        (path / "ids.json").write_text(json.dumps(self.ids, ensure_ascii=False), encoding="utf-8")
        (path / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, texts_by_id: Optional[Dict[str, str]] = None) -> Optional["VectorIndex"]:
        np = _np()
        path = Path(path)
        if np is None or not (path / "meta.json").exists():
            return None
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        ids = json.loads((path / "ids.json").read_text(encoding="utf-8"))
        if meta["backend"] == "hash":
            idf = {int(k): v for k, v in json.loads((path / "idf.json").read_text(encoding="utf-8")).items()}
            emb = HashEmbedder(idf=idf)
            if texts_by_id is None:
                return None
            vecs = emb.encode([texts_by_id.get(i, "") for i in ids])
        else:
            try:
                emb = STEmbedder(meta["model"])
            except Exception:
                return None   # model not installed -> caller falls back to lexical only
            vecs = np.load(path / "vectors.npy")
        return cls(ids, vecs, emb, meta)

    def search(self, query: str, k: int = 50, restrict: Optional[set] = None) -> Dict[str, float]:
        q = self.embedder.encode([query])
        if self._faiss is not None and restrict is None:
            scores, idx = self._faiss.search(q, min(k, len(self.ids)))
            return {self.ids[i]: float(s) for s, i in zip(scores[0], idx[0]) if i >= 0}
        sims = self.vectors @ q[0]
        np = _np()
        order = np.argsort(-sims)
        out = {}
        for i in order:
            if restrict is not None and self.ids[i] not in restrict:
                continue
            out[self.ids[i]] = float(sims[i])
            if len(out) >= k:
                break
        return out
