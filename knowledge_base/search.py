"""Lexical (BM25, bilingual) and hybrid ranking for services and evidence chunks."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .synonyms import downweights, expand_query, weighted_expansions
from .textutil import tokenize


class BM25:
    """Field-weighted BM25 over pre-tokenised documents (pure Python, no dependencies)."""

    def __init__(self, docs: Sequence[List[str]], k1: float = 1.4, b: float = 0.7):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.lens = [len(d) for d in docs]
        self.avg = (sum(self.lens) / self.N) if self.N else 0.0
        self.tf = [Counter(d) for d in docs]
        df = Counter()
        for d in self.tf:
            df.update(d.keys())
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.postings: Dict[str, List[int]] = defaultdict(list)
        for i, d in enumerate(self.tf):
            for t in d:
                self.postings[t].append(i)

    def scores(self, q_tokens: Iterable[Tuple[str, float]]) -> Dict[int, float]:
        out: Dict[int, float] = defaultdict(float)
        for t, w in q_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tf[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1))
                out[i] += w * idf * f * (self.k1 + 1) / denom
        return out


def query_tokens(query: str, expand: bool = True) -> List[Tuple[str, float]]:
    """Tokens with weights: original terms 1.0, expansion terms 0.5 (deduplicated, max weight kept)."""
    weights: Dict[str, float] = {}
    for t in tokenize(query):
        weights[t] = 1.0
    if expand:
        for phrase in expand_query(query):
            for t in tokenize(phrase):
                weights[t] = max(weights.get(t, 0.0), 0.5)
        for phrase, w in weighted_expansions(query):
            for t in tokenize(phrase):
                weights[t] = max(weights.get(t, 0.0), w)
        for terms, cap in downweights(query):          # caps are applied last so no expansion can undo them
            for t in tokenize(terms):
                if t in weights:
                    weights[t] = min(weights[t], cap)
    return list(weights.items())


@dataclass
class Hit:
    id: str
    score: float
    lexical: float = 0.0
    vector: float = 0.0


def fuse(lex: Dict[str, float], vec: Dict[str, float], alpha: float = 0.6) -> List[Hit]:
    """Min-max normalise both score sets and combine: alpha*lex + (1-alpha)*vec."""
    def norm(d):
        if not d:
            return {}
        hi, lo = max(d.values()), min(d.values())
        span = (hi - lo) or 1.0
        return {k: (v - lo) / span if hi != lo else 1.0 for k, v in d.items()}
    nl, nv = norm(lex), norm(vec)
    a = alpha if nv else 1.0
    ids = set(nl) | set(nv)
    hits = [Hit(i, a * nl.get(i, 0.0) + (1 - a) * nv.get(i, 0.0), lex.get(i, 0.0), vec.get(i, 0.0)) for i in ids]
    hits.sort(key=lambda h: (-h.score, h.id))
    return hits
