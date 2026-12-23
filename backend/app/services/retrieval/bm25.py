"""Okapi BM25 over chunk text (in memory, per index + document set).

    idf(t)    = ln(1 + (N - df + 0.5) / (df + 0.5))          (Lucene variant, always > 0)
    score(d)  = sum_t idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

Tokenisation: lower-case word tokens (unicode ``\\w``), English stop words removed, a
light plural fold (``refunds`` -> ``refund``). Deliberately simple and documented so
scores can be explained in the UI; query terms are de-duplicated.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def _fold(tok: str) -> str:
    if len(tok) > 3 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [
        _fold(t)
        for t in (m.group(0).lower() for m in _TOKEN.finditer(text))
        if t not in STOPWORDS and not (len(t) == 1 and not t.isdigit())
    ]


@dataclass(frozen=True)
class BM25Hit:
    index: int  # position in the corpus
    score: float
    matched_terms: tuple[str, ...]


class BM25Index:
    def __init__(self, texts: list[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: list[Counter[str]] = [Counter(tokenize(t)) for t in texts]
        self._len = [sum(c.values()) for c in self._tf]
        self.n = len(texts)
        self.avgdl = (sum(self._len) / self.n) if self.n else 0.0
        df: Counter[str] = Counter()
        for c in self._tf:
            df.update(c.keys())
        self._idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def search(self, query: str, k: int) -> list[BM25Hit]:
        terms = list(dict.fromkeys(tokenize(query)))
        terms = [t for t in terms if t in self._idf]
        if not terms or not self.n:
            return []
        hits: list[BM25Hit] = []
        for i, tf in enumerate(self._tf):
            score, matched = 0.0, []
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / (self.avgdl or 1))
            for t in terms:
                f = tf.get(t)
                if f:
                    score += self._idf[t] * f * (self.k1 + 1) / (f + norm)
                    matched.append(t)
            if score > 0:
                hits.append(BM25Hit(i, score, tuple(matched)))
        hits.sort(key=lambda h: (-h.score, h.index))
        return hits[:k]
