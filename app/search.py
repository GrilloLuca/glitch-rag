import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from app.index_meta import IndexMismatchError, check_index_meta
from app.vector_index import top_k

TOKEN_RE = re.compile(r"\w+(?:\.\w+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def is_searchable(text: str) -> bool:
    return any(c.isalpha() for c in text)


# 60 is the constant used in the literature: it softens the gap between the top
# positions, so that no single method dominates.
def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class UnsupportedSearchModeError(ValueError):
    """The index in use cannot run this kind of search (e.g. hybrid on Qdrant)."""


@dataclass(frozen=True)
class Hit:
    record: dict
    score: float


class SearchIndex(Protocol):
    """What the RAG needs from an index: numpy in memory today, Qdrant or Azure AI Search next.

    The methods are async because a remote index answers over the network.
    """

    async def semantic(self, query_vector: np.ndarray, k: int) -> list[Hit]: ...

    async def hybrid(self, query: str, query_vector: np.ndarray, k: int) -> list[Hit]: ...


class NumpyIndex:
    """In-memory index: a numpy embedding matrix plus BM25 for keywords."""

    def __init__(self, records: list[dict], matrix: np.ndarray) -> None:
        keep = [i for i, r in enumerate(records) if is_searchable(r["text"])]
        self.records = [records[i] for i in keep]
        self.matrix = matrix[keep]
        self._bm25 = BM25Okapi([tokenize(r["text"]) for r in self.records])

    @classmethod
    def load(
        cls, index_dir: Path, embedding_model: str, records: str = "reviews.jsonl"
    ) -> "NumpyIndex":
        matrix = np.load(index_dir / "embeddings.npy")
        with (index_dir / records).open(encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        if len(items) != matrix.shape[0]:
            raise IndexMismatchError(
                f"{index_dir}: {len(items)} records but {matrix.shape[0]} vectors."
            )
        check_index_meta(
            index_dir, embedding_model, count=matrix.shape[0], dimensions=matrix.shape[1]
        )
        return cls(items, matrix)

    # Rankings by position: used by the comparison script and the tests.

    def rank_keyword(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        best = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in best if scores[i] > 0]

    def rank_semantic(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        return top_k(query_vector, self.matrix, k)

    def rank_hybrid(
        self, query: str, query_vector: np.ndarray, k: int, candidates: int = 50
    ) -> list[tuple[int, float]]:
        by_keyword = [i for i, _ in self.rank_keyword(query, candidates)]
        by_meaning = [i for i, _ in self.rank_semantic(query_vector, candidates)]
        return rrf([by_keyword, by_meaning])[:k]

    # SearchIndex

    def _hits(self, ranked: list[tuple[int, float]]) -> list[Hit]:
        return [Hit(self.records[i], score) for i, score in ranked]

    async def semantic(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        return self._hits(self.rank_semantic(query_vector, k))

    async def hybrid(self, query: str, query_vector: np.ndarray, k: int) -> list[Hit]:
        return self._hits(self.rank_hybrid(query, query_vector, k))


Agreement = Literal["identical", "ties only", "different"]


def compare_hits(reference: list[Hit], other: list[Hit], tolerance: float = 1e-5) -> Agreement:
    """Compare two result lists for the same query.

    If the scores match rank by rank, any difference in ids is between results with the
    same score (duplicates such as six identical "Bien" reviews), which no engine can
    order better than another.
    """
    if [h.record["id"] for h in reference] == [h.record["id"] for h in other]:
        return "identical"
    if len(reference) == len(other) and all(
        abs(a.score - b.score) <= tolerance for a, b in zip(reference, other)
    ):
        return "ties only"
    return "different"


def max_score_gap(reference: list[Hit], other: list[Hit]) -> float:
    """Largest score difference for the same record in both lists."""
    scores = {h.record["id"]: h.score for h in other}
    gaps = [abs(h.score - scores[h.record["id"]]) for h in reference if h.record["id"] in scores]
    return max(gaps, default=0.0)
