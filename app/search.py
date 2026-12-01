import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from app.index_meta import IndexMismatchError, check_index_meta
from app.vector_index import top_k

TOKEN_RE = re.compile(r"\w+(?:\.\w+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def is_searchable(text: str) -> bool:
    return any(c.isalpha() for c in text)


# Il 60 è la costante usata in letteratura:
# attenua la differenza tra le prime posizioni, così nessun metodo da solo domina.
def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


@dataclass(frozen=True)
class Hit:
    record: dict
    score: float


class SearchIndex(Protocol):
    """Ciò che il RAG chiede a un indice: oggi numpy in memoria, domani Qdrant o Azure AI Search.

    I metodi sono async perché un indice remoto risponde via rete.
    """

    async def semantic(self, query_vector: np.ndarray, k: int) -> list[Hit]: ...

    async def hybrid(self, query: str, query_vector: np.ndarray, k: int) -> list[Hit]: ...


class NumpyIndex:
    """Indice in memoria: matrice di embedding numpy più BM25 per le parole chiave."""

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
                f"{index_dir}: {len(items)} record ma {matrix.shape[0]} vettori."
            )
        check_index_meta(
            index_dir, embedding_model, count=matrix.shape[0], dimensions=matrix.shape[1]
        )
        return cls(items, matrix)

    # Classifiche per posizione: servono allo script di confronto e ai test.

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
