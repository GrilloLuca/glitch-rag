import re

import numpy as np
from qdrant_client import AsyncQdrantClient, models

from app.index_meta import IndexMismatchError
from app.search import Hit, UnsupportedSearchModeError

# Qdrant accepts only unsigned integers or UUIDs as point ids. Our ids are 12 hex
# digits (48 bits): as an integer they fit in 64 bits and convert back.


def point_id(record_id: str) -> int:
    return int(record_id, 16)


def collection_name(kind: str, embedding_model: str) -> str:
    """The embedding model is part of the name: with another model the collection does
    not exist, and the error comes at once instead of wrong results."""
    return f"{kind}-{re.sub(r'[^A-Za-z0-9_-]', '-', embedding_model)}"


class QdrantIndex:
    """SearchIndex on a Qdrant collection. The client is shared; whoever creates it closes it.

    exact=True compares the query with every point, as numpy does; with False Qdrant uses
    its approximate index (HNSW), faster on large collections.
    """

    def __init__(self, client: AsyncQdrantClient, collection: str, exact: bool = False) -> None:
        self._client = client
        self.collection = collection
        self.exact = exact

    @classmethod
    async def connect(
        cls, client: AsyncQdrantClient, collection: str, exact: bool = False
    ) -> "QdrantIndex":
        if not await client.collection_exists(collection):
            raise IndexMismatchError(
                f"Qdrant collection {collection} not found: run scripts.load_qdrant "
                "with the same EMBEDDING_MODEL."
            )
        if (await client.count(collection, exact=True)).count == 0:
            raise IndexMismatchError(f"Qdrant collection {collection} is empty.")
        return cls(client, collection, exact)

    async def semantic(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        response = await self._client.query_points(
            self.collection,
            query=query_vector.tolist(),
            limit=k,
            with_payload=True,
            search_params=models.SearchParams(exact=self.exact),
        )
        return [Hit(point.payload, point.score) for point in response.points]

    async def hybrid(self, query: str, query_vector: np.ndarray, k: int) -> list[Hit]:
        raise UnsupportedSearchModeError(
            "Hybrid search is not available with Qdrant: use mode=semantic."
        )
