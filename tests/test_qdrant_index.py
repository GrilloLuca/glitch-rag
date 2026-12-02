import asyncio

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient, models

from app.index_meta import IndexMismatchError
from app.qdrant_index import QdrantIndex, collection_name, point_id
from app.search import UnsupportedSearchModeError
from app.vector_index import normalize

RECORDS = [
    {"id": "aaaaaaaaaaaa", "text": "Datamosh is paid now"},
    {"id": "bbbbbbbbbbbb", "text": "Great VHS effect"},
    {"id": "cccccccccccc", "text": "The app crashes on export"},
]
VECTORS = normalize(np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32))


async def make_client(
    points: bool = True, collections: tuple[str, ...] = ("reviews-bge-m3",)
) -> AsyncQdrantClient:
    """In-process, in-memory Qdrant: no Docker and no network in the tests."""
    client = AsyncQdrantClient(location=":memory:")
    for name in collections:
        await client.create_collection(
            name,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        if points:
            await client.upsert(
                name,
                points=[
                    models.PointStruct(id=point_id(r["id"]), vector=v.tolist(), payload=r)
                    for r, v in zip(RECORDS, VECTORS)
                ],
            )
    return client


def test_point_id_is_the_hex_id_as_integer():
    assert point_id("a25614abb351") == 0xA25614ABB351
    assert f"{point_id('0000000000ff'):012x}" == "0000000000ff"


def test_collection_name_contains_a_safe_model_name():
    assert collection_name("reviews", "bge-m3") == "reviews-bge-m3"
    assert collection_name("docs", "nomic-embed-text:v1.5") == "docs-nomic-embed-text-v1-5"


# In memory the search is always exact, so exact=True changes nothing here.
@pytest.mark.filterwarnings("ignore:Local mode performs exact")
def test_semantic_returns_records_by_similarity():
    async def run():
        client = await make_client()
        index = await QdrantIndex.connect(client, "reviews-bge-m3", exact=True)
        query = normalize(np.array([[1.0, 0.1]], dtype=np.float32))[0]
        return await index.semantic(query, k=2)

    hits = asyncio.run(run())
    assert [hit.record["id"] for hit in hits] == ["aaaaaaaaaaaa", "cccccccccccc"]
    assert hits[0].record["text"] == "Datamosh is paid now"
    assert hits[0].score > hits[1].score


def test_connect_refuses_missing_collection():
    async def run():
        client = await make_client()
        await QdrantIndex.connect(client, "reviews-nomic-embed-text")

    with pytest.raises(IndexMismatchError, match="load_qdrant"):
        asyncio.run(run())


def test_connect_refuses_empty_collection():
    async def run():
        client = await make_client(points=False)
        await QdrantIndex.connect(client, "reviews-bge-m3")

    with pytest.raises(IndexMismatchError, match="empty"):
        asyncio.run(run())


def test_hybrid_is_not_supported():
    async def run():
        client = await make_client()
        index = await QdrantIndex.connect(client, "reviews-bge-m3")
        await index.hybrid("datamosh", VECTORS[0], k=2)

    with pytest.raises(UnsupportedSearchModeError):
        asyncio.run(run())
