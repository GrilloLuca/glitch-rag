import time

from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.qdrant_index import collection_name, point_id
from app.search import NumpyIndex


def load(client: QdrantClient, name: str, index: NumpyIndex) -> None:
    """Copia in Qdrant i vettori e i record di un indice numpy, senza ricalcolare nulla."""
    started = time.perf_counter()
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config=models.VectorParams(
            size=index.matrix.shape[1], distance=models.Distance.COSINE
        ),
    )
    client.upload_collection(
        name,
        vectors=index.matrix,
        payload=index.records,
        ids=[point_id(r["id"]) for r in index.records],
        batch_size=256,
    )
    count = client.count(name, exact=True).count
    if count != len(index.records):
        raise SystemExit(f"{name}: caricati {count} punti invece di {len(index.records)}")
    print(f"{name:<20} {count:>6} punti  {time.perf_counter() - started:5.1f}s")


def main() -> None:
    settings = get_settings()
    reviews = NumpyIndex.load(settings.index_dir, settings.embedding_model)
    docs = NumpyIndex.load(settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl")
    client = QdrantClient(url=settings.qdrant_url)
    try:
        load(client, collection_name("reviews", settings.embedding_model), reviews)
        load(client, collection_name("docs", settings.embedding_model), docs)
    finally:
        client.close()


if __name__ == "__main__":
    main()
