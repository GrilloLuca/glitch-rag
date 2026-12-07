import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.index_meta import write_index_meta
from app.llm import LLMClient, LLMRateLimitError
from app.reviews_source import load_reviews
from app.vector_index import normalize

RATE_LIMIT_WAIT_SECONDS = 15
RATE_LIMIT_ATTEMPTS = 10


async def embed_with_retry(llm: LLMClient, texts: list[str]) -> list[list[float]]:
    """Hosted providers limit embeddings per minute: wait and resend the same batch."""
    for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
        try:
            return await llm.embed_documents(texts)
        except LLMRateLimitError:
            if attempt == RATE_LIMIT_ATTEMPTS:
                raise
            print(f"  rate limit, waiting {RATE_LIMIT_WAIT_SECONDS}s", end="", flush=True)
            await asyncio.sleep(RATE_LIMIT_WAIT_SECONDS)
    raise AssertionError("unreachable")


async def main(src_dir: Path) -> None:
    settings = get_settings()
    reviews = list({r.id: r for r in load_reviews(src_dir)}.values())
    print(f"{len(reviews)} reviews with text")

    llm = LLMClient(settings)
    vectors: list[list[float]] = []
    size = settings.embedding_batch_size
    started = time.perf_counter()
    try:
        for start in range(0, len(reviews), size):
            batch = reviews[start : start + size]
            vectors.extend(await embed_with_retry(llm, [r.text for r in batch]))
            print(f"\r{start + len(batch)}/{len(reviews)}", end="", flush=True)
    finally:
        await llm.close()

    matrix = normalize(np.array(vectors, dtype=np.float32))
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", matrix)
    with (index_dir / "reviews.jsonl").open("w", encoding="utf-8") as out:
        for r in reviews:
            out.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    # Written last: an index without its meta file is incomplete.
    write_index_meta(
        index_dir, settings.embedding_model, count=matrix.shape[0], dimensions=matrix.shape[1]
    )

    elapsed = time.perf_counter() - started
    print(
        f"\nIndex in {index_dir}: {matrix.shape[0]} vectors of {matrix.shape[1]} dimensions, "
        f"{elapsed:.0f}s"
    )


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
