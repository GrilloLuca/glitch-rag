import argparse
import asyncio
from collections import Counter
from pathlib import Path

import numpy as np
from qdrant_client import AsyncQdrantClient

from app.config import get_settings
from app.llm import LLMClient
from app.qdrant_index import QdrantIndex, collection_name
from app.rag import AskRequest
from app.search import Hit, NumpyIndex, SearchIndex, compare_hits, max_score_gap
from app.vector_index import normalize
from scripts.eval_rag import load_questions

K_REVIEWS = AskRequest.model_fields["k"].default
K_DOCS = AskRequest.model_fields["k_docs"].default


def print_difference(kind: str, mode: str, reference: list[Hit], other: list[Hit]) -> None:
    """Side by side, rank by rank; * marks a record that only one of the two returned."""
    ref_ids = {h.record["id"] for h in reference}
    other_ids = {h.record["id"] for h in other}
    print(f"      {kind}: numpy | Qdrant {mode}")
    for rank, (a, b) in enumerate(zip(reference, other), start=1):
        a_mark = "*" if a.record["id"] not in other_ids else " "
        b_mark = "*" if b.record["id"] not in ref_ids else " "
        print(
            f"      {rank}. {a_mark}{a.record['id']} {a.score:.4f} {a.record['text'][:40]!r:<44}"
            f"| {b_mark}{b.record['id']} {b.score:.4f} {b.record['text'][:40]!r}"
        )


async def main(questions_file: Path) -> None:
    """Same query vectors on numpy, Qdrant exact and Qdrant approximate (HNSW).

    Only retrieval: the chat model is never called, only the embedding model.
    """
    settings = get_settings()
    questions = load_questions(questions_file)

    llm = LLMClient(settings)
    try:
        raw = await llm.embed_queries([q.question for q in questions])
    finally:
        await llm.close()
    vectors = normalize(np.array(raw, dtype=np.float32))

    numpy_indexes = {
        "reviews": NumpyIndex.load(settings.index_dir, settings.embedding_model),
        "docs": NumpyIndex.load(
            settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl"
        ),
    }
    k = {"reviews": K_REVIEWS, "docs": K_DOCS}
    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        qdrant: dict[str, dict[str, SearchIndex]] = {"exact": {}, "approximate": {}}
        for kind in numpy_indexes:
            name = collection_name(kind, settings.embedding_model)
            qdrant["exact"][kind] = await QdrantIndex.connect(client, name, exact=True)
            qdrant["approximate"][kind] = await QdrantIndex.connect(client, name, exact=False)
            info = await client.get_collection(name)
            print(
                f"{name}: {info.points_count} points, "
                f"{info.indexed_vectors_count} in the HNSW index"
            )
        print()

        counts = {mode: Counter() for mode in qdrant}
        gaps = dict.fromkeys(qdrant, 0.0)
        for question, vector in zip(questions, vectors):
            line = []
            details = []
            for mode, indexes in qdrant.items():
                verdicts = []
                for kind, reference_index in numpy_indexes.items():
                    reference = await reference_index.semantic(vector, k[kind])
                    other = await indexes[kind].semantic(vector, k[kind])
                    verdict = compare_hits(reference, other)
                    gaps[mode] = max(gaps[mode], max_score_gap(reference, other))
                    if verdict != "identical":
                        verdicts.append(f"{kind} {verdict}")
                    if verdict == "different":
                        details.append((mode, kind, reference, other))
                worst = "different" if any("different" in v for v in verdicts) else (
                    "ties only" if verdicts else "identical"
                )
                counts[mode][worst] += 1
                line.append(f"{mode}: {worst}" + (f" ({', '.join(verdicts)})" if verdicts else ""))
            print(f"[{question.id:<20}] " + " | ".join(line))
            for mode, kind, reference, other in details:
                print_difference(kind, mode, reference, other)
    finally:
        await client.close()

    print()
    for mode, counter in counts.items():
        summary = ", ".join(f"{name} {counter[name]}" for name in ("identical", "ties only", "different"))
        print(f"Qdrant {mode:<11} vs numpy: {summary}; max score gap {gaps[mode]:.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare numpy and Qdrant retrieval on the questions of the RAG evaluation."
    )
    parser.add_argument("questions", type=Path, nargs="?", default=Path("evals/rag_questions.jsonl"))
    args = parser.parse_args()
    asyncio.run(main(args.questions))
