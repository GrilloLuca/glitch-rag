import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.llm import LLMClient
from app.rag import AskRequest, retrieve
from app.search import NumpyIndex


async def main(run_file: Path, mode: str) -> None:
    """Re-run only the retrieval for the questions of a saved run and compare retrieved_ids.

    No generation: it checks that a refactoring or a new index finds the same sources.
    """
    settings = get_settings()
    search = NumpyIndex.load(settings.index_dir, settings.embedding_model)
    docs_search = NumpyIndex.load(
        settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl"
    )
    with run_file.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    llm = LLMClient(settings)
    same = same_set = 0
    try:
        for row in rows:
            if "response" not in row:
                continue
            docs, reviews = await retrieve(
                llm, search, docs_search, AskRequest(question=row["question"], mode=mode)
            )
            now = [d["id"] for d in docs] + [r["id"] for r in reviews]
            before = row["response"]["retrieved_ids"]
            if now == before:
                same += 1
                mark = "same"
            elif set(now) == set(before):
                same_set += 1
                mark = "same sources, different order"
            else:
                mark = f"DIFFERENT: removed {sorted(set(before) - set(now))}, added {sorted(set(now) - set(before))}"
            print(f"[{row['id']:<20}] {mark}")
    finally:
        await llm.close()
    total = sum(1 for r in rows if "response" in r)
    print(f"\nIdentical {same}/{total}, same sources in another order {same_set}/{total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare retrieval with the one recorded in a saved run.")
    parser.add_argument("run_file", type=Path, help="e.g. data/runs/rag_week3-lang_qwen2.5_7b.jsonl")
    parser.add_argument("--mode", choices=["semantic", "hybrid"], default="semantic")
    args = parser.parse_args()
    asyncio.run(main(args.run_file, args.mode))
