import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.llm import LLMClient
from app.rag import AskRequest, retrieve
from app.search import NumpyIndex


async def main(run_file: Path, mode: str) -> None:
    """Rifà solo la ricerca per le domande di una run salvata e confronta i retrieved_ids.

    Nessuna generazione: serve a verificare che un refactoring o un nuovo indice
    trovino le stesse fonti.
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
                mark = "uguale"
            elif set(now) == set(before):
                same_set += 1
                mark = "stesse fonti, ordine diverso"
            else:
                mark = f"DIVERSO: tolti {sorted(set(before) - set(now))}, nuovi {sorted(set(now) - set(before))}"
            print(f"[{row['id']:<20}] {mark}")
    finally:
        await llm.close()
    total = sum(1 for r in rows if "response" in r)
    print(f"\nIdentici {same}/{total}, stesse fonti in altro ordine {same_set}/{total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Confronta la ricerca con quella di una run salvata.")
    parser.add_argument("run_file", type=Path, help="es. data/runs/rag_week3-lang_qwen2.5_7b.jsonl")
    parser.add_argument("--mode", choices=["semantic", "hybrid"], default="semantic")
    args = parser.parse_args()
    asyncio.run(main(args.run_file, args.mode))
