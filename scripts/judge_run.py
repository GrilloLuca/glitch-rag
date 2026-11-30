import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.config import get_settings, judge_settings
from app.judge import (
    VERDICTS,
    check_evidence,
    compare,
    confusion,
    drop_citation_markers,
    judge_answer,
    overall_verdict,
)
from app.llm import LLMClient, LLMError
from app.rag import AskResponse

RUNS_DIR = Path("data/runs")


def load_labels(path: Path, run_file: Path) -> dict[str, str]:
    labels = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["run_file"] == run_file.name:
                    labels[row["id"]] = row["label"]
    return labels


async def main(
    run_file: Path,
    labels_file: Path | None,
    limit: int | None,
    only: list[str] | None,
    tag: str | None,
    force: bool,
) -> None:
    settings = judge_settings(get_settings())
    model_tag = settings.llm_model.replace(":", "_")
    suffix = f"__{tag}" if tag else ""
    dst = RUNS_DIR / f"judge_{run_file.stem}__{model_tag}{suffix}.jsonl"
    if dst.exists() and not force:
        sys.exit(f"{dst} esiste già: usa --force per sovrascriverlo.")

    labels = load_labels(labels_file, run_file) if labels_file else {}
    with run_file.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    records = [r for r in records if "error" not in r]
    if only:
        unknown = set(only) - {r["id"] for r in records}
        if unknown:
            sys.exit(f"Id non presenti nella run: {', '.join(sorted(unknown))}")
        records = [r for r in records if r["id"] in only]
    records = records[:limit]
    effort = settings.llm_reasoning_effort or "predefinito del modello"
    print(f"Giudice: {settings.llm_model}, ragionamento: {effort}, risposte: {len(records)}")

    llm = LLMClient(settings)
    pairs = []
    raw_pairs = []
    try:
        with dst.open("w", encoding="utf-8") as out:
            for r in records:
                started = time.perf_counter()
                response = AskResponse.model_validate(r["response"])
                try:
                    judgement = drop_citation_markers(
                        await judge_answer(llm, r["question"], response)
                    )
                except LLMError as e:
                    print(f"[{r['id']}] ERRORE: {e}")
                    out.write(json.dumps({"id": r["id"], "error": str(e)}) + "\n")
                    continue
                seconds = time.perf_counter() - started
                checked = check_evidence(judgement, response)
                raw_verdict = overall_verdict(judgement)
                verdict = overall_verdict(checked)
                manual = labels.get(r["id"])
                out.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "seconds": round(seconds, 1),
                            "verdict": verdict,
                            "verdict_without_check": raw_verdict,
                            "manual": manual,
                            "judgement": judgement.model_dump(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if manual is None:
                    mark = ""
                else:
                    pairs.append((manual, verdict))
                    raw_pairs.append((manual, raw_verdict))
                    mark = "uguale" if manual == verdict else f"DIVERSO (a mano: {manual})"
                print(f"[{r['id']:<20}] {seconds:6.1f}s  {verdict:<10}  {mark}")
                for before, after in zip(judgement.claims, checked.claims):
                    if after.verdict != "supported":
                        why = " (citazione non trovata)" if before.verdict == "supported" else ""
                        print(f"      {after.verdict}{why}: {after.claim[:100]}")
    finally:
        await llm.close()

    print(f"\nGiudice: {settings.llm_model}  Run: {run_file.name}")
    if pairs:
        print(f"{'':<18} {'solo giudice':>14} {'+ citazioni':>14}")
        raw, final = compare(raw_pairs), compare(pairs)
        for name in final:
            before = "{}/{}".format(*raw[name])
            after = "{}/{}".format(*final[name])
            print(f"{name:<18} {before:>14} {after:>14}")
        counts = confusion(pairs)
        print("\nGiudice + controllo delle citazioni. Righe: a mano. Colonne: giudice.")
        print(" " * 12 + "".join(f"{v:>12}" for v in VERDICTS))
        for m in VERDICTS:
            print(f"{m:<12}" + "".join(f"{counts[(m, j)]:>12}" for j in VERDICTS))
    print(f"→ {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Giudica la fedeltà delle risposte di una run RAG.")
    parser.add_argument("run_file", type=Path, help="es. data/runs/rag_week3-base_qwen2.5_7b.jsonl")
    parser.add_argument("--labels", type=Path, help="es. evals/faithfulness_labels.jsonl")
    parser.add_argument("--limit", type=int, help="giudica solo le prime N risposte")
    parser.add_argument("--only", nargs="+", metavar="ID", help="giudica solo queste risposte")
    parser.add_argument("--tag", help="suffisso del file di output, es. reasoning")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        main(args.run_file, args.labels, args.limit, args.only, args.tag, args.force)
    )