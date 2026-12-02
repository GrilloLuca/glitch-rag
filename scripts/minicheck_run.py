import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.config import get_settings
from app.judge import (
    VERDICTS,
    Claim,
    Judgement,
    compare,
    confusion,
    drop_citation_markers,
    minicheck_claim,
    minicheck_document,
    split_claims,
    strip_citations,
    translate_claim,
    verdict_from,
)
from app.llm import LLMClient, LLMError
from app.rag import AskResponse
from scripts.judge_run import load_labels

RUNS_DIR = Path("data/runs")


def client_for(model: str) -> LLMClient:
    settings = get_settings().model_copy(update={"llm_model": model, "llm_reasoning_effort": None})
    return LLMClient(settings)


def tag(model: str) -> str:
    return model.replace(":", "_")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def claims_from_judge(judge_file: Path) -> dict[str, list[Claim]]:
    claims = {}
    for r in read_jsonl(judge_file):
        if "judgement" in r:
            judgement = drop_citation_markers(Judgement.model_validate(r["judgement"]))
            claims[r["id"]] = [
                Claim(strip_citations(c.claim), c.about_missing_info) for c in judgement.claims
            ]
    return claims


async def main(
    run_file: Path,
    claims_file: Path | None,
    baseline_file: Path | None,
    labels_file: Path | None,
    model: str,
    translator_model: str | None,
    force: bool,
) -> None:
    source = "" if claims_file else "__sentences"
    suffix = f"__en-{tag(translator_model)}" if translator_model else ""
    dst = RUNS_DIR / f"minicheck_{run_file.stem}{source}__{tag(model)}{suffix}.jsonl"
    if dst.exists() and not force:
        sys.exit(f"{dst} already exists: use --force to overwrite it.")

    labels = load_labels(labels_file, run_file) if labels_file else {}
    responses = {
        r["id"]: AskResponse.model_validate(r["response"])
        for r in read_jsonl(run_file)
        if "response" in r
    }
    if claims_file:
        claims = claims_from_judge(claims_file)
    else:
        claims = {qid: split_claims(response.answer) for qid, response in responses.items()}
    baseline_file = baseline_file or claims_file
    baseline = (
        {r["id"]: r["verdict"] for r in read_jsonl(baseline_file) if "verdict" in r}
        if baseline_file
        else {}
    )

    # Phase 1: every translation, then phase 2: every check.
    # Ollama loads each model once instead of switching between them at every claim.
    texts = {qid: [c.text for c in cs] for qid, cs in claims.items()}
    seconds = dict.fromkeys(claims, 0.0)
    failed: set[str] = set()
    if translator_model:
        translator = client_for(translator_model)
        try:
            for qid, cs in claims.items():
                started = time.perf_counter()
                try:
                    texts[qid] = [
                        c.text if c.about_missing_info else await translate_claim(translator, c.text)
                        for c in cs
                    ]
                except LLMError as e:
                    print(f"[{qid}] TRANSLATION ERROR: {e}")
                    failed.add(qid)
                seconds[qid] += time.perf_counter() - started
                print(f"[{qid:<20}] translated in {seconds[qid]:6.1f}s")
        finally:
            await translator.close()
        print()

    checker = client_for(model)
    pairs = []
    baseline_pairs = []
    try:
        with dst.open("w", encoding="utf-8") as out:
            for qid, cs in claims.items():
                if qid in failed:
                    continue
                document = minicheck_document(responses[qid])
                started = time.perf_counter()
                try:
                    verdicts = [
                        "supported"
                        if c.about_missing_info or await minicheck_claim(checker, document, text)
                        else "unsupported"
                        for c, text in zip(cs, texts[qid])
                    ]
                except LLMError as e:
                    print(f"[{qid}] ERROR: {e}")
                    continue
                seconds[qid] += time.perf_counter() - started
                verdict = verdict_from(verdicts)
                manual = labels.get(qid)
                out.write(
                    json.dumps(
                        {
                            "id": qid,
                            "seconds": round(seconds[qid], 1),
                            "verdict": verdict,
                            "baseline_verdict": baseline.get(qid),
                            "manual": manual,
                            "claims": [
                                {
                                    "claim": c.text,
                                    "about_missing_info": c.about_missing_info,
                                    "checked_text": text,
                                    "verdict": v,
                                }
                                for c, text, v in zip(cs, texts[qid], verdicts)
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if manual is None:
                    mark = ""
                else:
                    pairs.append((manual, verdict))
                    if qid in baseline:
                        baseline_pairs.append((manual, baseline[qid]))
                    mark = "same" if manual == verdict else f"DIFFERENT (by hand: {manual})"
                print(f"[{qid:<20}] {seconds[qid]:6.1f}s  {verdict:<10}  {mark}")
                for text, v in zip(texts[qid], verdicts):
                    if v != "supported":
                        print(f"      {v}: {text[:100]}")
    finally:
        await checker.close()

    how = f", translated by {translator_model}" if translator_model else ""
    origin = claims_file.name if claims_file else "sentences split in code"
    print(f"\nVerifica: {model}  Affermazioni: {origin}{how}")
    if pairs:
        after = compare(pairs)
        if baseline_pairs:
            before = compare(baseline_pairs)
            print(f"Compared with: {baseline_file.name}")
            print(f"{'':<18} {'before':>14} {model:>20}")
            for name in after:
                print(
                    f"{name:<18} {'{}/{}'.format(*before[name]):>14} "
                    f"{'{}/{}'.format(*after[name]):>20}"
                )
        else:
            for name in after:
                print(f"{name:<18} {'{}/{}'.format(*after[name]):>20}")
        counts = confusion(pairs)
        print(f"\n{model}. Rows: by hand. Columns: checker.")
        print(" " * 12 + "".join(f"{v:>12}" for v in VERDICTS))
        for m in VERDICTS:
            print(f"{m:<12}" + "".join(f"{counts[(m, j)]:>12}" for j in VERDICTS))
    print(f"→ {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check with MiniCheck the claims of every answer of a run."
    )
    parser.add_argument("run_file", type=Path, help="es. data/runs/rag_week3-base_qwen2.5_7b.jsonl")
    parser.add_argument(
        "--claims-from",
        type=Path,
        help="use the claims extracted by the judge (judge_*.jsonl file); "
        "without it, the answer is split into sentences in code",
    )
    parser.add_argument(
        "--baseline", type=Path, help="run da confrontare (judge_*.jsonl o minicheck_*.jsonl)"
    )
    parser.add_argument("--labels", type=Path, help="es. evals/faithfulness_labels.jsonl")
    parser.add_argument("--model", default="bespoke-minicheck")
    parser.add_argument(
        "--translate-with", help="translate the claims into English before checking them"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        main(
            args.run_file,
            args.claims_from,
            args.baseline,
            args.labels,
            args.model,
            args.translate_with,
            args.force,
        )
    )
