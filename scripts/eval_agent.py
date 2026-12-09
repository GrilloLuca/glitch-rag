"""Runs the agent on the evaluation questions: tool choice, facts and citations.

Same scoring as scripts/eval_rag.py, plus whether the agent called the tools each
question needs (tools_required / tools_forbidden in the questions file). Point
questions and aggregate questions are summarized apart, so the point questions can be
compared with an /ask run on the same 23.

    uv run python -m scripts.eval_agent evals/rag_questions.jsonl week5-agent
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

from app.agent import AgentDeps, build_agent_graph, run_agent
from app.agent_model import make_chat_model
from app.config import get_settings
from app.effect_report import load_report
from app.llm import LLMClient, LLMError, translate_errors
from app.main import load_index
from app.rag_eval import RagQuestion, RagScore, score_answer, summarize, tool_choice_ok

RUNS_DIR = Path("data/runs")


def load_questions(path: Path) -> list[RagQuestion]:
    with path.open(encoding="utf-8") as file:
        return [RagQuestion.model_validate_json(line) for line in file if line.strip()]


def print_summary(title: str, records: list[dict]) -> None:
    if not records:
        return
    scores = [RagScore.model_validate(r["score"]) for r in records]
    choices = [r["tool_choice_ok"] for r in records if r["tool_choice_ok"] is not None]
    print(f"\n{title} ({len(records)} questions)")
    print(f"{'tool choice ok':<24} {sum(choices)}/{len(choices)}")
    for name, (ok, total) in summarize(scores).items():
        share = f"({ok / total:.0%})" if total else ""
        print(f"{name:<24} {ok}/{total} {share}")
    print(f"{'invented citations':<24} {sum(s.invalid_citations for s in scores)}")
    calls = Counter(tool for r in records for tool in r["response"]["tools_used"])
    print(f"{'tool calls':<24} {dict(calls)}")
    print(f"{'avg seconds/question':<24} {sum(r['seconds'] for r in records) / len(records):.1f}")


async def main(questions_file: Path, run_name: str, force: bool) -> None:
    settings = get_settings()
    dst = RUNS_DIR / f"agent_{run_name}_{settings.llm_model.replace(':', '_')}.jsonl"
    if dst.exists() and not force:
        sys.exit(f"{dst} already exists: choose another name or use --force.")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    search = load_index(settings.index_dir, settings.embedding_model)
    if search is None:
        sys.exit(f"No review index in {settings.index_dir}")
    docs_search = load_index(settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl")
    report = load_report(settings)
    if report is None:
        print("Warning: no effect data, effects_report will answer with an error")

    llm = LLMClient(settings)
    chat = make_chat_model(settings)
    graph = build_agent_graph(
        chat, AgentDeps(llm=llm, search=search, docs_search=docs_search, effects_report=report), settings.app_description
    )
    records: list[dict] = []
    errors = 0
    try:
        with dst.open("w", encoding="utf-8") as out:  # one line per question, as it finishes
            for q in load_questions(questions_file):
                started = time.perf_counter()
                try:
                    with translate_errors():
                        answer = await run_agent(graph, q.question, settings.llm_model)
                except LLMError as e:
                    errors += 1
                    out.write(json.dumps({"id": q.id, "error": str(e)}) + "\n")
                    print(f"[{q.id}] ERROR: {e}")
                    continue
                record = {
                    "id": q.id,
                    "category": q.category,
                    "question": q.question,
                    "seconds": round(time.perf_counter() - started, 1),
                    "tool_choice_ok": tool_choice_ok(q, answer.tools_used),
                    "score": score_answer(q, answer).model_dump(),
                    "response": answer.model_dump(),
                }
                records.append(record)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                score = record["score"]
                flag = {True: "ok", False: "WRONG", None: "-"}[record["tool_choice_ok"]]
                print(
                    f"[{q.id:<18}] {record['seconds']:5.1f}s  tools {flag:<5} {','.join(answer.tools_used) or 'none':<30}"
                    f" facts {score['facts_found']}/{score['facts_total']}  citations {len(answer.citations)}"
                )
    finally:
        await llm.close()
        await chat.close()

    print(f"\nRun: {run_name}  Model: {settings.llm_model}  Errors: {errors}")
    print_summary("Point questions", [r for r in records if r["category"] != "aggregate"])
    print_summary("Aggregate questions", [r for r in records if r["category"] == "aggregate"])
    print(f"→ {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", type=Path, help="e.g. evals/rag_questions.jsonl")
    parser.add_argument("run_name", help="e.g. week5-agent")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.questions, args.run_name, args.force))
