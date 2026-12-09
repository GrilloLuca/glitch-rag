"""Asks the agent one question from the command line and shows which tools it used.

    uv run python -m scripts.agent_ask "Qual è l'effetto più apprezzato?"
"""

import asyncio
import sys

from app.agent import AgentDeps, build_agent_graph, run_agent
from app.agent_model import make_chat_model
from app.config import get_settings
from app.effect_report import effects_report, load_opinions
from app.effects import load_effects
from app.llm import LLMClient, translate_errors
from app.main import load_index


async def main(question: str) -> None:
    settings = get_settings()
    search = load_index(settings.index_dir, settings.embedding_model)
    if search is None:
        sys.exit(f"No review index in {settings.index_dir}")
    docs_search = load_index(settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl")
    report = None
    if settings.effect_mentions_file.exists():
        report = effects_report(load_opinions(settings.effect_mentions_file), load_effects(settings.effects_file))

    llm = LLMClient(settings)
    chat = make_chat_model(settings)
    try:
        deps = AgentDeps(llm=llm, search=search, docs_search=docs_search, effects_report=report)
        graph = build_agent_graph(chat, deps, settings.app_description)
        with translate_errors():
            result = await run_agent(graph, question, settings.llm_model)
    finally:
        await llm.close()
        await chat.close()

    print(result.answer)
    print(f"\ntools: {', '.join(result.tools_used) or 'none'}")
    print(f"citations: {len(result.citations)} verified, invalid: {result.invalid_citation_ids or 'none'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1]))
