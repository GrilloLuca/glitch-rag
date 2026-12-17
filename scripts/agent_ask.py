"""Asks the agent one question from the command line and shows which tools it used.

    uv run python -m scripts.agent_ask "Qual è l'effetto più apprezzato?"
    uv run python -m scripts.agent_ask --trace "Che bug ha l'effetto più apprezzato?"

--trace prints each step: tool calls, the query actually searched, forced searches.
"""

import asyncio
import sys

from app.agent import AgentDeps, build_agent_graph, format_trace, run_agent
from app.agent_model import make_chat_model
from app.config import get_settings
from app.effect_report import load_report
from app.llm import LLMClient, translate_errors
from app.main import load_index


async def main(question: str, trace: bool = False) -> None:
    settings = get_settings()
    search = load_index(settings.index_dir, settings.embedding_model)
    if search is None:
        sys.exit(f"No review index in {settings.index_dir}")
    docs_search = load_index(settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl")
    report = load_report(settings)

    llm = LLMClient(settings)
    chat = make_chat_model(settings)
    try:
        deps = AgentDeps(llm=llm, search=search, docs_search=docs_search, effects_report=report)
        graph = build_agent_graph(chat, deps, settings.app_description)
        with translate_errors():
            messages: list = []
            result = await run_agent(graph, question, settings.llm_model, trace=messages)
    finally:
        await llm.close()
        await chat.close()

    if trace:
        # The last message is the answer, printed below once its tool-name citations are removed.
        print(format_trace(messages[:-1]) + "\n")
    print(result.answer)
    print(f"\ntools: {', '.join(result.tools_used) or 'none'}")
    print(f"citations: {len(result.citations)} verified, invalid: {result.invalid_citation_ids or 'none'}")


if __name__ == "__main__":
    args = sys.argv[1:]
    trace = "--trace" in args
    args = [arg for arg in args if arg != "--trace"]
    if len(args) != 1:
        sys.exit(__doc__)
    asyncio.run(main(args[0], trace))
