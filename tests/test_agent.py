import asyncio
import json

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from app.agent import MAX_TOOL_ROUNDS, TOOLS, AgentDeps, build_agent_graph, run_agent
from tests.conftest import FakeLLM
from tests.test_rag import DOCS, REVIEWS, FakeSearch

REPORT = {"min_mentions": 10, "effects": [{"effect": "VHS", "mentions": 104, "positive": 41}]}


class FakeChatModel:
    """Replies from a script; records every call and whether tools were bound."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[bool, list]] = []

    def bind_tools(self, tools):
        assert tools == TOOLS
        return _Bound(self)

    async def ainvoke(self, messages):
        self.calls.append((False, messages))
        return self.replies.pop(0)


class _Bound:
    def __init__(self, model: FakeChatModel) -> None:
        self.model = model

    async def ainvoke(self, messages):
        self.model.calls.append((True, messages))
        return self.model.replies.pop(0)


def call(name, args=None, call_id="c1"):
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


def ask(replies, question="Qual è l'effetto più apprezzato?", report=REPORT):
    model = FakeChatModel(replies)
    deps = AgentDeps(llm=FakeLLM(), search=FakeSearch(REVIEWS), docs_search=FakeSearch(DOCS), effects_report=report)
    graph = build_agent_graph(model, deps, "Glitch!, un'app di prova")
    return asyncio.run(run_agent(graph, question, "fake-model")), model


def test_aggregate_question_uses_the_effects_report():
    answer, model = ask([AIMessage("", tool_calls=[call("effects_report")]), AIMessage("VHS: 41 positive su 104.")])

    assert answer.tools_used == ["effects_report"]
    assert answer.answer == "VHS: 41 positive su 104."
    assert answer.citations == [] and answer.retrieved_ids == []
    tool_message = model.calls[1][1][-1]
    assert isinstance(tool_message, ToolMessage) and tool_message.tool_call_id == "c1"
    assert json.loads(tool_message.content) == REPORT


def test_point_question_cites_the_sources_it_searched():
    answer, model = ask(
        [
            AIMessage("", tool_calls=[call("search_sources", {"query": "si blocca quando salvo"})]),
            AIMessage("Alcuni utenti segnalano blocchi [aaaaaaaaaaaa] e citano altro [ffffffffffff]."),
        ],
        question="L'app si blocca quando salvo?",
    )

    assert answer.tools_used == ["search_sources"]
    assert [c.id for c in answer.citations] == ["aaaaaaaaaaaa"]
    assert answer.invalid_citation_ids == ["ffffffffffff"]
    assert set(answer.retrieved_ids) == {"dddddddddddd", "aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert '<review id="aaaaaaaaaaaa"' in model.calls[1][1][-1].content


def test_both_tools_in_one_turn_answer_each_call():
    _, model = ask(
        [
            AIMessage("", tool_calls=[call("effects_report", call_id="a"), call("search_sources", {"query": "VHS"}, "b")]),
            AIMessage("Risposta."),
        ]
    )

    tool_messages = [m for m in model.calls[1][1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["a", "b"]


def test_the_model_must_answer_once_tool_rounds_run_out():
    looping = [AIMessage("", tool_calls=[call("effects_report", call_id=f"c{i}")]) for i in range(MAX_TOOL_ROUNDS)]

    answer, model = ask([*looping, AIMessage("Risposta finale.")])

    assert answer.answer == "Risposta finale."
    assert answer.tools_used == ["effects_report"] * MAX_TOOL_ROUNDS
    assert [with_tools for with_tools, _ in model.calls] == [True] * MAX_TOOL_ROUNDS + [False]


def test_tool_errors_go_back_to_the_model_as_text():
    _, model = ask(
        [
            AIMessage("", tool_calls=[call("effects_report", call_id="a"), call("delete_everything", call_id="b"), call("search_sources", {"query": "x"}, "c")]),
            AIMessage("Non ho i dati."),
        ],
        report=None,
    )

    contents = [m.content for m in model.calls[1][1] if isinstance(m, ToolMessage)]
    assert contents == [
        "Errore: i dati sugli effetti non sono disponibili.",
        "Errore: lo strumento 'delete_everything' non esiste.",
        "Errore: query mancante o troppo corta.",
    ]


def test_system_prompt_comes_first_with_the_app_description():
    _, model = ask([AIMessage("Risposta diretta.")])

    first = model.calls[0][1][0]
    assert isinstance(first, SystemMessage)
    assert "Glitch!, un'app di prova" in first.content
    assert "effects_report" in first.content and "search_sources" in first.content


def test_agent_prompt_keeps_the_rag_faithfulness_rules():
    from app.rag import RAG_RULES

    _, model = ask([AIMessage("Risposta diretta.")])

    assert RAG_RULES in model.calls[0][1][0].content
