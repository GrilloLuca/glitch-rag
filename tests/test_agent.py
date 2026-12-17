import asyncio
import json

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from app.agent import (
    MAX_TOOL_ROUNDS,
    TOOLS,
    AgentDeps,
    build_agent_graph,
    format_trace,
    run_agent,
)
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
    calls = [
        call("effects_report", call_id="a"),
        call("delete_everything", call_id="b"),
        call("search_sources", {"query": "vhs"}, "c"),  # the first search uses the question
        call("search_sources", {"query": "x"}, "d"),
    ]
    _, model = ask([AIMessage("", tool_calls=calls), AIMessage("Non ho i dati.")], report=None)

    contents = {m.tool_call_id: m.content for m in model.calls[1][1] if isinstance(m, ToolMessage)}
    assert contents["a"] == "Errore: i dati sugli effetti non sono disponibili."
    assert contents["b"] == "Errore: lo strumento 'delete_everything' non esiste."
    assert contents["c"].startswith("<documentation>")
    assert contents["d"] == "Errore: query mancante o troppo corta."


def test_system_prompt_comes_first_with_the_app_description():
    _, model = ask([AIMessage("", tool_calls=[call("effects_report")]), AIMessage("Risposta.")])

    first = model.calls[0][1][0]
    assert isinstance(first, SystemMessage)
    assert "Glitch!, un'app di prova" in first.content
    assert "effects_report" in first.content and "search_sources" in first.content


def test_agent_prompt_keeps_the_rag_faithfulness_rules():
    from app.rag import RAG_RULES

    _, model = ask([AIMessage("", tool_calls=[call("effects_report")]), AIMessage("Risposta.")])

    assert RAG_RULES in model.calls[0][1][0].content


class RecordingLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []

    async def embed_queries(self, queries):
        self.queries += queries
        return await super().embed_queries(queries)


def test_the_first_search_uses_the_question_verbatim_then_the_model_query():
    llm = RecordingLLM()
    model = FakeChatModel(
        [
            AIMessage("", tool_calls=[call("search_sources", {"query": "freeze saving"}, "a")]),
            AIMessage("", tool_calls=[call("search_sources", {"query": "crash export video"}, "b")]),
            AIMessage("Risposta."),
        ]
    )
    deps = AgentDeps(llm=llm, search=FakeSearch(REVIEWS), docs_search=None, effects_report=None)
    graph = build_agent_graph(model, deps, "app")

    asyncio.run(run_agent(graph, "L'app si blocca quando salvo un video?", "fake"))

    assert llm.queries == ["L'app si blocca quando salvo un video?", "crash export video"]


def test_two_searches_in_the_first_turn_use_the_question_once():
    llm = RecordingLLM()
    model = FakeChatModel(
        [
            AIMessage("", tool_calls=[call("search_sources", {"query": "vhs"}, "a"), call("search_sources", {"query": "ghost"}, "b")]),
            AIMessage("Risposta."),
        ]
    )
    deps = AgentDeps(llm=llm, search=FakeSearch(REVIEWS), docs_search=None, effects_report=None)

    asyncio.run(run_agent(build_agent_graph(model, deps, "app"), "VHS o Ghost?", "fake"))

    assert llm.queries == ["VHS o Ghost?", "ghost"]


def test_tool_names_written_as_citations_are_removed():
    answer, _ = ask(
        [AIMessage("", tool_calls=[call("effects_report")]), AIMessage("VHS: 39% positive [effects_report].")]
    )

    assert answer.answer == "VHS: 39% positive."


def test_an_answer_without_tools_in_the_first_round_becomes_a_search():
    llm = RecordingLLM()
    model = FakeChatModel([AIMessage("Le fonti non ne parlano."), AIMessage("Alcuni utenti segnalano blocchi [aaaaaaaaaaaa].")])
    deps = AgentDeps(llm=llm, search=FakeSearch(REVIEWS), docs_search=FakeSearch(DOCS), effects_report=REPORT)

    answer = asyncio.run(run_agent(build_agent_graph(model, deps, "app"), "L'app si blocca quando salvo?", "fake"))

    assert answer.tools_used == ["search_sources"]
    assert llm.queries == ["L'app si blocca quando salvo?"]
    assert [c.id for c in answer.citations] == ["aaaaaaaaaaaa"]
    # The discarded answer never reaches the model again; the search results do.
    second_call = model.calls[1][1]
    assert all(m.content != "Le fonti non ne parlano." for m in second_call)
    assert isinstance(second_call[-1], ToolMessage)


def test_after_another_tool_the_first_search_uses_the_model_query():
    llm = RecordingLLM()
    model = FakeChatModel(
        [
            AIMessage("", tool_calls=[call("effects_report", call_id="a")]),
            AIMessage("", tool_calls=[call("search_sources", {"query": "bug ANAGLYPH"}, "b")]),
            AIMessage("Risposta."),
        ]
    )
    deps = AgentDeps(llm=llm, search=FakeSearch(REVIEWS), docs_search=None, effects_report=REPORT)

    asyncio.run(run_agent(build_agent_graph(model, deps, "app"), "Che bug ha l'effetto più apprezzato?", "fake"))

    assert llm.queries == ["bug ANAGLYPH"]


def test_the_trace_shows_each_step_and_the_query_actually_searched():
    model = FakeChatModel(
        [
            AIMessage("Non lo so."),
            AIMessage("", tool_calls=[call("effects_report", call_id="b")]),
            AIMessage("Risposta finale."),
        ]
    )
    deps = AgentDeps(llm=FakeLLM(), search=FakeSearch(REVIEWS), docs_search=None, effects_report=REPORT)
    messages = []

    asyncio.run(run_agent(build_agent_graph(model, deps, "app"), "VHS è buono?", "fake", trace=messages))
    trace = format_trace(messages)

    assert "forced" in trace and "Non lo so." in trace
    assert "search_sources" in trace and "query: 'VHS è buono?'" in trace
    assert "effects_report" in trace
    assert trace.rstrip().endswith("Risposta finale.")
