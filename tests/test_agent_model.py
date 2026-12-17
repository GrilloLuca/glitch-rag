import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
)
from openai.types.chat.chat_completion_message_function_tool_call import Function

from app.agent import AgentDeps, build_agent_graph, run_agent
from app.agent_model import OpenAIChatModel, from_openai, to_openai
from tests.conftest import FakeLLM
from tests.test_rag import DOCS, REVIEWS, FakeSearch

SIGNATURE = {"google": {"thought_signature": "c2lnbmF0dXJl"}}


def completion(content=None, tool_calls=None) -> ChatCompletion:
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }
    )


def gemini_call(name, arguments="{}", call_id="c1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
        "extra_content": SIGNATURE,
    }


class FakeOpenAI:
    """Stands in for AsyncOpenAI: scripted completions, every request recorded."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


def test_the_thought_signature_goes_back_with_the_tool_call():
    client = FakeOpenAI([completion(tool_calls=[gemini_call("effects_report")]), completion("VHS: 41 positive.")])
    model = OpenAIChatModel(client, "gemini-test", {"reasoning_effort": "low"})
    deps = AgentDeps(llm=FakeLLM(), search=FakeSearch(REVIEWS), docs_search=FakeSearch(DOCS), effects_report={"effects": []})

    answer = asyncio.run(run_agent(build_agent_graph(model, deps, "app"), "Effetto più apprezzato?", "gemini-test"))

    assert answer.answer == "VHS: 41 positive."
    second = client.requests[1]
    assistant = next(m for m in second["messages"] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["extra_content"] == SIGNATURE
    assert second["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": '{"effects": []}'}
    assert second["extra_body"] == {"reasoning_effort": "low"}
    assert [t["function"]["name"] for t in second["tools"]] == ["search_sources", "effects_report"]


def test_tools_are_sent_only_when_bound():
    client = FakeOpenAI([completion("a"), completion("b")])
    model = OpenAIChatModel(client, "m")

    asyncio.run(model.ainvoke([HumanMessage("q")]))
    asyncio.run(model.bind_tools([{"type": "function", "function": {"name": "t"}}]).ainvoke([HumanMessage("q")]))

    assert "tools" not in client.requests[0]
    assert client.requests[1]["tools"] == [{"type": "function", "function": {"name": "t"}}]


def test_from_openai_parses_arguments_and_fills_missing_ids():
    with_id = ChatCompletionMessageFunctionToolCall.model_validate(
        {"id": "a", "type": "function", "function": {"name": "search_sources", "arguments": '{"query": "vhs"}'}}
    )
    # Some providers omit the id; model_construct skips the validation that would reject it.
    without_id = ChatCompletionMessageFunctionToolCall.model_construct(
        type="function", function=Function(name="search_sources", arguments="not json")
    )
    message = ChatCompletionMessage.model_construct(role="assistant", content=None, tool_calls=[with_id, without_id])

    reply = from_openai(message)

    assert [(c["id"], c["args"]) for c in reply.tool_calls] == [("a", {"query": "vhs"}), ("call_1", {})]
    assert reply.additional_kwargs["raw_tool_calls"][1]["id"] == "call_1"


def test_to_openai_covers_every_message_in_the_loop():
    built_here = AIMessage("", tool_calls=[{"name": "t", "args": {"x": 1}, "id": "i", "type": "tool_call"}])

    assert to_openai(SystemMessage("s")) == {"role": "system", "content": "s"}
    assert to_openai(HumanMessage("h")) == {"role": "user", "content": "h"}
    assert to_openai(ToolMessage("r", tool_call_id="i")) == {"role": "tool", "tool_call_id": "i", "content": "r"}
    assert to_openai(built_here)["tool_calls"] == [
        {"id": "i", "type": "function", "function": {"name": "t", "arguments": '{"x": 1}'}}
    ]
    assert to_openai(AIMessage("done")) == {"role": "assistant", "content": "done"}


def test_an_injected_tool_call_carries_gemini_skip_signature():
    from app.agent_model import injected_tool_call, to_openai

    message = injected_tool_call("search_sources", {"query": "vhs"}, "forced_search")

    sent = to_openai(message)["tool_calls"][0]
    assert sent["id"] == "forced_search"
    assert sent["function"] == {"name": "search_sources", "arguments": '{"query": "vhs"}'}
    assert sent["extra_content"] == {"google": {"thought_signature": "skip_thought_signature_validator"}}
    assert message.tool_calls[0]["args"] == {"query": "vhs"}
