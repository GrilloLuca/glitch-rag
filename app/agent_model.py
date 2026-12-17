"""The chat model the agent graph calls, on the openai SDK.

langchain-openai rebuilds tool calls from their name, arguments and id, and drops any
other field. Gemini 3 puts a thought signature in tool_calls[n].extra_content and
rejects the next request if it does not come back ("Function call is missing a
thought_signature"). This adapter keeps each tool call exactly as the provider sent it
and returns it unchanged, so the same code works with Gemini, OpenAI and Ollama.
"""

import json
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from openai import AsyncOpenAI

from app.config import Settings

RAW_TOOL_CALLS = "raw_tool_calls"

# Gemini 3 checks the thought signature of every function call it reads back. A call
# written by code has none; Google documents this value as the way to skip the check.
# Ollama ignores the field.
GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"


def to_openai(message: AnyMessage) -> dict:
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, ToolMessage):
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if isinstance(message, AIMessage):
        out: dict[str, Any] = {"role": "assistant", "content": message.content or None}
        raw = message.additional_kwargs.get(RAW_TOOL_CALLS)
        if raw:
            out["tool_calls"] = raw  # as the provider sent them, extras included
        elif message.tool_calls:
            out["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
                }
                for call in message.tool_calls
            ]
        return out
    raise TypeError(f"Unsupported message type: {type(message).__name__}")


def from_openai(message: Any) -> AIMessage:
    """An AIMessage with parsed tool calls, keeping the raw ones for the next request."""
    raw_calls = [call.model_dump(exclude_none=True) for call in message.tool_calls or []]
    tool_calls = []
    for i, raw in enumerate(raw_calls):
        raw.setdefault("id", f"call_{i}")  # a tool message must answer a known id
        try:
            args = json.loads(raw["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}  # the tool then reports a missing argument to the model
        tool_calls.append({"name": raw["function"]["name"], "args": args, "id": raw["id"], "type": "tool_call"})
    return AIMessage(
        content=message.content or "",
        tool_calls=tool_calls,
        additional_kwargs={RAW_TOOL_CALLS: raw_calls} if raw_calls else {},
    )


def injected_tool_call(name: str, args: dict, call_id: str, **metadata: Any) -> AIMessage:
    """A tool call made by code instead of the model, in the shape from_openai returns."""
    raw = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
        "extra_content": {"google": {"thought_signature": GEMINI_SKIP_SIGNATURE}},
    }
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
        additional_kwargs={RAW_TOOL_CALLS: [raw]},
        response_metadata=metadata,
    )


class OpenAIChatModel:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        extra_body: dict | None = None,
        tools: list[dict] | None = None,
    ) -> None:
        self._client = client
        self.model = model
        self._extra_body = extra_body
        self._tools = tools

    def bind_tools(self, tools: list[dict]) -> "OpenAIChatModel":
        return OpenAIChatModel(self._client, self.model, self._extra_body, tools)

    async def ainvoke(self, messages: list[AnyMessage]) -> AIMessage:
        kwargs: dict[str, Any] = {}
        if self._tools:
            kwargs["tools"] = self._tools
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[to_openai(m) for m in messages],
            temperature=0,
            extra_body=self._extra_body,
            **kwargs,
        )
        return from_openai(response.choices[0].message)

    async def close(self) -> None:
        await self._client.close()


def make_chat_model(settings: Settings) -> OpenAIChatModel:
    """The same provider, model and reasoning effort as LLMClient."""
    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
    )
    extra_body = {"reasoning_effort": settings.llm_reasoning_effort} if settings.llm_reasoning_effort else None
    return OpenAIChatModel(client, settings.llm_model, extra_body)
