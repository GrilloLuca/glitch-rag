from collections.abc import AsyncIterator
from contextlib import contextmanager

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.config import Settings

CHAT_SYSTEM_PROMPT = (
    "Sei l'assistente di {app}. "
    "Rispondi in modo conciso, nella lingua dell'utente. "
    "Se non conosci la risposta, dillo chiaramente."
)


class LLMError(Exception):
    """Generic error from the LLM provider."""


class LLMUnavailableError(LLMError):
    """The provider cannot be reached."""


class LLMTimeoutError(LLMError):
    """The provider did not answer in time."""


class LLMInvalidOutputError(LLMError):
    """The model answered in an invalid format."""


@contextmanager
def translate_errors():
    try:
        yield
    except APITimeoutError as e:
        raise LLMTimeoutError("The model did not answer in time") from e
    except APIConnectionError as e:
        raise LLMUnavailableError("Cannot reach the model") from e
    except APIStatusError as e:
        raise LLMError(f"Provider error: HTTP {e.status_code}") from e


def text_messages(system_prompt: str, user_content: str) -> list[dict]:
    """Without a system prompt no "system" message is sent: the model keeps its own."""
    messages = [{"role": "user", "content": user_content}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._model = settings.llm_model
        self._extra_body = (
            {"reasoning_effort": settings.llm_reasoning_effort}
            if settings.llm_reasoning_effort
            else None
        )
        self._client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
        )
        if settings.embedding_base_url is None:
            self._embedding_client = self._client
        else:
            key = settings.embedding_api_key or settings.llm_api_key
            self._embedding_client = AsyncOpenAI(
                base_url=settings.embedding_base_url,
                api_key=key.get_secret_value(),
                timeout=settings.llm_timeout_seconds,
                max_retries=1,
            )
        self._embedding_model = settings.embedding_model
        self._app_description = settings.app_description
        self._chat_system_prompt = CHAT_SYSTEM_PROMPT.format(
            app=settings.app_description
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def app_description(self) -> str:
        return self._app_description

    async def _complete(self, messages: list[dict], **kwargs) -> str:
        with translate_errors():
            response = await self._client.chat.completions.create(
                model=self._model, messages=messages, extra_body=self._extra_body, **kwargs
            )
        return response.choices[0].message.content or ""

    async def complete_json(
        self, system_prompt: str, user_content: str, schema_name: str, schema: dict
    ) -> str:
        return await self._complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        )

    async def chat(self, message: str) -> str:
        return await self._complete(self._chat_messages(message), temperature=0.3)

    def _chat_messages(self, message: str) -> list[dict]:
        return [
            {"role": "system", "content": self._chat_system_prompt},
            {"role": "user", "content": message},
        ]

    async def chat_stream(self, message: str) -> AsyncIterator[str]:
        with translate_errors():
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=self._chat_messages(message),
                extra_body=self._extra_body,
                temperature=0.3,
                stream=True,
            )
            try:
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            finally:
                await stream.close()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        with translate_errors():
            response = await self._embedding_client.embeddings.create(
                model=self._embedding_model, input=texts
            )
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]

    async def close(self) -> None:
        await self._client.close()
        if self._embedding_client is not self._client:
            await self._embedding_client.close()

    async def complete_text(
        self, system_prompt: str, user_content: str, temperature: float = 0.2
    ) -> str:
        return await self._complete(
            text_messages(system_prompt, user_content), temperature=temperature
        )
