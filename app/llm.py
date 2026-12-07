from collections.abc import AsyncIterator
from contextlib import contextmanager

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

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


class LLMRateLimitError(LLMError):
    """The provider refused the request because of its rate limits; retry later."""


@contextmanager
def translate_errors():
    try:
        yield
    except APITimeoutError as e:
        raise LLMTimeoutError("The model did not answer in time") from e
    except APIConnectionError as e:
        raise LLMUnavailableError("Cannot reach the model") from e
    except RateLimitError as e:
        raise LLMRateLimitError("The provider's rate limit was exceeded") from e
    except APIStatusError as e:
        raise LLMError(f"Provider error: HTTP {e.status_code}") from e


def format_document(template: str | None, text: str, title: str | None = None) -> str:
    """Text to embed for a document. Without a template: the title, a blank line and the
    text, as the bge-m3 indexes were built; with one, "none" stands for a missing title."""
    if template is None:
        return f"{title}\n\n{text}" if title else text
    return template.format(title=title or "none", text=text)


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
        self._embedding_options = (
            {"dimensions": settings.embedding_dimensions}
            if settings.embedding_dimensions
            else {}
        )
        self._query_template = settings.embedding_query_template
        self._document_template = settings.embedding_document_template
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
                model=self._embedding_model, input=texts, **self._embedding_options
            )
        items = response.data
        # OpenAI fills index on every item; Gemini's compatible endpoint may leave it
        # empty and relies on the order of the response.
        if all(item.index is not None for item in items):
            items = sorted(items, key=lambda d: d.index)
        if len(items) != len(texts):
            raise LLMInvalidOutputError(
                f"{len(items)} embeddings returned for {len(texts)} texts"
            )
        return [item.embedding for item in items]

    async def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return await self.embed([self._query_template.format(text=q) for q in queries])

    async def embed_documents(
        self, texts: list[str], titles: list[str | None] | None = None
    ) -> list[list[float]]:
        titles = titles or [None] * len(texts)
        return await self.embed(
            [format_document(self._document_template, t, title) for t, title in zip(texts, titles)]
        )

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
