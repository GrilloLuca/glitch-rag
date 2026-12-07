import asyncio

import pytest

from app.llm import LLMRateLimitError
from scripts import build_index


class FlakyLLM:
    """Rate-limited on the first calls, then answers."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    async def embed_documents(self, texts):
        self.calls += 1
        if self.calls <= self.failures:
            raise LLMRateLimitError("429")
        return [[1.0] for _ in texts]


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    async def instant(seconds):
        return None

    monkeypatch.setattr(build_index.asyncio, "sleep", instant)


def test_rate_limited_batch_is_resent():
    llm = FlakyLLM(failures=2)
    assert asyncio.run(build_index.embed_with_retry(llm, ["a", "b"])) == [[1.0], [1.0]]
    assert llm.calls == 3


def test_rate_limit_gives_up_after_the_last_attempt():
    llm = FlakyLLM(failures=build_index.RATE_LIMIT_ATTEMPTS)
    with pytest.raises(LLMRateLimitError):
        asyncio.run(build_index.embed_with_retry(llm, ["a"]))
