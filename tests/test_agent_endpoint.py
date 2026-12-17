from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings, get_settings
from app.main import (
    app,
    get_chat_model,
    get_docs_search,
    get_effects_report,
    get_search,
)
from app.rate_limit import RateLimiter
from tests.test_agent import FakeChatModel, call
from tests.test_rag import DOCS, REVIEWS, FakeSearch

client = TestClient(app)
REPORT = {"effects": [{"effect": "ANAGLYPH", "mentions": 92}]}


def use_agent(replies, settings=None):
    model = FakeChatModel(replies)
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_search] = lambda: FakeSearch(REVIEWS)
    app.dependency_overrides[get_docs_search] = lambda: FakeSearch(DOCS)
    app.dependency_overrides[get_effects_report] = lambda: REPORT
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    return model


def test_agent_answers_with_the_tools_it_used(fake_llm):
    use_agent([AIMessage("", tool_calls=[call("effects_report")]), AIMessage("ANAGLYPH: 60% positive.")])

    response = client.post("/agent", json={"question": "  Qual è l'effetto più apprezzato?  "})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "ANAGLYPH: 60% positive."
    assert body["tools_used"] == ["effects_report"]
    assert body["citations"] == [] and body["invalid_citation_ids"] == []


def test_agent_rejects_a_too_short_question(fake_llm):
    use_agent([])

    assert client.post("/agent", json={"question": "ok"}).status_code == 422


def test_agent_and_ask_share_the_public_limits(fake_llm):
    settings = Settings(llm_api_key="x", public_mode=True, ask_limit_per_minute=2, _env_file=None)
    use_agent([AIMessage("", tool_calls=[call("effects_report")]), AIMessage("Risposta.")], settings)
    app.state.rate_limiter = RateLimiter(2, 50, 500)
    headers = {"X-Forwarded-For": "1.1.1.1"}
    try:
        assert client.post("/ask", json={"question": "Si blocca?"}, headers=headers).status_code == 200
        assert client.post("/agent", json={"question": "Si blocca?"}, headers=headers).status_code == 200
        assert client.post("/agent", json={"question": "Si blocca?"}, headers=headers).status_code == 429
    finally:
        del app.state.rate_limiter
