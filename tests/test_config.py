import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.main import app

client = TestClient(app)


def test_missing_api_key_fails(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_negative_timeout_fails():
    with pytest.raises(ValidationError):
        Settings(llm_api_key="x", llm_timeout_seconds=-5, _env_file=None)


def test_info_does_not_expose_api_key():
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_api_key="super-secret-test-key", _env_file=None
    )
    try:
        response = client.get("/info")
        assert response.status_code == 200
        assert "super-secret-test-key" not in response.text
    finally:
        app.dependency_overrides.clear()


def test_log_level_verbose_rejected():
    with pytest.raises(ValidationError) as exc_info:
        Settings(llm_api_key="x", log_level="VERBOSE", _env_file=None)

    print("----------- LOG ERROR -----------")
    _errors = exc_info.value.errors()
    print(_errors)
    assert _errors[0]["loc"] == ("log_level",)


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR"])
def test_log_level_accepts_valid_values(level):
    settings = Settings(llm_api_key="x", log_level=level, _env_file=None)
    assert settings.log_level == level


def test_embeddings_use_the_chat_endpoint_by_default():
    from app.llm import LLMClient

    llm = LLMClient(Settings(llm_api_key="x", _env_file=None))
    assert llm._embedding_client is llm._client


def test_embeddings_can_use_another_endpoint_and_key():
    from app.llm import LLMClient

    settings = Settings(
        llm_api_key="gemini-key",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        embedding_base_url="http://localhost:11434/v1",
        embedding_api_key="ollama",
        _env_file=None,
    )
    llm = LLMClient(settings)
    assert llm._embedding_client.base_url.host == "localhost"
    assert llm._embedding_client.api_key == "ollama"
    assert llm._client.base_url.host == "generativelanguage.googleapis.com"


def test_document_text_without_template_matches_the_bge_m3_indexes():
    from app.llm import format_document

    assert format_document(None, "Save as MP4.", "FAQ > Export") == "FAQ > Export\n\nSave as MP4."
    assert format_document(None, "have to pay") == "have to pay"


def test_document_template_uses_none_for_a_missing_title():
    from app.llm import format_document

    template = "title: {title} | text: {text}"
    assert format_document(template, "have to pay") == "title: none | text: have to pay"
    assert format_document(template, "Save.", "FAQ") == "title: FAQ | text: Save."


def test_queries_get_the_query_template_and_dimensions_reach_the_api():
    import asyncio
    from types import SimpleNamespace

    from app.llm import LLMClient

    llm = LLMClient(
        Settings(
            llm_api_key="x",
            embedding_dimensions=1536,
            embedding_query_template="task: search result | query: {text}",
            _env_file=None,
        )
    )
    sent = {}

    async def fake_create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])])

    llm._embedding_client.embeddings.create = fake_create
    asyncio.run(llm.embed_queries(["Datamosh è gratuito?"]))
    assert sent["input"] == ["task: search result | query: Datamosh è gratuito?"]
    assert sent["dimensions"] == 1536


def test_empty_embedding_options_mean_unset(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BASE_URL", "")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "")
    settings = Settings(llm_api_key="x", _env_file=None)
    assert settings.embedding_base_url is None
    assert settings.embedding_dimensions is None


def _client_returning(items):
    import asyncio
    from types import SimpleNamespace

    from app.llm import LLMClient

    llm = LLMClient(Settings(llm_api_key="x", _env_file=None))

    async def fake_create(**kwargs):
        return SimpleNamespace(data=items)

    llm._embedding_client.embeddings.create = fake_create
    return llm, asyncio.run


def test_embeddings_without_index_keep_the_response_order():
    from types import SimpleNamespace

    llm, run = _client_returning(
        [SimpleNamespace(index=None, embedding=[1.0]), SimpleNamespace(index=None, embedding=[2.0])]
    )
    assert run(llm.embed(["a", "b"])) == [[1.0], [2.0]]


def test_embeddings_with_index_are_sorted():
    from types import SimpleNamespace

    llm, run = _client_returning(
        [SimpleNamespace(index=1, embedding=[2.0]), SimpleNamespace(index=0, embedding=[1.0])]
    )
    assert run(llm.embed(["a", "b"])) == [[1.0], [2.0]]


def test_missing_embeddings_are_an_error():
    from types import SimpleNamespace

    from app.llm import LLMInvalidOutputError

    llm, run = _client_returning([SimpleNamespace(index=None, embedding=[1.0])])
    with pytest.raises(LLMInvalidOutputError):
        run(llm.embed(["a", "b"]))
