import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.index_meta import IndexMismatchError
from app.main import app
from app.search import NumpyIndex
from tests.test_index_meta import make_index


@pytest.fixture
def index_dirs(tmp_path, monkeypatch):
    """Avvio vero dell'app (lifespan) su indici temporanei; l'LLM non viene mai chiamato."""
    reviews, docs = tmp_path / "index", tmp_path / "index_docs"
    reviews.mkdir()
    docs.mkdir()
    monkeypatch.setenv("INDEX_DIR", str(reviews))
    monkeypatch.setenv("DOCS_INDEX_DIR", str(docs))
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    get_settings.cache_clear()
    yield reviews, docs
    get_settings.cache_clear()
    for name in ("search", "docs_search", "llm"):
        if hasattr(app.state, name):
            delattr(app.state, name)


def test_startup_loads_both_indexes(index_dirs):
    reviews, docs = index_dirs
    make_index(reviews)
    make_index(docs, records="chunks.jsonl")
    with TestClient(app):
        assert isinstance(app.state.search, NumpyIndex)
        assert isinstance(app.state.docs_search, NumpyIndex)


def test_startup_without_indexes_answers_503(index_dirs):
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "Si blocca?"})
    assert response.status_code == 503


def test_startup_refuses_index_of_another_model(index_dirs):
    reviews, _ = index_dirs
    make_index(reviews, meta_model="nomic-embed-text")
    with pytest.raises(IndexMismatchError, match="nomic-embed-text"), TestClient(app):
        pass
