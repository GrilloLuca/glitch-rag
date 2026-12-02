import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.config import get_settings
from app.index_meta import IndexMismatchError
from app.main import app
from app.qdrant_index import QdrantIndex
from app.search import NumpyIndex
from tests.test_index_meta import make_index
from tests.test_qdrant_index import make_client


@pytest.fixture
def index_dirs(tmp_path, monkeypatch):
    """Real app startup (lifespan) on temporary indexes; the LLM is never called."""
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


@pytest.fixture
def qdrant_backend(index_dirs, monkeypatch):
    """SEARCH_BACKEND=qdrant, with an in-memory Qdrant instead of the server."""
    monkeypatch.setenv("SEARCH_BACKEND", "qdrant")
    get_settings.cache_clear()

    def use(**client_options):
        async def fake_open_qdrant(settings):
            return await make_client(**client_options)

        monkeypatch.setattr(main_module, "open_qdrant", fake_open_qdrant)

    return use


def test_startup_with_qdrant_backend_uses_qdrant(qdrant_backend):
    qdrant_backend(collections=("reviews-bge-m3", "docs-bge-m3"))
    with TestClient(app):
        assert isinstance(app.state.search, QdrantIndex)
        assert app.state.docs_search.collection == "docs-bge-m3"


def test_startup_with_qdrant_backend_refuses_missing_collection(qdrant_backend):
    qdrant_backend(collections=("reviews-bge-m3",))
    with pytest.raises(IndexMismatchError, match="docs-bge-m3"), TestClient(app):
        pass
