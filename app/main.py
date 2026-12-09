import json
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient

from app.agent import AgentAnswer, AgentDeps, ChatModel, build_agent_graph, run_agent
from app.agent_model import make_chat_model
from app.analysis import ReviewAnalysis, analyze_review
from app.config import Settings, get_settings
from app.effect_report import load_report
from app.llm import (
    LLMClient,
    LLMError,
    LLMInvalidOutputError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
    translate_errors,
)
from app.qdrant_index import QdrantIndex, collection_name
from app.rag import AskRequest, AskResponse, answer_question
from app.rate_limit import RateLimiter, client_address
from app.search import NumpyIndex, SearchIndex, UnsupportedSearchModeError


def load_index(
    index_dir: Path, embedding_model: str, records: str = "reviews.jsonl"
) -> SearchIndex | None:
    """Missing index: None, and /ask answers 503. Inconsistent index: startup fails."""
    try:
        return NumpyIndex.load(index_dir, embedding_model, records=records)
    except FileNotFoundError:
        return None


async def open_qdrant(settings: Settings) -> AsyncQdrantClient:
    """One client shared by both collections; replaced in tests by an in-memory one."""
    return AsyncQdrantClient(url=settings.qdrant_url)


async def connect_qdrant_indexes(
    client: AsyncQdrantClient, settings: Settings
) -> tuple[SearchIndex, SearchIndex]:
    """With Qdrant both collections must exist: a missing one stops startup."""
    reviews = await QdrantIndex.connect(
        client, collection_name("reviews", settings.embedding_model), settings.qdrant_exact
    )
    docs = await QdrantIndex.connect(
        client, collection_name("docs", settings.embedding_model), settings.qdrant_exact
    )
    return reviews, docs


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    qdrant: AsyncQdrantClient | None = None
    # Indexes first: if one does not match the embedding model, startup stops here
    # (IndexMismatchError), before the model client is opened.
    if settings.search_backend == "qdrant":
        qdrant = await open_qdrant(settings)
        try:
            app.state.search, app.state.docs_search = await connect_qdrant_indexes(
                qdrant, settings
            )
        except Exception:
            await qdrant.close()
            raise
    else:
        app.state.search = load_index(settings.index_dir, settings.embedding_model)
        app.state.docs_search = load_index(
            settings.docs_index_dir, settings.embedding_model, records="chunks.jsonl"
        )
    app.state.llm = LLMClient(settings)
    app.state.chat_model = make_chat_model(settings)
    # None when the effects were never classified: the agent's tool then says so.
    app.state.effects_report = load_report(settings)
    app.state.rate_limiter = RateLimiter(
        settings.ask_limit_per_minute,
        settings.ask_limit_per_day,
        settings.ask_limit_global_per_day,
    )
    yield
    await app.state.llm.close()
    await app.state.chat_model.close()
    if qdrant is not None:
        await qdrant.close()


app = FastAPI(title="Glitch RAG", lifespan=lifespan)

LLM_ERROR_RESPONSES: dict[type[LLMError], tuple[int, str]] = {
    LLMTimeoutError: (504, "LLM timeout"),
    LLMUnavailableError: (503, "LLM unavailable"),
    LLMInvalidOutputError: (502, "LLM returned invalid output"),
    LLMRateLimitError: (429, "LLM rate limit exceeded, retry later"),
}


@app.exception_handler(UnsupportedSearchModeError)
async def handle_unsupported_mode(
    request: Request, exc: UnsupportedSearchModeError
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(LLMError)
async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
    status_code, detail = LLM_ERROR_RESPONSES.get(type(exc), (502, "LLM error"))
    return JSONResponse(status_code=status_code, content={"detail": detail})


def require_private_mode(settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """Endpoints outside the public demo answer 404, as if they did not exist."""
    if settings.public_mode:
        raise HTTPException(status_code=404, detail="Not Found")


def enforce_ask_limits(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> None:
    if not settings.public_mode:
        return
    wait = request.app.state.rate_limiter.check(client_address(request))
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many questions, retry later",
            headers={"Retry-After": str(math.ceil(wait))},
        )


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm


def get_search(request: Request) -> SearchIndex:
    search = getattr(request.app.state, "search", None)
    if search is None:
        raise HTTPException(status_code=503, detail="Search index not built")
    return search

def get_docs_search(request: Request) -> SearchIndex | None:
    return getattr(request.app.state, "docs_search", None)


def get_chat_model(request: Request) -> ChatModel:
    return request.app.state.chat_model


def get_effects_report(request: Request) -> dict | None:
    return getattr(request.app.state, "effects_report", None)

# --- Models ---


class Review(BaseModel):
    id: int
    rating: int
    comment: str | None = None


class AppInfo(BaseModel):
    app_name: str
    llm_model: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    model: str


# --- mock ---
dict_reviews: dict[int, dict] = {
    1: {"id": 1, "mail": "user1@mail.com", "rating": 5, "comment": ""},
    2: {"id": 2, "mail": "user2@mail.com", "rating": 4, "comment": "nice app!"},
}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
async def info(settings: Annotated[Settings, Depends(get_settings)]) -> AppInfo:
    return AppInfo(app_name=settings.app_name, llm_model=settings.llm_model)


@app.get("/reviews/{review_id}", dependencies=[Depends(require_private_mode)])
async def get_reviews(review_id: int) -> Review:

    review = dict_reviews.get(review_id)
    if review is None:
        raise HTTPException(status_code=404, detail="Item not found")

    return Review(**review)


@app.post("/chat", dependencies=[Depends(require_private_mode)])
async def chat(
    body: ChatRequest, llm: Annotated[LLMClient, Depends(get_llm)]
) -> ChatResponse:
    answer = await llm.chat(body.message)
    return ChatResponse(answer=answer, model=llm.model)


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream", dependencies=[Depends(require_private_mode)])
async def chat_stream(
    body: ChatRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
) -> StreamingResponse:
    tokens = llm.chat_stream(body.message)
    first_token = await anext(tokens, None)

    async def events() -> AsyncIterator[str]:
        if first_token is not None:
            yield sse_event("token", {"text": first_token})
        try:
            async for token in tokens:
                yield sse_event("token", {"text": token})
        except LLMError:
            yield sse_event("error", {"detail": "LLM stream interrupted"})
            return
        yield sse_event("done", {"model": llm.model})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=4000)


@app.post("/reviews/analyze", dependencies=[Depends(require_private_mode)])
async def analyze(
    body: AnalyzeRequest, llm: Annotated[LLMClient, Depends(get_llm)]
) -> ReviewAnalysis:
    return await analyze_review(llm, body.text)


@app.post("/ask", dependencies=[Depends(enforce_ask_limits)])
async def ask(
    body: AskRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    search: Annotated[SearchIndex, Depends(get_search)],
    docs_search: Annotated[SearchIndex | None, Depends(get_docs_search)],
) -> AskResponse:
    return await answer_question(llm, search, docs_search, body)

class AgentRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=500)


# Same limits as /ask, on the same counters: a question costs one request either way,
# even if the agent makes 2-4 model calls to answer it.
@app.post("/agent", dependencies=[Depends(enforce_ask_limits)])
async def agent(
    body: AgentRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    search: Annotated[SearchIndex, Depends(get_search)],
    docs_search: Annotated[SearchIndex | None, Depends(get_docs_search)],
    chat_model: Annotated[ChatModel, Depends(get_chat_model)],
    report: Annotated[dict | None, Depends(get_effects_report)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AgentAnswer:
    deps = AgentDeps(llm=llm, search=search, docs_search=docs_search, effects_report=report)
    graph = build_agent_graph(chat_model, deps, settings.app_description)
    with translate_errors():  # the chat model raises the openai SDK's errors
        return await run_agent(graph, body.question, settings.llm_model)
