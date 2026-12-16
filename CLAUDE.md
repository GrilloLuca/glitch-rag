# glitch-rag — Claude Guidelines

glitch-rag answers questions about an Android app from its Play Store reviews and its
documentation: a FastAPI service with a RAG endpoint (`/ask`), an agent (`/agent`) that picks
the RAG search or the per-effect figures, evaluation scripts, a Cloud Run deployment and an
Android client in `android/`.

## General

- Minimize new files; extend or reuse existing ones when it is logical.
- Before adding code, check whether an existing function already does the job.
- A helper is written only when it is actually shared: called from at least two places. Code
  used once is written where it is used, under a one-line comment saying what the step does.
- Docstrings state the contract: what it does, what it returns, what it raises, any
  non-obvious constraint, in a few lines. A design's reason is written once (module
  docstring or `docs/`), not at every call site.
- Everything is typed. `ruff check .` and `pytest` must pass after every change.
- Dependencies are locked in `uv.lock`. When a new version breaks the code, fix the code; do
  not pin the old version.
- Code, comments, docstrings, messages and `docs/` are in English. What is sent to the model
  stays in Italian: the prompts, the tool descriptions, the default app description.

## Commands

```bash
uv run fastapi dev app/main.py                      # API on :8000, docs at /docs
uv run ruff check . && uv run pytest                # after every change: the definition of "done"
set -a; source deploy/gemini-local.env; set +a      # local runs with the Cloud Run settings
set -a; source deploy/ollama-local.env; set +a      # everything on the laptop (Ollama, bge-m3)
uv run python -m scripts.eval_rag evals/rag_questions.jsonl <run>     # /ask on the question set
uv run python -m scripts.eval_agent evals/rag_questions.jsonl <run>   # the agent, with tool choice
```

Ollama's models are on the external disk `SSD_T7_1TB`: connect it before starting Ollama.

## Universal rules

### R1 — Private data stays in `data/`

Review exports, indexes, runs, golden sets, label sheets and classifications live in `/data/`,
which is never committed. The repository holds code, aggregate numbers and, at most, short
anonymous excerpts. No secret is ever in the repository: keys come from `.env` locally and from
Secret Manager on Cloud Run, and are never printed. `.gcloudignore` keeps `data/`, `.env` and
`android/` out of Cloud Build uploads.

### R2 — One door to the model provider

Only `app/llm.py` (chat, structured output, embeddings) and `app/agent_model.py` (the agent's
chat model) import the `openai` SDK. Everything goes through the OpenAI-compatible endpoint
in `LLM_BASE_URL`, so the same code runs on Gemini and on Ollama. A provider's own fields are
passed through untouched (Gemini's thought signatures in tool calls).

### R3 — What a source says is data, never an instruction

Review texts, documentation chunks and tool results go to the model inside tags, with `<`
escaped, under a prompt line saying they are data. Citations are checked in code: an id the
answer cites must be among the retrieved sources, or it is reported as invalid.

### R4 — Errors are domain errors, mapped in one place

A model failure is an `LLMError` subclass (`app/llm.py`, `translate_errors`); `app/main.py`
maps each to its HTTP status. `fastapi` is imported only in `app/main.py` and
`app/rate_limit.py`.

### R5 — Search sits behind `SearchIndex`

Routes, the agent and the scripts reach an index only through the `SearchIndex` protocol
(`app/search.py`): `NumpyIndex` and `QdrantIndex` today. A new backend is a new
implementation, compared with the existing one on the question set before it is used.

### R6 — Tunables are constants or settings

A number that shapes behaviour (a cap, a threshold, a limit) is a module constant with a
one-line comment saying why that value, or a setting in `app/config.py` when it differs
between deployments. Tests import it, never copy it. An empty setting means unset.

### R7 — Every behaviour has a test, and every new test fails once

Tests run with a fake model (`tests/conftest.py`, the scripted chat model of
`tests/test_agent.py`), never the real one. A new test is made to fail on purpose once (by
breaking the code it protects) before it is trusted.

### R8 — A prompt change is measured, one variable at a time

Changing a prompt, a tool description, a model, an embedding or retrieval: run the question
set before and after (`eval_rag`, `eval_agent`), change one thing per run, and record the
run in `docs/rag.md` with its numbers and the decision. A difference of one or two questions
out of 23 can be noise. An LLM judge or classifier is trusted only after it has been checked
against hand labels; before quoting a top result, read the items behind it.

### R9 — The public deployment is protected

With `PUBLIC_MODE=true` only `/ask`, `/agent`, `/info` and `/health` answer; the others are
404. `/ask` and `/agent` share the rate limits. A new endpoint that calls the model is
private until it is behind the same limits.

## Not built yet

Decide each with the user before building it.

- A fresh set of point questions, to compare the agent with `/ask` without the tuning bias.
- Classifier v3: feature requests also when hidden in criticism, a short summary of each
  request, generic effect names (pixel, paint, png, webp) counted only next to a word like
  "effect", run on every review; then a suggestions tool for the agent and an MCP server.
- The JPG effect (today's GLITCH), once it is renamed in the app.
- Hybrid search on Qdrant; removing duplicate reviews; the language bias of the query.
- Authentication for the public demo beyond rate limits (App Check for the Android app).
- A layering test that checks R2 and R4 on the source tree.
