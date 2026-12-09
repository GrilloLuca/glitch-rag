# App Review RAG

A question-answering service over the Google Play reviews of **your own Android app**.
It retrieves the relevant reviews, answers **only** from them, and checks every cited
source. Every design choice, from the prompt to the search strategy, is measured
against hand-labelled data.

Fork it, point it at your Play Console review exports, adapt the prompts to your app,
and you get:

- answers to questions like *"what problems do users report with the new editor?"*,
  with citations you can verify;
- structured analysis of each review: sentiment, topic, bug report, summary;
- an evaluation loop to measure prompt and retrieval changes on your own data.

> Work in progress: a learning project towards production RAG and agent systems on Azure.
> Current state: local models on Ollama. See the [roadmap](#roadmap).

## Why retrieval matters

Same model (`qwen2.5:7b`), same question about how to use a feature of the app:

| Without retrieval (`/chat`) | With retrieval (`/ask`) |
|---|---|
| Seven confident steps through menus that do not exist | "The reviews do not explain how to do this; some users report problems with it", with the sources |

Without sources the model invents. With sources and strict rules, it says what the
sources do and do not contain.

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once)"]
        A[Play Console<br/>review exports] --> B[Reviews with text]
        B --> C[bge-m3 embeddings<br/>1024 dimensions]
        C --> D[(Vector index<br/>+ BM25)]
    end
    subgraph Answering["Answering (per question)"]
        Q[Question] --> E[Embed question]
        E --> F[Semantic or hybrid search<br/>top 5 reviews]
        D --> F
        F --> G[Prompt with reviews<br/>in delimited tags]
        G --> H[LLM]
        H --> I[Answer + verified citations]
    end
```

1. **Retrieve**: the question is embedded with `bge-m3` (multilingual) and compared with
   every review by cosine similarity. Optional hybrid mode fuses BM25 keyword search
   with reciprocal rank fusion.
2. **Augment**: the top reviews go into the prompt inside delimited tags, with their id,
   rating, month and app version. Review text is escaped so it cannot close its tag.
3. **Generate**: the model must answer only from the reviews, cite each claim by review
   id, and say so when the sources are not enough.
4. **Verify**: every cited id is checked against the retrieved reviews. Unknown ids are
   returned separately as fabricated citations.

## Example results

Measured on a real Android photo and video editing app: about 68,000 reviews, 11,692 of
them with text, from 2013 to 2026, in many languages. Your numbers will differ: the
point is that you can measure them. Logs in [`docs/`](docs/).

**Review classification** (20 reviews, 4 per star rating, labelled by hand,
[details](docs/Run1/evaluation.md)):

| Field | qwen2.5:1.5b | qwen2.5:7b, initial prompt | qwen2.5:7b, best prompt |
|---|---:|---:|---:|
| Sentiment | 65% | 65% | **75%** |
| Topic | 40% | 65% | 60% |
| Bug report detection | 80% | **100%** | **100%** |
| Invalid JSON | 0/20 | 0/20 | 0/20 |

Six prompt runs, one change at a time; two were rejected after error analysis
([runs 2–6](docs/Run2/evaluation.md)). A repeat run with no changes gave identical
results, so differences between runs come from the prompt, not from chance.

**Retrieval** (precision@5 on 7 queries in English and Italian,
[details](docs/hybrid-search.md)):

| Keyword (BM25) | Semantic | Hybrid (RRF) |
|---:|---:|---:|
| 60% | **94%** | 83% |

Hybrid search did **not** beat semantic search on this data: the reviews are mostly in
English, so function words of other languages are rare in them and get a high keyword
weight. Semantic search is the default; measure both on your data.

**RAG answers** (23 questions over reviews and documentation, automated with
`scripts/eval_rag.py`, current prompt, [details](docs/rag.md#run-6--a-prompt-rule-for-faithfulness-2026-12-01)):

| Metric | Result |
|---|---:|
| Right documentation chunk in the top 3 | 12/12 |
| Answer cites that chunk | 11/12 |
| Unanswerable questions correctly declined | 5/5 |
| Expected facts included | 21/27 (78%) |
| Fabricated citation ids | 0 |
| Faithful answers (labelled answer by answer) | 14/23; 7 partly, 2 not |
| Seconds per question (7B on a laptop CPU) | ~68 |

With prompt rules on faithfulness (each sentence says only what its sources say, no
generalising from single reviews), faithful answers went from 12 to 14 and unfaithful
ones from 3 to 2, at the cost of fewer expected facts (23 to 21) and slower answers
([details](docs/rag.md#run-6--a-prompt-rule-for-faithfulness-2026-12-01)).

Retrieval is solved on this question set; generation is not. Every citation points to a
retrieved source, yet some answers claim things those sources do not say, such as effect
names that no cited review mentions. Keyword checks cannot see this. Automatic judges
(`qwen3:8b` as LLM judge, Bespoke-MiniCheck as claim verifier) were validated against the
manual labels: the best one finds 9 of 11 flawed answers but also flags 5 of 12 correct
ones, so faithfulness is still checked by hand
([details](docs/rag.md#run-5--looking-for-an-automatic-faithfulness-judge-2026-11-28)).

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | RAG answer with verified citations and the ids of the retrieved reviews |
| `POST` | `/agent` | Agent that picks the RAG search or the per-effect figures ([effects](docs/effects.md)), with verified citations and the tools it used |
| `POST` | `/reviews/analyze` | Structured analysis of one review: sentiment, topic, bug report, summary |
| `POST` | `/chat` | Plain chat with the model, no retrieval |
| `POST` | `/chat/stream` | Same as `/chat`, streamed as Server-Sent Events |
| `GET` | `/info` | App name and model in use |
| `GET` | `/health` | Liveness check |

Example:

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What problems do users report when saving videos?", "mode": "semantic", "k": 5}'
```

Errors from the model provider map to `503` (unreachable), `504` (timeout) and `502`
(invalid output) through one exception handler; streaming errors after the first token
are sent as an SSE `error` event.

## Tech stack

- **Python 3.12**, [uv](https://docs.astral.sh/uv/), FastAPI, Pydantic, pydantic-settings
- **Models** (local, via [Ollama](https://ollama.com)'s OpenAI-compatible API):
  `qwen2.5:7b` for generation, `bge-m3` for embeddings; or hosted, through Gemini's
  OpenAI-compatible endpoint (`gemini-3.5-flash-lite`, `gemini-embedding-2`), with chat and
  embeddings on separate endpoints if needed
- **Search**: numpy (exact cosine similarity), `rank-bm25`, reciprocal rank fusion, or
  [Qdrant](https://qdrant.tech) behind the same interface
- **Containers**: Dockerfile and Docker Compose (API + Qdrant)
- **Quality**: pytest with an injected fake model (no model calls in tests), Ruff

The model provider sits behind one client class: any OpenAI-compatible endpoint works by
changing `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
git clone https://github.com/GrilloLuca/glitch-rag.git
cd glitch-rag
uv sync
cp .env.example .env

ollama pull qwen2.5:7b
ollama pull bge-m3

uv run pytest                          # no model needed
uv run fastapi dev app/main.py         # API on http://localhost:8000, docs at /docs
```

`/chat`, `/chat/stream` and `/reviews/analyze` work straight away. `/ask` needs a search
index built from your reviews (next section).

### Run with Docker

The API and Qdrant run in containers; Ollama stays on the host. Build the indexes first
(next section), then:

```bash
docker compose up -d qdrant
uv run python -m scripts.load_qdrant    # copies the existing vectors into Qdrant
docker compose up --build               # API on http://localhost:8000, searching Qdrant
```

`data/` and `.env` are mounted read-only and never copied into the image. Search settings:

| Setting | Default | |
|---|---|---|
| `SEARCH_BACKEND` | `numpy` | `numpy` (in memory) or `qdrant` |
| `QDRANT_URL` | `http://localhost:6333` | `http://qdrant:6333` inside Compose |
| `QDRANT_EXACT` | `false` | `true` searches every vector, like numpy; `false` uses Qdrant's HNSW index |

`scripts/compare_backends.py` runs the evaluation questions on numpy and Qdrant (exact
and approximate) and reports any difference in the retrieved sources. Hybrid search is
available with numpy only.

### Deploy on Google Cloud Run

The same image runs on Cloud Run, with Gemini for chat and embeddings (the service
cannot reach Ollama on a laptop). One-time setup, in a dedicated project with billing and
a budget alert (`europe-west1` throughout):

```bash
gcloud services enable artifactregistry.googleapis.com run.googleapis.com \
  secretmanager.googleapis.com storage.googleapis.com cloudbuild.googleapis.com
gcloud artifacts repositories create glitch-rag --repository-format=docker --location=europe-west1

# The Gemini key, read from .env, never printed
grep '^LLM_API_KEY=' .env | cut -d= -f2- | tr -d '\n' | \
  gcloud secrets create gemini-api-key --data-file=- \
  --replication-policy=user-managed --locations=europe-west1

# An identity for the service, allowed to read that secret and the indexes only
gcloud iam service-accounts create glitch-rag-run
SA=glitch-rag-run@<project>.iam.gserviceaccount.com
gcloud secrets add-iam-policy-binding gemini-api-key \
  --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor

# Indexes built with gemini-embedding-2, in a private bucket
gcloud storage buckets create gs://<bucket> --location=europe-west1 \
  --uniform-bucket-level-access --public-access-prevention
gcloud storage cp -r data/index_gemini data/index_docs_gemini gs://<bucket>/
gcloud storage buckets add-iam-policy-binding gs://<bucket> \
  --member="serviceAccount:$SA" --role=roles/storage.objectViewer
```

Each release: build in Cloud Build (`.gcloudignore` keeps `data/` and `.env` out of the
upload; `gcloud meta list-files-for-upload` shows what goes), then deploy with the
settings in [`deploy/cloudrun.env.yaml`](deploy/cloudrun.env.yaml):

```bash
TAG=$(git rev-parse --short HEAD)
IMAGE=europe-west1-docker.pkg.dev/<project>/glitch-rag/api:$TAG
gcloud builds submit --tag "$IMAGE" --region=europe-west1
gcloud run deploy glitch-rag --image="$IMAGE" --region=europe-west1 \
  --service-account="$SA" --execution-environment=gen2 \
  --add-volume=name=indexes,type=cloud-storage,bucket=<bucket>,readonly=true \
  --add-volume-mount=volume=indexes,mount-path=/app/data \
  --set-secrets=LLM_API_KEY=gemini-api-key:latest \
  --env-vars-file=deploy/cloudrun.env.yaml \
  --port=8000 --memory=1Gi --min-instances=0 --max-instances=1 \
  --allow-unauthenticated
```

The service is public, with the protections described in [Public demo](#public-demo). To
keep it private instead, deploy with `--no-allow-unauthenticated` and `PUBLIC_MODE=false`:
it then answers only requests that carry an identity token of someone allowed to invoke it.

```bash
curl -s -X POST "$SERVICE_URL/ask" \
  -H "Content-Type: application/json" -d '{"question": "Is Datamosh free?"}'
```

Deployed on 2026-12-08: same retrieved sources as the laptop run on the same question,
about 1.4 s per answer, no cost while idle (`--min-instances=0`).

#### Public demo

With `PUBLIC_MODE=true` the service can be opened to everyone
(`--allow-unauthenticated`). Only `/ask`, `/agent`, `/info` and `/health` stay available; the other
endpoints answer `404`, so the service is not a free gateway to the model. `/ask` and
`/agent` are rate limited on the same counters, and over a limit they answer `429` with a
`Retry-After` header:

| Setting | Default | |
|---|---|---|
| `PUBLIC_MODE` | `false` | `true` turns off the endpoints outside the demo and applies the limits below |
| `ASK_LIMIT_PER_MINUTE` | `5` | questions per client address per minute |
| `ASK_LIMIT_PER_DAY` | `50` | questions per client address per day |
| `ASK_LIMIT_GLOBAL_PER_DAY` | `500` | questions from all clients together per day |

The client address is the last `X-Forwarded-For` entry, the one Google's front end adds.
Counters are kept in memory, so they are exact with `--max-instances=1` and restart from
zero with the instance; the prepaid model credits, with auto-reload off, remain the hard
spending cap.

Opened on 2026-12-08 and checked from outside: `/chat` answers `404`, the sixth question
within a minute `429`, and a forged `X-Forwarded-For` header still gets `429`.

## Using your own app's reviews

### 1. Export the reviews

In the Play Console: **Download reports → Reviews**, pick your app and the months you
want, and save the CSV files in `data/reviews/` (one file per month, e.g.
`reviews_<package>_202609.csv`). Older months can also be downloaded from the Google
Cloud Storage bucket linked to your developer account.

The files are UTF-16 encoded. The columns used are `Review Text`, `Star Rating`,
`Reviewer Language`, `App Version Name` and `Review Submit Millis Since Epoch`; if
Google renames them, update `app/reviews_source.py`.

`data/` is in `.gitignore`: reviews are user data and must never be committed.

### 2. Describe your app

Set the app's name and a one-line description in `.env`:

```bash
APP_NAME="PhotoFix RAG"
APP_DESCRIPTION="PhotoFix, an Android app for retouching photos"
```

The description is inserted into every prompt (chat, review analysis and RAG), so the
model knows which app the reviews are about.

Then adapt the **topic labels** to your app's features, in `app/analysis.py`: the
`Topic` labels and `TOPIC_DEFINITIONS`, which define each label for the model. Change
them together. Pick 5–8 areas users actually write about, plus `other`: the topics
decide what the analysis can count.

### 3. Build the index

```bash
uv run python -m scripts.build_index data/reviews
```

This embeds every review once (about 5 minutes for 12,000 reviews on a laptop) and
writes `data/index/`. Restart the API and `/ask` is ready. Reviews without any letter
(".", emoji only) are excluded from search.

Compare the search modes on your data:

```bash
uv run python -m scripts.search "crashes when saving" --mode all
```

### 4. Evaluate on your data

The evaluation loop measures the review analysis against labels you write by hand:

```bash
uv run python -m scripts.sample_reviews data/reviews data/sample.jsonl     # 4 reviews per star rating
cp data/sample.jsonl data/golden.jsonl
# add expected_sentiment, expected_topic and expected_is_bug_report to every line of golden.jsonl
LLM_MODEL=qwen2.5:7b uv run python -m scripts.run_analysis data/sample.jsonl run1
uv run python -m scripts.evaluate data/golden.jsonl data/runs/run1_qwen2.5_7b.jsonl
```

Change one thing at a time (a prompt rule, a model), run again under a new run name,
and compare. `run_analysis` refuses to overwrite an existing run.

The RAG answers have their own evaluation. Write your questions in a JSONL file like
[`evals/rag_questions.jsonl`](evals/rag_questions.jsonl): a category (`howto`,
`opinion`, `unanswerable`), the documentation chunk ids that should be retrieved, and
the facts the answer must contain. Each fact is a list of alternatives, any one of
which counts:

```json
{"id": "export-hd", "question": "How do I export a video in HD?", "category": "howto",
 "expected_doc_ids": ["e388a88fdb23"], "must_include": [["MP4"], ["1280"], ["premium", "paid"]]}
```

```bash
uv run python -m scripts.eval_rag evals/rag_questions.jsonl run1
```

It runs every question, prints retrieval, citation, decline and fact scores with the
latency, and saves the full answers to `data/runs/` for a manual faithfulness check.
After editing the expected facts, re-score a saved run without calling the model:
`uv run python -m scripts.rescore_rag evals/rag_questions.jsonl data/runs/rag_run1_<model>.jsonl`.
Keep alternatives out of the question's own words, and prefer stems and
language-independent terms (numbers, formats, names).

To check faithfulness, label the answers of a run by hand (`faithful`, `partial`,
`unfaithful`) in a JSONL file like
[`evals/faithfulness_labels.jsonl`](evals/faithfulness_labels.jsonl), then measure a
judge against your labels:

```bash
# LLM judge: the model set in JUDGE_MODEL (default: LLM_MODEL)
uv run python -m scripts.judge_run data/runs/rag_run1_<model>.jsonl --labels evals/faithfulness_labels.jsonl
# Claim verifier: answers split into sentences, translated into English, checked by MiniCheck
uv run python -m scripts.minicheck_run data/runs/rag_run1_<model>.jsonl --labels evals/faithfulness_labels.jsonl --translate-with qwen2.5:7b
```

Both print, per answer, the claims judged unsupported, then how often the judge agrees
with you, how many flawed answers it finds and how many correct ones it flags.
`judge_run` also takes `--only <id> ...` to judge a few answers, and `--tag` to keep runs
with different settings apart.

## Project structure

```
app/
  main.py            FastAPI app, lifespan, endpoints, error handling
  rate_limit.py      in-memory request limits for the public deployment
  config.py          typed settings from environment variables
  llm.py             model client: chat, streaming, JSON output, embeddings
  analysis.py        structured review analysis
  rag.py             retrieval-augmented answers and citation checks
  rag_eval.py        scoring of RAG answers against expected docs and facts
  judge.py           faithfulness judge, claim verification and checks in code
  chunking.py        heading-aware chunking of the documentation
  search.py          search interface (SearchIndex) and in-memory keyword, semantic, hybrid index
  qdrant_index.py    the same interface on Qdrant collections
  vector_index.py    normalisation and top-k by cosine similarity
  index_meta.py      embedding model and size recorded with each index, checked on load
  reviews_source.py  reading Play Console exports
knowledge/           documentation used as a second source (FAQ, features)
evals/               RAG evaluation questions and manual faithfulness labels
scripts/             indexing, search, analysis and evaluation
tests/               pytest suite with a fake model
docs/                evaluation logs from the example app
Dockerfile           API image (uv, locked dependencies, non-root)
compose.yaml         API + Qdrant, with a health check
```

## Data and privacy

Review exports, indexes, samples and golden sets live in `data/`, which is never
committed. Keep the repository to code, aggregate numbers and, at most, short anonymous
excerpts. No API keys or secrets are stored in the repository: configuration comes from
environment variables, and the API never returns the key.

## Roadmap

- [x] FastAPI service, model client, structured output, streaming
- [x] Golden-set evaluation and prompt iterations
- [x] Embeddings, semantic and hybrid search, retrieval evaluation
- [x] RAG endpoint with verified citations
- [x] Documentation (FAQ, feature list, store listing) as a second source, with heading-aware chunking
- [x] App description in configuration instead of the code
- [ ] Topic labels in configuration
- [x] Automated end-to-end evaluation of retrieval, citations and expected facts
- [x] Larger question set (23 questions) and index metadata checks
- [x] LLM-as-a-judge faithfulness, validated against manual labels (local judges fall short; to repeat with a Foundry model)
- [x] Containers: API and Qdrant with Docker Compose, search backend chosen by configuration
- [x] Deployment on Google Cloud Run: Gemini models, Secret Manager, indexes in Cloud Storage, private service
- [ ] Deployment on Azure ([plan](docs/azure-plan.md)): Foundry models, Azure AI Search, Container Apps with Managed Identity, Key Vault, monitoring and CI/CD
- [ ] Agent with tools exposed over MCP (e.g. bug reports per feature), multi-agent orchestration and A2A
