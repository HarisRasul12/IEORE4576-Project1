# IEORE4576-Project1

## Primary Project
The main submission-ready application is in:
- `domain_qa_chatbot/`

The default runtime path is Vertex AI (no extra provider flag required).

## Quick Start (Vertex Default)
```bash
cd domain_qa_chatbot
uv sync --refresh
uv run ingest

gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID

uv run serve
```
Open: `http://127.0.0.1:8000`

## What `uv run ingest` Does
`uv run ingest` prepares the retrieval knowledge base used by the chatbot:
1. Reads source methodology PDF(s) from `domain_qa_chatbot/data/raw/`.
2. Extracts and cleans text.
3. Splits content into retrievable chunks.
4. Builds retrieval artifacts:
- `domain_qa_chatbot/data/processed/chunks.jsonl`
- `domain_qa_chatbot/data/processed/tfidf.joblib`

Re-run `uv run ingest` whenever you:
- add or replace source documents,
- change chunking/retrieval logic,
- want retrieval artifacts regenerated from updated source content.

# Domain QA Chatbot: Index Methodology Expert

A domain-focused Q&A chatbot for S&P U.S. index methodology, built for FastAPI + Vertex AI deployment.

## Default Runtime
- Primary/default runtime: **Vertex AI**
- `uv run serve` uses Vertex by default (`CHATBOT_PROVIDER=vertex` default in config)

## What This System Does
- Ingests methodology documents into a retrieval index.
- Retrieves relevant evidence per question (hybrid TF-IDF + BM25 + reranking).
- Generates answers with:
- Vertex mode (default, recommended)
- Local mode (optional dev fallback)
- Enforces out-of-scope/safety handling.
- Provides evaluation harness with deterministic checks and MaaJ-style judging.

## Project Layout
- `src/domain_qa_chatbot/app.py`: FastAPI app + routes
- `src/domain_qa_chatbot/service.py`: chat orchestration, retrieval, prompting
- `src/domain_qa_chatbot/prompt/system_prompt.md`: system prompt policy
- `src/domain_qa_chatbot/prompt/few_shots.yaml`: few-shot examples
- `src/domain_qa_chatbot/retrieval/ingest.py`: ingestion + artifact build
- `src/domain_qa_chatbot/retrieval/index.py`: hybrid retrieval
- `src/domain_qa_chatbot/safety/backstop.py`: OOS/safety logic
- `evals/run_evals.py`: eval runner
- `evals/judges/*`: local + MaaJ-style judge backends
- `evals/datasets/golden_cases.yaml`: 20+ test cases
- `evals/rubrics/rubric.yaml`: rubric criteria

## Prerequisites
- Python 3.11+
- `uv` installed
- Google Cloud SDK (`gcloud`) for Vertex mode
- Vertex AI enabled on your GCP project

## Setup
```bash
cd domain_qa_chatbot
uv sync --refresh
```

## Ingest (Important)
Run ingestion before serving/evals:
```bash
uv run ingest
```

### What `ingest` actually does
`uv run ingest` converts raw documentation into retrieval-ready artifacts:
1. Reads source file(s) from `data/raw/`.
2. Extracts text from PDFs.
3. Splits text into chunks suitable for retrieval.
4. Builds and saves retrieval artifacts:
- `data/processed/chunks.jsonl` (chunk store)
- `data/processed/tfidf.joblib` (retrieval index data)

### When to rerun `ingest`
- You add/change files in `data/raw/`.
- You change chunking or retrieval code.
- You want artifacts rebuilt from latest source text.

## Run Modes

### 1. Vertex mode (default, recommended)
```bash
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID

uv run serve
```
Open: `http://127.0.0.1:8000`

### 2. Vertex mode with explicit model
```bash
CHATBOT_PROVIDER=vertex \
VERTEX_MODEL=vertex_ai/gemini-2.0-flash-lite \
uv run serve
```

### 3. Local mode (optional fallback)
```bash
CHATBOT_PROVIDER=local_cpu uv run serve
```

### 4. Local mode with stronger local LLM (`llama.cpp`)
```bash
uv sync --refresh --extra local_llm
CHATBOT_PROVIDER=local_cpu \
LOCAL_LLM_BACKEND=llama_cpp \
LOCAL_GGUF_PATH=/absolute/path/to/model.gguf \
LOCAL_N_THREADS=8 \
uv run serve
```

## Best-Performance Commands

### Best assignment-quality reasoning (Vertex)
```bash
CHATBOT_PROVIDER=vertex \
VERTEX_MODEL=vertex_ai/gemini-2.0-flash-lite \
RETRIEVAL_TOP_K=8 \
RETRIEVAL_CANDIDATE_K=30 \
uv run serve
```

### Best local quality (no Vertex)
```bash
CHATBOT_PROVIDER=local_cpu \
LOCAL_LLM_BACKEND=llama_cpp \
LOCAL_GGUF_PATH=/absolute/path/to/model.gguf \
LOCAL_N_THREADS=8 \
uv run serve
```

## API Usage

### Health
```bash
curl http://127.0.0.1:8000/health
```

### Chat
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Can a delisted stock remain in the S&P 500?"}'
```

## Evaluation Harness

### Local deterministic + local judge
```bash
uv run evals --judge local
```

### MaaJ-style model judge on Vertex
```bash
MAAJ_JUDGE_BACKEND=vertex \
MAAJ_JUDGE_MODEL=vertex_ai/gemini-2.0-flash-lite \
uv run evals --judge maaj
```

### MaaJ local emulation (offline fallback)
```bash
MAAJ_JUDGE_BACKEND=local uv run evals --judge maaj
```

### Strict assignment checks
```bash
MAAJ_JUDGE_BACKEND=vertex \
MAAJ_JUDGE_MODEL=vertex_ai/gemini-2.0-flash-lite \
uv run evals --judge maaj --strict-assignment
```

## Tests
```bash
uv run test
```

## Important Environment Variables
- `CHATBOT_PROVIDER`: `vertex` (default) or `local_cpu`
- `VERTEX_MODEL`: Vertex model id (default `vertex_ai/gemini-2.0-flash-lite`)
- `VERTEX_ALLOW_GENERAL_KNOWLEDGE`: `true|false` (default `true`)
- `RETRIEVAL_TOP_K`: retrieved chunk count (default `8`)
- `RETRIEVAL_CANDIDATE_K`: candidate pool for reranking (default `30`)
- `LOCAL_LLM_BACKEND`: `fallback` or `llama_cpp`
- `LOCAL_GGUF_PATH`: GGUF path for llama.cpp mode
- `LOCAL_N_THREADS`: CPU threads for llama.cpp mode
- `MAAJ_JUDGE_BACKEND`: `vertex` or `local`
- `MAAJ_JUDGE_MODEL`: judge model id when using Vertex judge

## Deployment (Cloud Run, high level)
