# IEORE4576-Project1

# Domain QA Chatbot: Index Methodology Expert

A domain-focused Q&A chatbot for S&P U.S. index methodology.

This project is designed to satisfy an assignment that requires:
- FastAPI app + simple web UI
- strong prompt strategy (persona, few-shots, scope, uncertainty handling)
- out-of-scope + safety handling via Python backstop
- evaluation harness with deterministic metrics and model-as-a-judge flows
- local development path and Vertex AI deployment path

## What This System Does
- Ingests methodology PDF content into a retrieval index.
- Retrieves relevant chunks per question (hybrid TF-IDF + BM25 + reranking).
- Generates grounded answers via:
  - local mode (`local_cpu`), or
  - Vertex mode (`vertex`) using Gemini.
- Applies out-of-scope/safety backstop logic.
- Provides eval harness for:
  - deterministic checks,
  - golden-reference judging,
  - rubric judging,
  - strict assignment checks.

## Project Layout
- `src/domain_qa_chatbot/app.py`: FastAPI app + routes
- `src/domain_qa_chatbot/service.py`: chat orchestration, retrieval, prompting
- `src/domain_qa_chatbot/prompt/system_prompt.md`: primary instruction policy
- `src/domain_qa_chatbot/prompt/few_shots.yaml`: few-shot examples
- `src/domain_qa_chatbot/retrieval/ingest.py`: PDF ingestion/chunking/index build
- `src/domain_qa_chatbot/retrieval/index.py`: hybrid retrieval implementation
- `src/domain_qa_chatbot/safety/backstop.py`: OOS/safety classification + deterministic checks
- `evals/run_evals.py`: eval runner
- `evals/judges/*`: local and MaaJ-style judges
- `evals/datasets/golden_cases.yaml`: evaluation cases (20+)
- `evals/rubrics/rubric.yaml`: rubric definitions

## Prerequisites
- Python 3.11+
- `uv` installed
- For Vertex mode: Google Cloud SDK (`gcloud`) + a GCP project with Vertex AI enabled

## Install and Build Index
```bash
cd domain_qa_chatbot
uv sync --refresh
uv run ingest
```

`uv run ingest` builds:
- `data/processed/chunks.jsonl`
- `data/processed/tfidf.joblib`

## Run Modes

### 1. Local mode (fast development, no Vertex)
```bash
CHATBOT_PROVIDER=local_cpu uv run serve
```
Open: `http://127.0.0.1:8000`

### 2. Local mode with stronger local LLM reasoning (`llama.cpp`)
```bash
uv sync --refresh --extra local_llm
CHATBOT_PROVIDER=local_cpu \
LOCAL_LLM_BACKEND=llama_cpp \
LOCAL_GGUF_PATH=/absolute/path/to/model.gguf \
LOCAL_N_THREADS=8 \
uv run serve
```

### 3. Vertex mode (recommended for final quality + deployment parity)
```bash
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID

CHATBOT_PROVIDER=vertex \
VERTEX_MODEL=vertex_ai/gemini-2.0-flash-lite \
uv run serve
```

## Best-Performance Commands

### Best local quality (no Vertex)
```bash
CHATBOT_PROVIDER=local_cpu \
LOCAL_LLM_BACKEND=llama_cpp \
LOCAL_GGUF_PATH=/absolute/path/to/model.gguf \
LOCAL_N_THREADS=8 \
uv run serve
```

### Best assignment-quality reasoning (Vertex)
```bash
CHATBOT_PROVIDER=vertex \
VERTEX_MODEL=vertex_ai/gemini-2.0-flash-lite \
RETRIEVAL_TOP_K=8 \
RETRIEVAL_CANDIDATE_K=30 \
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

### MaaJ-style model judge on Vertex (no separate API service)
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

## Test Suite
```bash
uv run test
```

## Important Environment Variables
- `CHATBOT_PROVIDER`: `local_cpu` or `vertex`
- `VERTEX_MODEL`: Vertex model id (default `vertex_ai/gemini-2.0-flash-lite`)
- `VERTEX_ALLOW_GENERAL_KNOWLEDGE`: `true|false` (default is `true`)
- `RETRIEVAL_TOP_K`: number of returned chunks (default `8`)
- `RETRIEVAL_CANDIDATE_K`: retrieval candidate pool (default `30`)
- `LOCAL_LLM_BACKEND`: `fallback` or `llama_cpp`
- `LOCAL_GGUF_PATH`: GGUF path for llama.cpp mode
- `LOCAL_N_THREADS`: CPU threads for llama.cpp
- `MAAJ_JUDGE_BACKEND`: `vertex` or `local`
- `MAAJ_JUDGE_MODEL`: judge model id when `MAAJ_JUDGE_BACKEND=vertex`

## Deployment (Cloud Run, high level)
1. Authenticate and set GCP project.
2. Build container image from `Dockerfile`.
3. Push image to Artifact Registry.
4. Deploy to Cloud Run with:
   - `CHATBOT_PROVIDER=vertex`
   - `VERTEX_MODEL=vertex_ai/gemini-2.0-flash-lite`
   - any retrieval env overrides you want.
5. Verify live URL + run eval harness against deployed behavior.

## Troubleshooting
- If Vertex fails auth: run `gcloud auth application-default login` again.
- If responses look shallow: increase `RETRIEVAL_TOP_K` and `RETRIEVAL_CANDIDATE_K`.
- If local llama mode fails: verify `LOCAL_GGUF_PATH` exists and model is valid.
- If ingest missing errors appear: run `uv run ingest` before serving.
