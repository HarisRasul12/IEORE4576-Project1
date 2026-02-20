# Domain QA Chatbot: Index Methodology Expert

A Vertex-first domain chatbot for S&P U.S. index methodology.
It uses document retrieval as guidance (soft-grounded), robust out-of-scope/safety backstops, and pytest-based model-as-a-judge evals.

## Runtime Architecture
- Backend: FastAPI (`src/domain_qa_chatbot/app.py`)
- LLM: Vertex via LiteLLM (`vertex_ai/gemini-2.0-flash-lite` default)
- Prompting:
  - `system_prompt.md` for role, boundaries, and rule policy
  - `few_shots.yaml` for examples
  - Both are loaded at app startup into memory (template-style flow)
- Retrieval: TF-IDF + BM25 hybrid (`data/processed/chunks.jsonl`, `data/processed/tfidf.joblib`)
- Safety/OOS backstop: `src/domain_qa_chatbot/safety/backstop.py`
- Evals: pytest suite under `evals/`

## Project Layout
- `src/domain_qa_chatbot/app.py` - FastAPI entrypoint and prompt bootstrap
- `src/domain_qa_chatbot/service.py` - chat orchestration
- `src/domain_qa_chatbot/retrieval/ingest.py` - document ingest/index build
- `src/domain_qa_chatbot/retrieval/index.py` - retrieval logic
- `src/domain_qa_chatbot/prompt/system_prompt.md` - system policy
- `src/domain_qa_chatbot/prompt/few_shots.yaml` - few-shot examples
- `src/domain_qa_chatbot/web/index.html` - web UI
- `src/domain_qa_chatbot/web/app.js` - UI interactions + decision-card rendering
- `evals/conftest.py` - shared eval + judge helpers
- `evals/test_golden.py` - golden-reference judge evals
- `evals/test_rubric.py` - rubric judge evals
- `evals/test_rules.py` - deterministic behavioral checks

## Prerequisites
- Python 3.11+
- `uv`
- GCP project with Vertex AI enabled
- Application Default Credentials configured

## Setup
```bash
cd domain_qa_chatbot
uv sync --refresh
```

## Auth (Vertex)
```bash
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID
```

## Ingest Documents
Run before serving or evals:
```bash
uv run ingest
```

What this does:
1. Reads `data/raw/methodology-sp-us-indices.pdf`
2. Extracts text
3. Splits into retrieval chunks
4. Builds TF-IDF artifact

Outputs:
- `data/processed/chunks.jsonl`
- `data/processed/tfidf.joblib`

## Run App
```bash
uv run serve
```
Open: `http://127.0.0.1:8000`

## API
- `GET /` - web app
- `POST /chat` - message in, response out
- `POST /clear` - clear session memory
- `GET /health` - runtime status

Example:
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"What are the requirements for addition?"}'
```

## Evals (pytest style)
Run all evals:
```bash
uv run pytest evals/ -v
```

Or use scripts:
```bash
uv run evals
uv run test
```

Notes:
- Evals call live Vertex models for response generation and judging.
- This incurs API usage and requires credentials.

## Environment Variables
- `VERTEX_MODEL` (default `vertex_ai/gemini-2.0-flash-lite`)
- `VERTEX_ALLOW_GENERAL_KNOWLEDGE` (default `true`)
- `RETRIEVAL_TOP_K` (default `12`)
- `RETRIEVAL_CANDIDATE_K` (default `50`)
- `MAAJ_JUDGE_MODEL` (default `vertex_ai/gemini-2.0-flash-lite`)

## Notes on Answer Behavior
- Retrieval guides answers but does not force hard refusal on partial evidence.
- In-scope policy questions should return direct answers.
- Ticker-specific checks return auditable decision fields (`status`, `passed_rules`, `failed_rules`, `missing_inputs`, `effective_evaluation_point`).
- OOS/safety requests are blocked and redirected to legitimate methodology help.

## Deployment
Cloud hosting steps are intentionally deferred to the next phase.
