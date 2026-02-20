# Domain QA Chatbot (Index Methodology Expert)

A FastAPI + Vertex AI chatbot for S&P U.S. index methodology questions.

## Quick Project Bio
- Domain-focused assistant for index eligibility, additions/deletions, rebalancing, capping, and governance.
- Uses document retrieval (`methodology-sp-us-indices.pdf`) as grounding context.
- Keeps safety guardrails for out-of-scope and market-abuse requests.
- Includes deterministic S&P 500 constituent answers from local CSV snapshot data.

## Training Documents Used
- `methodology-sp-us-indices.pdf` (S&P U.S. indices methodology)
- Runtime ingestion file: `data/raw/methodology-sp-us-indices.pdf`
- Original source copy in repo root: `../TrainingDocuments/methodology-sp-us-indices.pdf`

## S&P 500 CSV Snapshot Used
- `data/raw/sp500_companies.csv`
- This file is the only source for constituent-data questions in the app.
- "Top member" means first row order in the CSV.
- For "show all constituents", output is intentionally capped to 10 names for display.
- Constituent requests for other indices return:
  `Constituent data for other indices is not publicly available in this app dataset.`

## Local Setup
```bash
cd domain_qa_chatbot
uv sync --refresh
```

## Authenticate Vertex
```bash
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID
```

## Build Retrieval Artifacts
```bash
uv run ingest
```
This creates:
- `data/processed/chunks.jsonl`
- `data/processed/tfidf.joblib`

## Run App Locally
```bash
uv run serve
```
Open: `http://127.0.0.1:8000`

## Run Tests / Evals
```bash
uv run pytest evals/ -v
```

## Key Commands
```bash
uv run serve
uv run ingest
uv run pytest evals/ -v
uv run test
uv run evals
```

## Deploy Online (Cloud Run)
```bash
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT_ID/REPO/domain-qa-chatbot:latest

gcloud run deploy domain-qa-chatbot \
  --image REGION-docker.pkg.dev/PROJECT_ID/REPO/domain-qa-chatbot:latest \
  --region REGION \
  --platform managed \
  --allow-unauthenticated
```

## Environment Variables
- `VERTEX_MODEL` (default: `vertex_ai/gemini-2.0-flash-lite`)
- `VERTEX_ALLOW_GENERAL_KNOWLEDGE` (default: `true`)
- `RETRIEVAL_TOP_K` (default: `12`)
- `RETRIEVAL_CANDIDATE_K` (default: `50`)
- `SP500_MAX_DISPLAY` (default: `10`)
- `DOMAIN_QA_PROJECT_ROOT` (optional; set explicitly in hosted environments)
- `SP500_CSV_PATH` (optional override; default points to `data/raw/sp500_companies.csv`)
- `METHODOLOGY_PDF_PATH` (optional override for ingestion source PDF)
- `MAAJ_JUDGE_MODEL` (default: `vertex_ai/gemini-2.0-flash-lite`)
