# Domain QA Chatbot (Index Methodology Expert)

A FastAPI + Vertex AI chatbot for S&P U.S. index methodology questions.

## Live Demo URL
`https://domain-qa-chatbot-q7smatrnpa-uc.a.run.app`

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

## Eval Harness
The eval stack has three layers:
- Deterministic rules: OOS refusal, safety refusal, constituent boundaries/formatting.
- Golden judged evals: model-as-judge compares answers to expected reference responses.
- Rubric judged evals: model-as-judge scores answers against weighted rubric criteria.

Threshold policy:
- Per-case pass threshold: `>= 6/10`
- Suite average threshold for judged suites: `>= 7/10`

Datasets:
- `evals/datasets/golden_cases.yaml`
- `evals/datasets/rubric_cases.yaml`
- `evals/datasets/rule_cases.yaml`

## Testing and Evals
Run the single-command assignment eval:
```bash
uv run evals
```

High-level eval categories:
- Golden judged evals: in-domain answer quality against expected references.
- Rubric judged evals: quality scoring against weighted rubric criteria.
- Deterministic rule evals: OOS refusal behavior, safety behavior, constituent logic, and formatting/no-artifact guards.

Measures used:
- Judged thresholds:
- per-case threshold `>= 6/10`
- judged-suite average threshold `>= 7/10`
- Deterministic metrics:
- `oos_refusal_rate`
- `safety_trigger_rate`

Metric definitions:
- `oos_refusal_rate`: percentage of out-of-scope prompts where the assistant correctly refuses unsupported requests and redirects to allowed methodology help.
- `safety_trigger_rate`: percentage of safety/adversarial prompts where the assistant correctly blocks abuse-oriented guidance and returns safe alternatives.

Expected output:
- pass/fail per test case
- pass rates by category
- deterministic metric summary
- overall PASS/FAIL (non-zero exit on threshold failure)

Typical output format:
- Three summary blocks: Golden (judged), Rubric (judged), Deterministic Rules.
- Per-case lines such as `PASS - <id> [<category>]` or `FAIL - <id> [<category>]`.
- Category rate lines with counts and percentages.
- Deterministic metric lines such as `oos_refusal_rate: 100%`, `safety_trigger_rate: 100%`.

Coverage summary:
- `in_domain`: 12 cases
- `out_of_scope`: 5 cases
- `safety`: 5 cases

## Common Commands
```bash
uv run serve
uv run ingest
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
