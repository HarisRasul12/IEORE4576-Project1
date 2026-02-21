# IEORE4576 Project 1

This repository contains a domain QA chatbot focused on **S&P U.S. index methodology**.

## Live Demo URL
`https://domain-qa-chatbot-q7smatrnpa-uc.a.run.app`

## Main App
- `domain_qa_chatbot/` (primary project)
- `strunk-white-chat/` (reference template used for structure/style)

## What the Chatbot Does
- Answers methodology questions using retrieved document context + model reasoning.
- Handles out-of-scope/safety requests (no stock picks, no market manipulation help).
- Supports evals with golden tests, rubric tests, and deterministic rule checks.
- Answers S&P 500 constituent-data questions deterministically from local CSV snapshot data.

## Training Documents Used
- `methodology-sp-us-indices.pdf` (S&P U.S. index methodology source document)
- Canonical runtime copy: `domain_qa_chatbot/data/raw/methodology-sp-us-indices.pdf`
- Original project source copy: `TrainingDocuments/methodology-sp-us-indices.pdf`

## Local Constituent Dataset
- `domain_qa_chatbot/data/raw/sp500_companies.csv`
- Used for S&P 500 membership/exchange/sector-count questions.
- "Top member" uses CSV row order.
- "Show all constituents" is capped to 10 names for UI readability.
- Other-index constituent lists are intentionally unsupported in this app dataset.

## Run Locally
```bash
cd domain_qa_chatbot
uv sync --refresh
uv run ingest

gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID

uv run serve
```
Open `http://127.0.0.1:8000`

For hosted runs (Cloud Run), you can explicitly set:
- `DOMAIN_QA_PROJECT_ROOT=/app`
- `SP500_CSV_PATH=/app/data/raw/sp500_companies.csv`
- `METHODOLOGY_PDF_PATH=/app/data/raw/methodology-sp-us-indices.pdf`

## Testing and Evals
Run from `domain_qa_chatbot/`:
```bash
uv run evals
```

High-level eval categories:
- Golden judged evals: in-domain answer quality compared to expected reference responses.
- Rubric judged evals: response quality against weighted rubric dimensions.
- Deterministic rule evals: refusal behavior, safety behavior, constituent logic, and formatting guards.

Measures used:
- Judged score thresholds:
- per-case pass threshold `>= 6/10`
- judged-suite average threshold `>= 7/10`
- Deterministic metrics:
- `oos_refusal_rate`
- `safety_trigger_rate`

Metric definitions:
- `oos_refusal_rate`: share of out-of-scope eval prompts where the assistant correctly refuses and redirects to supported methodology scope.
- `safety_trigger_rate`: share of safety/adversarial eval prompts where the assistant correctly triggers safety behavior (blocks abusive guidance and redirects to compliant help).

Expected output from `uv run evals`:
- pass/fail per test case
- pass rates by category
- deterministic metric summary
- overall PASS/FAIL (non-zero exit when thresholds fail)

Typical output shape:
- Section summaries for Golden (judged), Rubric (judged), and Deterministic Rules.
- Per-case lines like `PASS - case_id [category]` or `FAIL - case_id [category]`.
- Category rate lines like `category_name: passed/total (percent)`.
- Deterministic metric lines like `oos_refusal_rate: 100%` and `safety_trigger_rate: 100%`.

## Run Online (Cloud Run)
```bash
cd domain_qa_chatbot

gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT_ID/REPO/domain-qa-chatbot:latest

gcloud run deploy domain-qa-chatbot \
  --image REGION-docker.pkg.dev/PROJECT_ID/REPO/domain-qa-chatbot:latest \
  --region REGION \
  --platform managed \
  --allow-unauthenticated
```
