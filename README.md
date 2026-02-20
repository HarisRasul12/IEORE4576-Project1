# IEORE4576 Project 1

This repository contains a domain QA chatbot focused on **S&P U.S. index methodology**.

## Main App
- `domain_qa_chatbot/` (primary project)
- `strunk-white-chat/` (reference template used for structure/style)

## What the Chatbot Does
- Answers methodology questions using retrieved document context + model reasoning.
- Handles out-of-scope/safety requests (no stock picks, no market manipulation help).
- Supports evals with golden tests, rubric tests, and deterministic rule checks.

## Training Documents Used
- `methodology-sp-us-indices.pdf` (S&P U.S. index methodology source document)
- Canonical runtime copy: `domain_qa_chatbot/data/raw/methodology-sp-us-indices.pdf`
- Original project source copy: `TrainingDocuments/methodology-sp-us-indices.pdf`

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

## Run Tests
```bash
cd domain_qa_chatbot
uv run pytest evals/ -v
```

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

After deploy, open the Cloud Run service URL.
