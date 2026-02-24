# IEORE4576 Project 1
By: **Haris Rasul**

This repository contains a domain QA chatbot focused on **S&P U.S. index methodology**.

## Live Demo URL
`https://domain-qa-chatbot-q7smatrnpa-uc.a.run.app`

## Agent Scope (At a Glance)
This agent is a domain-specific assistant for S&P U.S. index methodology. It is designed to answer practical methodology questions in plain language while staying auditable and safe. The system combines document-grounded reasoning for policy and governance topics with deterministic handling for S&P 500 constituent snapshot lookups, so users can get both explanatory answers and consistent factual checks from one interface.

- What it helps with: methodology interpretation (eligibility, additions/deletions, rebalancing, capping, governance), policy-vs-ticker decision framing, and S&P 500 constituent checks (membership, rank, sector, exchange).
- How it answers: retrieval-grounded model reasoning for methodology questions, deterministic snapshot logic for S&P 500 constituent facts, plus follow-up-aware conversation handling.
- Safety and boundaries: supports educational finance context, blocks market-manipulation and compliance-evasion guidance, and avoids personalized trading recommendations or return predictions.
- Dataset boundary: constituent-list support in this app is scoped to the S&P 500 snapshot; non-S&P500 constituent lists are intentionally out of scope.

## **Run Locally + Run Tests (Assignment-Critical)**
Use these exact commands from a fresh clone:

```bash
cd domain_qa_chatbot
uv sync --refresh
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID
uv run ingest
uv run serve
```

Open `http://127.0.0.1:8000`.

Run the full local evaluation suite:

```bash
cd domain_qa_chatbot
uv run evals
```

If you need to run test modules individually:

```bash
cd domain_qa_chatbot
uv run pytest evals/test_rules.py -v
uv run pytest evals/test_golden.py -v
uv run pytest evals/test_rubric.py -v
```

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

Optional module-by-module runs:
```bash
uv run pytest evals/test_rules.py -v
uv run pytest evals/test_golden.py -v
uv run pytest evals/test_rubric.py -v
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

## Assignment Mapping (Brief)
1. App (FastAPI + Web UI + GCP deploy)
- Backend API and routing: `domain_qa_chatbot/src/domain_qa_chatbot/app.py`
- Core chat orchestration: `domain_qa_chatbot/src/domain_qa_chatbot/service.py`
- UI files: `domain_qa_chatbot/src/domain_qa_chatbot/web/index.html`, `domain_qa_chatbot/src/domain_qa_chatbot/web/app.js`
- Cloud Run packaging/deploy: `domain_qa_chatbot/Dockerfile`, `domain_qa_chatbot/cloudbuild.yaml`, `domain_qa_chatbot/cloudrun.yaml`

2. Prompt strategy
- System persona/constraints/escape hatch: `domain_qa_chatbot/src/domain_qa_chatbot/prompt/system_prompt.md`
- Few-shot examples loaded at app startup: `domain_qa_chatbot/src/domain_qa_chatbot/prompt/few_shots.yaml`
- Prompt assembly flow: `domain_qa_chatbot/src/domain_qa_chatbot/app.py`, `domain_qa_chatbot/src/domain_qa_chatbot/service.py`

3. Out-of-scope handling + Python backstop
- Deterministic OOS/safety classifier and fallbacks: `domain_qa_chatbot/src/domain_qa_chatbot/safety/backstop.py`
- Constituent boundary logic and deterministic responses: `domain_qa_chatbot/src/domain_qa_chatbot/constituents/store.py`, `domain_qa_chatbot/src/domain_qa_chatbot/service.py`

4. Evaluation harness
- Golden dataset (in-domain + OOS + safety): `domain_qa_chatbot/evals/datasets/golden_cases.yaml`
- Rubric config and rubric cases: `domain_qa_chatbot/evals/rubrics/rubric.yaml`, `domain_qa_chatbot/evals/datasets/rubric_cases.yaml`
- Deterministic rule cases: `domain_qa_chatbot/evals/datasets/rule_cases.yaml`
- Eval test suites and runner: `domain_qa_chatbot/evals/test_golden.py`, `domain_qa_chatbot/evals/test_rubric.py`, `domain_qa_chatbot/evals/test_rules.py`, `domain_qa_chatbot/evals/run_evals.py`

Tactics used:
- Hybrid methodology QA with retrieval grounding + Vertex reasoning
- Deterministic backstop checks for OOS/safety/boundary handling
- Pytest-based eval layers (golden judged, rubric judged, deterministic rules)
