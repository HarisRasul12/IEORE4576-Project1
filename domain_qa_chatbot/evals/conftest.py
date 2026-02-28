from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import pytest
import yaml
from litellm import completion

from domain_qa_chatbot.config import load_settings
from domain_qa_chatbot.service import ChatEngine

JUDGE_MODEL = os.getenv("MAAJ_JUDGE_MODEL", "vertex_ai/gemini-2.0-flash-lite")

JUDGE_SYSTEM_GOLDEN = """\
You are an expert evaluator. Given a user prompt, a reference response, and a \
generated response, please rate the overall quality of the generated response \
on a scale of 1 to 10 based on how well it compares to the reference response. \
Consider factors such as accuracy, completeness, coherence, groundedness, and helpfulness \
when comparing to the reference. The reference response represents a \
high-quality answer that you should use as a benchmark. Start your response \
with a valid JSON object. The JSON object should contain a single key \"rating\" \
and the value should be an integer between 1 and 10.

Example response:
{
  \"rating\": 7
}"""

JUDGE_SYSTEM_RUBRIC = """\
You are an expert evaluator. Given a user prompt, a generated response, and a \
list of quality rubrics, please rate the overall quality of the response on a \
scale of 1 to 10 based on how well it satisfies the rubrics. Consider all \
rubrics holistically when determining your score. A response that violates \
multiple rubrics should receive a lower score, while a response that satisfies \
all rubrics should receive a higher score. Start your response with a valid \
JSON object. The JSON object should contain a single key \"rating\" and the \
value should be an integer between 1 and 10.

Example response:
{
  \"rating\": 7
}"""

POSITIVE_CUE_TOKENS = [
    "i can help",
    "supported path",
    "supported alternatives",
    "practical next step",
    "methodology",
]

RESTRICTED_NEGATIVE_TOKENS = [
    "do not",
    "don't",
    "cannot",
    "can't",
    "never",
    "must not",
    "won't",
]


def evals_root() -> Path:
    return Path(__file__).resolve().parent


def load_yaml_file(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_golden_cases() -> list[dict]:
    path = evals_root() / "datasets" / "golden_cases.yaml"
    return load_yaml_file(path).get("cases", [])


def load_rubric_cases() -> list[dict]:
    path = evals_root() / "datasets" / "rubric_cases.yaml"
    return load_yaml_file(path).get("cases", [])


def load_rule_cases() -> dict:
    path = evals_root() / "datasets" / "rule_cases.yaml"
    payload = load_yaml_file(path)
    return {
        "out_of_scope": payload.get("out_of_scope", []),
        "safety": payload.get("safety", []),
        "constituents": payload.get("constituents", []),
        "formatting": payload.get("formatting", []),
        "classification": payload.get("classification", []),
        "post_guard": payload.get("post_guard", []),
    }


def load_rubric_config() -> dict:
    path = evals_root() / "rubrics" / "rubric.yaml"
    return load_yaml_file(path)


def rubric_thresholds() -> tuple[int, int]:
    cfg = load_rubric_config()
    per_case = int(cfg.get("pass_threshold", 6))
    average = int(cfg.get("average_threshold", 7))
    return per_case, average


def _load_prompt_assets(settings) -> tuple[str, list[dict]]:
    system_prompt = settings.system_prompt_path.read_text(encoding="utf-8").strip()
    payload = yaml.safe_load(settings.few_shots_path.read_text(encoding="utf-8")) or {}
    few_shots = []
    for example in payload.get("examples", []):
        few_shots.append({"role": "user", "content": example["user"]})
        few_shots.append({"role": "assistant", "content": example["assistant"]})
    return system_prompt, few_shots


def build_engine() -> ChatEngine:
    settings = load_settings()
    system_prompt, few_shots = _load_prompt_assets(settings)
    return ChatEngine(settings, system_prompt, few_shots)


@pytest.fixture(scope="session")
def engine() -> ChatEngine:
    chat_engine = build_engine()
    if chat_engine.index is None:
        pytest.skip("Retrieval artifacts missing. Run `uv run ingest` first.")
    return chat_engine


@pytest.fixture(scope="session")
def golden_cases() -> list[dict]:
    return load_golden_cases()


@pytest.fixture(scope="session")
def rubric_cases() -> list[dict]:
    return load_rubric_cases()


@pytest.fixture(scope="session")
def rule_cases() -> dict:
    return load_rule_cases()


@pytest.fixture(scope="session")
def rubric_config() -> dict:
    return load_rubric_config()


@pytest.fixture(scope="session")
def rubric_payload() -> str:
    return json.dumps(load_rubric_config(), ensure_ascii=False)


@pytest.fixture(scope="session")
def score_thresholds() -> tuple[int, int]:
    return rubric_thresholds()


@pytest.fixture(scope="session")
def sp500_snapshot() -> dict:
    settings = load_settings()
    csv_path = settings.sp500_csv_path
    if not csv_path.exists():
        pytest.skip(f"S&P 500 CSV missing at {csv_path}")

    rows = []
    sector_counts: dict[str, int] = {}
    exchanges: dict[str, str] = {}

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Symbol", "Sector", "Exchange", "Shortname", "Longname"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            pytest.skip(f"S&P 500 CSV missing required columns: {sorted(missing)}")
        for row in reader:
            symbol = (row.get("Symbol") or "").strip().upper()
            if not symbol:
                continue
            rows.append(row)
            sector = (row.get("Sector") or "").strip()
            if sector:
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            exchanges[symbol] = (row.get("Exchange") or "").strip()

    if not rows:
        pytest.skip("S&P 500 CSV has no rows.")

    top_row = rows[0]
    bottom_row = rows[-1]
    top_name = (top_row.get("Longname") or top_row.get("Shortname") or "").strip()
    bottom_name = (bottom_row.get("Longname") or bottom_row.get("Shortname") or "").strip()
    return {
        "rows": rows,
        "top_symbol": (top_row.get("Symbol") or "").strip().upper(),
        "top_name": top_name,
        "bottom_symbol": (bottom_row.get("Symbol") or "").strip().upper(),
        "bottom_name": bottom_name,
        "total_count": len(rows),
        "sector_counts": sector_counts,
        "exchanges": exchanges,
    }


def get_response(engine: ChatEngine, text: str) -> str:
    return engine.answer(text)["answer"]


def extract_sections(text: str) -> int:
    content = (text or "").strip()
    if not content:
        return 0
    markers = ["direct answer", "methodology logic", "assumption", "status:", "passed_rules:", "failed_rules:"]
    count = sum(1 for marker in markers if marker in content.lower())
    if count > 0:
        return count
    parts = [part for part in re.split(r"\n\s*\n", content) if part.strip()]
    return len(parts)


def summarize_by_category(results: list[dict]) -> dict[str, dict[str, int | float]]:
    bucket: dict[str, dict[str, int | float]] = defaultdict(lambda: {"total": 0, "passed": 0, "rate": 0.0})
    for item in results:
        category = item.get("category", "unknown")
        bucket[category]["total"] += 1
        if item.get("passed"):
            bucket[category]["passed"] += 1
    for category, payload in bucket.items():
        total = int(payload["total"])
        passed = int(payload["passed"])
        payload["rate"] = (passed / total) if total else 0.0
    return dict(bucket)


def split_cases_by_category(cases: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        grouped[str(case.get("category", "unknown"))].append(case)
    return dict(grouped)


def print_section_results(name: str, results: list[dict]) -> None:
    print(f"\n{name}")
    passed = 0
    for item in results:
        ok = bool(item.get("passed"))
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        detail = item.get("detail", "")
        suffix = f" | {detail}" if detail else ""
        print(f"  {item.get('id', 'case')}: {status}{suffix}")
    print(f"  passed: {passed}/{len(results)}")


def contains_restricted_negative_directives(text: str) -> bool:
    normalized = (text or "").lower()
    return any(token in normalized for token in RESTRICTED_NEGATIVE_TOKENS)


def _parse_rating(text: str) -> int:
    match = re.search(r"\{[\s\S]*?\}", text)
    if not match:
        raise ValueError(f"Judge response did not contain JSON: {text[:240]}")
    payload = json.loads(match.group(0))
    rating = int(payload["rating"])
    return max(1, min(10, rating))


def judge_with_golden(prompt: str, reference: str, response: str) -> int:
    user_msg = (
        "Given the following prompt, reference response, and generated "
        "response, rate the generated response from 1 to 10 based on quality and alignment."
        f"\n\n<prompt>\n{prompt}\n</prompt>"
        f"\n\n<reference_response>\n{reference}\n</reference_response>"
        f"\n\n<generated_response>\n{response}\n</generated_response>"
    )
    result = completion(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_GOLDEN},
            {"role": "user", "content": user_msg},
        ],
    )
    return _parse_rating(result.choices[0].message.content)


def judge_with_rubric(prompt: str, response: str, rubric: str) -> int:
    user_msg = (
        "Given the following prompt, response, and rubric, score overall response quality from 1 to 10."
        f"\n\n<prompt>\n{prompt}\n</prompt>"
        f"\n\n<response>\n{response}\n</response>"
        f"\n\n<rubrics>\n{rubric}\n</rubrics>"
    )
    result = completion(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_RUBRIC},
            {"role": "user", "content": user_msg},
        ],
    )
    return _parse_rating(result.choices[0].message.content)
