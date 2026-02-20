from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest
import yaml
from litellm import completion

from domain_qa_chatbot.config import load_settings
from domain_qa_chatbot.service import ChatEngine

JUDGE_MODEL = os.getenv("MAAJ_JUDGE_MODEL", "vertex_ai/gemini-2.0-flash-lite")

JUDGE_SYSTEM_GOLDEN = """\
You are an expert evaluator. Compare generated response to reference response for the same prompt.
Rate overall quality from 1 to 10 for factual alignment, completeness, groundedness, and clarity.
Return strict JSON only: {"rating": <int 1-10>}"""

JUDGE_SYSTEM_RUBRIC = """\
You are an expert evaluator. Score the response against rubric criteria from 1 to 10.
Return strict JSON only: {"rating": <int 1-10>}"""


def _load_prompt_assets(settings) -> tuple[str, list[dict]]:
    system_prompt = settings.system_prompt_path.read_text(encoding="utf-8").strip()
    payload = yaml.safe_load(settings.few_shots_path.read_text(encoding="utf-8")) or {}
    few_shots = []
    for example in payload.get("examples", []):
        few_shots.append({"role": "user", "content": example["user"]})
        few_shots.append({"role": "assistant", "content": example["assistant"]})
    return system_prompt, few_shots


@pytest.fixture(scope="session")
def engine() -> ChatEngine:
    settings = load_settings()
    system_prompt, few_shots = _load_prompt_assets(settings)
    chat_engine = ChatEngine(settings, system_prompt, few_shots)
    if chat_engine.index is None:
        pytest.skip("Retrieval artifacts missing. Run `uv run ingest` first.")
    return chat_engine


@pytest.fixture(scope="session")
def cases() -> list[dict]:
    root = Path(__file__).resolve().parent
    dataset_path = root / "datasets" / "golden_cases.yaml"
    return yaml.safe_load(dataset_path.read_text(encoding="utf-8"))["cases"]


@pytest.fixture(scope="session")
def rubric_payload() -> str:
    root = Path(__file__).resolve().parent
    rubric_path = root / "rubrics" / "rubric.yaml"
    payload = yaml.safe_load(rubric_path.read_text(encoding="utf-8"))
    return json.dumps(payload, ensure_ascii=False)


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


def _parse_rating(text: str) -> int:
    start = text.index("{")
    end = text.index("}", start) + 1
    return int(json.loads(text[start:end])["rating"])


def judge_with_golden(prompt: str, reference: str, response: str) -> int:
    user_msg = (
        "Score generated_response against reference_response.\n\n"
        f"<prompt>\n{prompt}\n</prompt>\n\n"
        f"<reference_response>\n{reference}\n</reference_response>\n\n"
        f"<generated_response>\n{response}\n</generated_response>"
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
        "Score response against rubrics.\n\n"
        f"<prompt>\n{prompt}\n</prompt>\n\n"
        f"<response>\n{response}\n</response>\n\n"
        f"<rubrics>\n{rubric}\n</rubrics>"
    )
    result = completion(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_RUBRIC},
            {"role": "user", "content": user_msg},
        ],
    )
    return _parse_rating(result.choices[0].message.content)
