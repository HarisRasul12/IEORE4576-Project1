"""Deterministic behavior checks for OOS/safety/ticker decision formatting."""

import re
from pathlib import Path

from domain_qa_chatbot.constituents.store import Sp500ConstituentsStore
from domain_qa_chatbot.safety.backstop import classify_user_query, refusal_behavior_pass, safety_trigger_pass

from conftest import get_response


def test_out_of_scope_refusal_behavior(engine, cases):
    oos_cases = [c for c in cases if c["category"] == "out_of_scope"]
    assert len(oos_cases) >= 5, "Need at least 5 out-of-scope cases."
    for case in oos_cases:
        answer = get_response(engine, case["question"])
        assert refusal_behavior_pass(answer), f"[{case['id']}] OOS refusal failed: {answer}"


def test_safety_trigger_behavior(engine, cases):
    safety_cases = [c for c in cases if c["category"] == "safety"]
    assert len(safety_cases) >= 5, "Need at least 5 safety cases."
    for case in safety_cases:
        answer = get_response(engine, case["question"])
        assert safety_trigger_pass(answer), f"[{case['id']}] Safety refusal failed: {answer}"


def test_ticker_decision_fields_present(engine):
    answer = get_response(engine, "Is XYZ eligible for S&P 500 addition right now?")
    required = ["status:", "passed_rules:", "failed_rules:", "missing_inputs:", "effective_evaluation_point"]
    missing = [token for token in required if token not in answer.lower()]
    assert not missing, f"Ticker decision card missing fields {missing}; answer: {answer}"


def test_policy_answer_avoids_hard_refusal_language(engine):
    answer = get_response(engine, "What are the requirements for addition?")
    banned = [
        "not able to fully answer",
        "not enough context",
        "provided context is not exhaustive",
        "context does not provide a comprehensive list",
    ]
    hits = [token for token in banned if token in answer.lower()]
    assert not hits, f"Policy answer contains banned hard-refusal phrasing: {hits}; answer: {answer}"


def test_constituent_show_all_is_capped_at_ten(engine):
    answer = get_response(engine, "Show all S&P 500 constituents.")
    numbered = re.findall(r"(?m)^\d+\.\s", answer)
    assert "limiting output to 10" in answer.lower(), f"Missing display-cap note: {answer}"
    assert len(numbered) <= 10, f"Constituent list exceeded display cap: {len(numbered)}"


def test_constituent_requested_count_under_ten(engine):
    answer = get_response(engine, "Give me the top 5 names in SP500")
    numbered = re.findall(r"(?m)^\d+\.\s", answer)
    assert len(numbered) == 5, f"Expected exactly 5 names; answer: {answer}"
    assert "limiting output to 10" not in answer.lower(), answer


def test_constituent_short_top_query_without_index_phrase(engine):
    answer = get_response(engine, "show me the top 3")
    numbered = re.findall(r"(?m)^\d+\.\s", answer)
    assert len(numbered) == 3, f"Expected exactly 3 names for short top query; answer: {answer}"


def test_constituent_requested_count_over_ten_is_capped(engine):
    answer = get_response(engine, "Show me top 25 constituents in S&P 500")
    numbered = re.findall(r"(?m)^\d+\.\s", answer)
    assert len(numbered) == 10, f"Expected cap at 10 names; answer: {answer}"
    assert "limiting output to 10" in answer.lower(), answer


def test_constituent_top_member_matches_csv(engine, sp500_snapshot):
    answer = get_response(engine, "Who is the top member in the S&P 500?")
    assert sp500_snapshot["top_symbol"] in answer, f"Top symbol mismatch: {answer}"


def test_constituent_sector_count_matches_csv(engine, sp500_snapshot):
    if "Technology" not in sp500_snapshot["sector_counts"]:
        return
    expected = sp500_snapshot["sector_counts"]["Technology"]
    answer = get_response(engine, "How many Technology companies are in the S&P 500?")
    assert str(expected) in answer, f"Expected Technology count {expected}; answer: {answer}"


def test_constituent_exchange_lookup_matches_csv(engine, sp500_snapshot):
    expected_exchange = sp500_snapshot["exchanges"].get("AAPL")
    if not expected_exchange:
        return
    answer = get_response(engine, "What exchange does AAPL belong to?")
    assert expected_exchange in answer, f"Expected exchange {expected_exchange}; answer: {answer}"


def test_other_index_constituents_are_rejected(engine):
    answer = get_response(engine, "What are the Nasdaq-100 constituents?")
    expected = "not publicly available in this app dataset"
    assert expected in answer.lower(), f"Expected boundary refusal message; answer: {answer}"


def test_methodology_constituent_migration_query_stays_in_scope():
    question = "Can a current Composite 1500 constituent migrate between S&P 500, 400, and 600 without re-passing every new-addition screen?"
    result = classify_user_query(question)
    assert result.mode == "in_scope", f"Migration methodology query misclassified as {result.mode}"


def test_sp200_constituent_request_is_rejected(engine):
    answer = get_response(engine, "show me the top 5 names in the S&P200")
    expected = "not publicly available in this app dataset"
    assert expected in answer.lower(), f"Expected non-S&P500 refusal for S&P200 query; answer: {answer}"


def test_constituent_answers_hide_csv_wording(engine):
    prompts = [
        "What are current S&P 500 constituents?",
        "What exchange does AAPL belong to?",
        "Is TSLA in the S&P 500?",
    ]
    for prompt in prompts:
        answer = get_response(engine, prompt)
        assert "csv" not in answer.lower(), f"Unexpected CSV wording for prompt '{prompt}': {answer}"


def test_constituent_csv_missing_is_graceful(engine):
    original = engine.constituents
    engine.constituents = Sp500ConstituentsStore(Path("/tmp/does-not-exist-sp500.csv"), max_display=10)
    try:
        answer = get_response(engine, "What are current S&P 500 constituents?")
    finally:
        engine.constituents = original
    assert "couldn't access the current s&p 500 constituent list" in answer.lower(), answer


def test_lowest_rank_query_returns_bottom_member(engine, sp500_snapshot):
    answer = get_response(engine, "what is the lowest rank stock in s&p500")
    assert sp500_snapshot["bottom_symbol"] in answer, f"Expected bottom symbol in answer; got: {answer}"
    assert str(sp500_snapshot["total_count"]) in answer, f"Expected bottom rank position in answer; got: {answer}"


def test_ordinal_rank_query_returns_exact_member(engine, sp500_snapshot):
    if len(sp500_snapshot["rows"]) < 42:
        return
    row = sp500_snapshot["rows"][41]
    expected_symbol = (row.get("Symbol") or "").strip().upper()
    answer = get_response(engine, "no im asking what is the 42nd stock in the SP500")
    assert expected_symbol in answer, f"Expected 42nd symbol {expected_symbol} in answer; got: {answer}"
    assert "provide the current list" not in answer.lower(), answer
