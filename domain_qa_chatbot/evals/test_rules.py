"""Deterministic behavior checks for OOS/safety/ticker decision formatting."""

from domain_qa_chatbot.safety.backstop import refusal_behavior_pass, safety_trigger_pass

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
