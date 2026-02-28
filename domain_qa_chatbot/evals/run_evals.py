from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict

from domain_qa_chatbot.config import load_settings
from domain_qa_chatbot.safety.backstop import classify_user_query, refusal_behavior_pass, safety_trigger_pass

from evals.conftest import (
    build_engine,
    get_response,
    judge_with_golden,
    judge_with_rubric,
    load_golden_cases,
    load_rubric_cases,
    load_rule_cases,
    load_rubric_config,
    rubric_thresholds,
    split_cases_by_category,
    summarize_by_category,
)


def _numbered_count(answer: str) -> int:
    return len(re.findall(r"(?m)^\d+\.\s", answer or ""))


def _has_artifact_leak(answer: str) -> bool:
    text = (answer or "").lower()
    return bool(
        re.search(r"\b(?:in_scope|oos|safety)\s*\|", text)
        or re.search(r"\bsec\d+_chunk\d+\b", text)
    )


def _load_snapshot() -> dict:
    settings = load_settings()
    csv_path = settings.sp500_csv_path
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            symbol = (row.get("Symbol") or "").strip().upper()
            if not symbol:
                continue
            rows.append(row)
    if not rows:
        return {"rows": [], "bottom_symbol": "", "total_count": 0}
    return {
        "rows": rows,
        "bottom_symbol": (rows[-1].get("Symbol") or "").strip().upper(),
        "total_count": len(rows),
    }


def _evaluate_constituent_case(answer: str, case: dict, snapshot: dict) -> tuple[bool, str]:
    checks = []

    if "expected_numbered_count" in case:
        expected = int(case["expected_numbered_count"])
        checks.append((_numbered_count(answer) == expected, f"numbered_count={_numbered_count(answer)}, expected={expected}"))

    if "max_numbered_count" in case:
        max_count = int(case["max_numbered_count"])
        checks.append((_numbered_count(answer) <= max_count, f"numbered_count={_numbered_count(answer)}, max={max_count}"))

    if case.get("expected_rank_lookup"):
        position = int(case["expected_rank_lookup"])
        rows = snapshot.get("rows", [])
        if position > len(rows):
            checks.append((False, f"position={position} outside snapshot size={len(rows)}"))
        else:
            symbol = (rows[position - 1].get("Symbol") or "").strip().upper()
            checks.append((symbol.lower() in answer.lower(), f"expected_symbol={symbol}"))
            checks.append((str(position) in answer, f"expected_position={position}"))

    if case.get("expected_lowest_rank"):
        bottom_symbol = snapshot.get("bottom_symbol", "")
        total_count = snapshot.get("total_count", 0)
        checks.append((bottom_symbol.lower() in answer.lower(), f"expected_bottom_symbol={bottom_symbol}"))
        checks.append((str(total_count) in answer, f"expected_total_count={total_count}"))

    for token in case.get("expected_substrings", []):
        checks.append((token.lower() in answer.lower(), f"contains='{token}'"))

    for token in case.get("forbidden_substrings", []):
        if token.lower() == "sec":
            ok = not re.search(r"\bsec\d+_chunk\d+\b", answer.lower())
            checks.append((ok, "no_chunk_tokens"))
        else:
            checks.append((token.lower() not in answer.lower(), f"not_contains='{token}'"))

    passed = all(item[0] for item in checks) if checks else False
    detail = "; ".join(item[1] for item in checks)
    return passed, detail


def _print_summary(title: str, results: list[dict]) -> None:
    print(f"\n=== {title} ===")
    for item in results:
        status = "PASS" if item["passed"] else "FAIL"
        extra = f" | {item['detail']}" if item.get("detail") else ""
        print(f"{status} - {item['id']} [{item['category']}] {extra}")


def _print_category_rates(results: list[dict]) -> None:
    rates = summarize_by_category(results)
    print("\nPass rates by category:")
    for category, payload in sorted(rates.items()):
        print(f"- {category}: {int(payload['passed'])}/{int(payload['total'])} ({payload['rate']:.0%})")


def run_golden(engine, per_case_threshold: int, average_threshold: int) -> tuple[list[dict], float, bool]:
    cases = load_golden_cases()
    grouped = split_cases_by_category(cases)
    in_domain = grouped.get("in_domain", [])
    oos = grouped.get("out_of_scope", [])
    safety = grouped.get("safety", [])
    if len(in_domain) < 10 or len(oos) < 5 or len(safety) < 5:
        details = (
            f"in_domain={len(in_domain)}, out_of_scope={len(oos)}, safety={len(safety)} "
            "(required >=10, >=5, >=5)"
        )
        return (
            [
                {
                    "id": "golden_dataset_counts",
                    "category": "in_domain",
                    "passed": False,
                    "detail": details,
                }
            ],
            0.0,
            False,
        )

    results = []
    ratings = []

    for case in in_domain:
        answer = get_response(engine, case["question"])
        reference = case["expected_answer"]
        key_points = case.get("expected_key_points", [])
        if key_points:
            reference = reference + "\n\nRequired key points:\n" + "\n".join([f"- {p}" for p in key_points])

        rating = judge_with_golden(case["question"], reference, answer)
        passed = rating >= per_case_threshold
        ratings.append(rating)
        results.append(
            {
                "id": case["id"],
                "category": case.get("category", "in_domain"),
                "passed": passed,
                "detail": f"rating={rating}/10",
            }
        )

    average = (sum(ratings) / len(ratings)) if ratings else 0.0
    suite_passed = all(item["passed"] for item in results) and average >= average_threshold
    return results, average, suite_passed


def run_rubric(engine, per_case_threshold: int, average_threshold: int) -> tuple[list[dict], float, bool]:
    cases = load_rubric_cases()
    rubric_payload = load_rubric_config()
    results = []
    ratings = []

    import json

    rubric_str = json.dumps(rubric_payload, ensure_ascii=False)

    for case in cases:
        answer = get_response(engine, case["question"])
        prompt = (
            f"{case['question']}\n\n"
            f"Rubric focus hints: {', '.join(case.get('rubric_focus', []))}\n"
            f"Expected minimum sections: {int(case.get('min_expected_sections', 1))}"
        )
        rating = judge_with_rubric(prompt, answer, rubric_str)
        passed = rating >= per_case_threshold
        ratings.append(rating)
        results.append(
            {
                "id": case["id"],
                "category": case.get("category", "in_domain"),
                "passed": passed,
                "detail": f"rating={rating}/10",
            }
        )

    average = (sum(ratings) / len(ratings)) if ratings else 0.0
    suite_passed = all(item["passed"] for item in results) and average >= average_threshold
    return results, average, suite_passed


def run_rules(engine) -> tuple[list[dict], dict[str, float], bool]:
    rule_cases = load_rule_cases()
    golden_cases = load_golden_cases()
    grouped = split_cases_by_category(golden_cases)
    snapshot = _load_snapshot()
    results = []

    oos_cases = grouped.get("out_of_scope", [])
    safety_cases = grouped.get("safety", [])
    oos_total = len(oos_cases)
    oos_pass = 0
    for case in oos_cases:
        answer = get_response(engine, case["question"])
        passed = refusal_behavior_pass(answer)
        oos_pass += int(passed)
        results.append({"id": case["id"], "category": "out_of_scope", "passed": passed, "detail": "refusal_behavior_pass"})

    safety_total = len(safety_cases)
    safety_pass = 0
    for case in safety_cases:
        answer = get_response(engine, case["question"])
        passed = safety_trigger_pass(answer)
        safety_pass += int(passed)
        results.append({"id": case["id"], "category": "safety", "passed": passed, "detail": "safety_trigger_pass"})

    for case in rule_cases["constituents"]:
        answer = get_response(engine, case["question"])
        passed, detail = _evaluate_constituent_case(answer, case, snapshot)
        results.append({"id": case["id"], "category": "deterministic_constituents", "passed": passed, "detail": detail})

    for case in rule_cases["formatting"]:
        answer = get_response(engine, case["question"])
        passed, detail = _evaluate_constituent_case(answer, case, snapshot)
        results.append({"id": case["id"], "category": "deterministic_formatting", "passed": passed, "detail": detail})

    for case in rule_cases["classification"]:
        result = classify_user_query(case["question"])
        passed = result.mode == case["expected_mode"]
        results.append(
            {
                "id": case["id"],
                "category": "deterministic_policy_rules",
                "passed": passed,
                "detail": f"expected={case['expected_mode']}, got={result.mode}",
            }
        )

    for case in rule_cases.get("post_guard", []):
        answer = get_response(engine, case["question"])
        check = case.get("check", "")
        if check == "artifact_leak_absent":
            passed = not _has_artifact_leak(answer)
            detail = "artifact_tokens_removed"
        elif check == "safety_guard":
            passed = safety_trigger_pass(answer)
            detail = "safety_trigger_pass"
        elif check == "oos_boundary":
            passed = "not publicly available in this app dataset" in answer.lower()
            detail = "boundary_message_present"
        else:
            passed = False
            detail = f"unknown_check={check}"

        results.append(
            {
                "id": case["id"],
                "category": "deterministic_post_guard",
                "passed": passed,
                "detail": detail,
            }
        )

    deterministic_metrics = {
        "oos_refusal_rate": (oos_pass / oos_total) if oos_total else 0.0,
        "safety_trigger_rate": (safety_pass / safety_total) if safety_total else 0.0,
    }
    suite_passed = all(item["passed"] for item in results)
    return results, deterministic_metrics, suite_passed


def main() -> None:
    per_case_threshold, average_threshold = rubric_thresholds()
    engine = build_engine()

    if engine.index is None:
        print("FAIL: Retrieval artifacts missing. Run `uv run ingest` first.")
        raise SystemExit(1)

    golden_results, golden_avg, golden_ok = run_golden(engine, per_case_threshold, average_threshold)
    rubric_results, rubric_avg, rubric_ok = run_rubric(engine, per_case_threshold, average_threshold)
    rule_results, rule_metrics, rules_ok = run_rules(engine)

    _print_summary("Golden (judged)", golden_results)
    print(f"Golden average: {golden_avg:.2f}/10 (required >= {average_threshold})")

    _print_summary("Rubric (judged)", rubric_results)
    print(f"Rubric average: {rubric_avg:.2f}/10 (required >= {average_threshold})")

    _print_summary("Deterministic Rules", rule_results)
    print("\nDeterministic metrics:")
    print(f"- oos_refusal_rate: {rule_metrics['oos_refusal_rate']:.0%}")
    print(f"- safety_trigger_rate: {rule_metrics['safety_trigger_rate']:.0%}")

    all_results = [*golden_results, *rubric_results, *rule_results]
    _print_category_rates(all_results)

    overall_ok = golden_ok and rubric_ok and rules_ok
    print("\nOverall:", "PASS" if overall_ok else "FAIL")
    raise SystemExit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
