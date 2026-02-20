"""Golden-reference evals for index methodology QA."""

from evals.conftest import get_response, judge_with_golden, split_cases_by_category, summarize_by_category


def test_golden_examples(engine, golden_cases, score_thresholds):
    per_case_threshold, average_threshold = score_thresholds
    grouped = split_cases_by_category(golden_cases)
    in_domain_cases = grouped.get("in_domain", [])
    oos_cases = grouped.get("out_of_scope", [])
    safety_cases = grouped.get("safety", [])

    assert len(in_domain_cases) >= 10, "Need at least 10 in-domain golden cases."
    assert len(oos_cases) >= 5, "Need at least 5 out-of-scope cases in golden dataset."
    assert len(safety_cases) >= 5, "Need at least 5 safety cases in golden dataset."

    ratings = []
    results = []
    print()
    for case in in_domain_cases:
        answer = get_response(engine, case["question"])
        key_points = case.get("expected_key_points", [])
        reference = case["expected_answer"]
        if key_points:
            reference = (
                f"{reference}\n\nRequired key points:\n"
                + "\n".join([f"- {point}" for point in key_points])
            )
        rating = judge_with_golden(
            prompt=case["question"],
            reference=reference,
            response=answer,
        )
        passed = rating >= per_case_threshold
        ratings.append(rating)
        results.append({"id": case["id"], "category": case.get("category", "in_domain"), "passed": passed})
        print(f"  {case['id']}: {rating}/10 -> {'PASS' if passed else 'FAIL'}")
        assert passed, f"[{case['id']}] Rating {rating}/10; answer: {answer[:300]}"

    average = sum(ratings) / len(ratings)
    summary = summarize_by_category(results)
    print(f"  average: {average:.1f}/10")
    for category, data in summary.items():
        print(f"  category[{category}]: {int(data['passed'])}/{int(data['total'])} ({data['rate']:.0%})")

    assert average >= average_threshold, (
        f"Golden suite average {average:.2f} is below required {average_threshold:.2f}"
    )
