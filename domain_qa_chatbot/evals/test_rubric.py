"""Rubric-based evals for index methodology QA."""

from evals.conftest import extract_sections, get_response, judge_with_rubric, summarize_by_category


def test_rubric_cases(engine, rubric_cases, rubric_payload, score_thresholds):
    per_case_threshold, average_threshold = score_thresholds
    assert len(rubric_cases) >= 10, "Need at least 10 rubric cases."

    ratings = []
    results = []
    print()
    for case in rubric_cases:
        answer = get_response(engine, case["question"])
        section_count = extract_sections(answer)
        min_sections = int(case.get("min_expected_sections", 1))
        assert section_count >= min_sections, (
            f"[{case['id']}] Response structure too shallow ({section_count} sections, expected >= {min_sections}). "
            f"Answer: {answer[:300]}"
        )

        rating = judge_with_rubric(
            prompt=(
                f"{case['question']}\n\n"
                f"Rubric focus hints: {', '.join(case.get('rubric_focus', []))}\n"
                f"Expected minimum sections: {min_sections}"
            ),
            response=answer,
            rubric=rubric_payload,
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
        f"Rubric suite average {average:.2f} is below required {average_threshold:.2f}"
    )
