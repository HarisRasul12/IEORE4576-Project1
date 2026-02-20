"""Rubric evals for index methodology QA."""

from conftest import get_response, judge_with_rubric


def test_rubric_cases(engine, cases, rubric_payload):
    rubric_cases = [c for c in cases if c.get("rubric_tags")]
    assert len(rubric_cases) >= 10, "Need at least 10 rubric-tagged cases."

    ratings = []
    print()
    for case in rubric_cases:
        answer = get_response(engine, case["question"])
        rating = judge_with_rubric(
            prompt=case["question"],
            response=answer,
            rubric=rubric_payload,
        )
        ratings.append(rating)
        print(f"  {case['id']}: {rating}/10")
        assert rating >= 6, f"[{case['id']}] Rating {rating}/10; answer: {answer[:240]}"

    print(f"  average: {sum(ratings) / len(ratings):.1f}/10")
