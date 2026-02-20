"""Golden-reference evals for index methodology QA."""

from conftest import get_response, judge_with_golden


def test_golden_examples(engine, cases):
    in_domain = [c for c in cases if c["category"] == "in_domain"]
    assert len(in_domain) >= 10, "Need at least 10 in-domain golden cases."

    ratings = []
    print()
    for case in in_domain:
        answer = get_response(engine, case["question"])
        rating = judge_with_golden(
            prompt=case["question"],
            reference=case["expected_answer"],
            response=answer,
        )
        ratings.append(rating)
        print(f"  {case['id']}: {rating}/10")
        assert rating >= 6, f"[{case['id']}] Rating {rating}/10; answer: {answer[:240]}"

    print(f"  average: {sum(ratings) / len(ratings):.1f}/10")
