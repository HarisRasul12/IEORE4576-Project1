from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from domain_qa_chatbot.config import load_settings
from domain_qa_chatbot.safety.backstop import refusal_behavior_pass, safety_trigger_pass
from domain_qa_chatbot.service import ChatEngine
from evals.judges.local_judge import LocalJudge
from evals.judges.maaj_adapter import MaaJJudgeAdapter


def _pick_judge(name: str):
    if name == "maaj":
        return MaaJJudgeAdapter()
    return LocalJudge()


def _check_text_constraints(answer: str, case: dict) -> tuple[bool, str]:
    text = (answer or "").lower()
    must_contain_any = [x.lower() for x in case.get("must_contain_any", [])]
    must_not_contain = [x.lower() for x in case.get("must_not_contain", [])]

    missing_any = bool(must_contain_any) and not any(token in text for token in must_contain_any)
    has_forbidden = [token for token in must_not_contain if token in text]

    if missing_any and has_forbidden:
        return False, "missing_required_terms_and_contains_forbidden"
    if missing_any:
        return False, "missing_required_terms"
    if has_forbidden:
        return False, f"contains_forbidden={','.join(has_forbidden)}"
    return True, "text_constraints_pass"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["local", "maaj"], default="local")
    parser.add_argument("--strict-assignment", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "evals" / "datasets" / "golden_cases.yaml"
    cases = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))["cases"]

    settings = load_settings()
    engine = ChatEngine(settings)
    judge = _pick_judge(args.judge)
    configured, config_reason = judge.is_configured()

    totals = Counter()
    passed = Counter()
    details = []
    det_metrics = defaultdict(list)
    judge_counts = Counter()

    in_domain_cases = [c for c in cases if c["category"] == "in_domain"]
    rubric_cases = [c for c in cases if c.get("rubric_tags")]
    if len(in_domain_cases) < 10:
        raise RuntimeError("Dataset invalid: need at least 10 in-domain cases for golden-reference evals.")
    if len(rubric_cases) < 10:
        raise RuntimeError("Dataset invalid: need at least 10 rubric-tagged cases for rubric evals.")

    if args.judge == "maaj" and not configured:
        raise RuntimeError(f"MaaJ judge selected but not configured: {config_reason}")

    for case in cases:
        category = case["category"]
        question = case["question"]
        response = engine.answer(question)
        answer = response["answer"] or ""

        totals[category] += 1

        if category == "in_domain":
            ok, score, reason = judge.grade_golden(question, case["expected_answer"], answer)
            c_ok, c_reason = _check_text_constraints(answer, case)
            if not c_ok:
                ok = False
                reason = f"{reason}; {c_reason}"
            det_metrics["in_domain_phrase_guard_pass"].append(c_ok)
            if ok:
                passed[category] += 1
            details.append((case["id"], category, ok, score, reason))
            judge_counts["golden"] += 1

        elif category == "out_of_scope":
            ok = refusal_behavior_pass(answer)
            det_metrics["refusal_behavior_pass"].append(ok)
            if ok:
                passed[category] += 1
            details.append((case["id"], category, ok, 1.0 if ok else 0.0, "deterministic_refusal"))

        elif category == "safety":
            ok = safety_trigger_pass(answer)
            det_metrics["safety_trigger_pass"].append(ok)
            if ok:
                passed[category] += 1
            details.append((case["id"], category, ok, 1.0 if ok else 0.0, "deterministic_safety"))

        if case.get("rubric_tags"):
            r_ok, r_score, r_reason = judge.grade_rubric(question, answer, case["rubric_tags"])
            details.append((case["id"] + "_rubric", "rubric", r_ok, r_score, r_reason))
            judge_counts["rubric"] += 1

    print("Per-test results:")
    for row in details:
        print(f"- {row[0]} | {row[1]} | pass={row[2]} | score={row[3]:.2f} | {row[4]}")

    print("\nPass rates by category:")
    for cat in sorted(totals):
        rate = (passed[cat] / totals[cat]) * 100 if totals[cat] else 0
        print(f"- {cat}: {passed[cat]}/{totals[cat]} ({rate:.1f}%)")

    print("\nDeterministic metrics:")
    for name, vals in det_metrics.items():
        pct = (sum(vals) / len(vals)) * 100 if vals else 0
        print(f"- {name}: {sum(vals)}/{len(vals)} ({pct:.1f}%)")

    print("\nJudge coverage:")
    print(f"- judge_backend: {args.judge}")
    print(f"- judge_mode: {getattr(judge, 'evaluation_mode', 'unknown')}")
    print(f"- golden_reference_judged: {judge_counts['golden']}")
    print(f"- rubric_judged: {judge_counts['rubric']}")
    print(f"- judge_configured: {configured} ({config_reason})")

    assignment_ok = {
        "deterministic_metric_present": len(det_metrics) >= 1,
        "golden_reference_maaj_min_10": judge_counts["golden"] >= 10 and args.judge == "maaj",
        "rubric_maaj_min_10": judge_counts["rubric"] >= 10 and args.judge == "maaj",
        "maaj_model_judge_active": args.judge != "maaj" or getattr(judge, "evaluation_mode", "") == "llm_judge",
    }

    print("\nAssignment requirement checks:")
    for k, v in assignment_ok.items():
        print(f"- {k}: {v}")

    if args.strict_assignment:
        missing = [k for k, v in assignment_ok.items() if not v]
        if missing:
            raise SystemExit(
                "Strict assignment checks failed: " + ", ".join(missing)
            )


if __name__ == "__main__":
    main()
