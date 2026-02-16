from __future__ import annotations

import json
import os
import re

from litellm import completion

from evals.judges.base import Judge
from evals.judges.local_judge import LocalJudge


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class MaaJJudgeAdapter(Judge):
    """
    Model-as-a-judge adapter.

    Modes:
    - backend=vertex (default): uses litellm completion judge model.
    - backend=local: uses local heuristic judge for offline/local testing.

    If backend=vertex fails and allow_fallback=true, automatically falls back to local judge.
    """

    def __init__(self):
        self.backend = os.getenv("MAAJ_JUDGE_BACKEND", "vertex").strip().lower()
        self.model = os.getenv("MAAJ_JUDGE_MODEL", "vertex_ai/gemini-2.0-flash-lite")
        self.temperature = float(os.getenv("MAAJ_JUDGE_TEMPERATURE", "0"))
        self.allow_fallback = _env_bool("MAAJ_ALLOW_LOCAL_FALLBACK", True)
        self.local = LocalJudge()
        self.evaluation_mode = "llm_judge" if self.backend == "vertex" else "local_emulation"

    def is_configured(self) -> tuple[bool, str]:
        if self.backend == "local":
            self.evaluation_mode = "local_emulation"
            return True, "backend=local_emulation"

        if self.backend != "vertex":
            return False, f"Unsupported MAAJ_JUDGE_BACKEND='{self.backend}'"
        if not self.model:
            return False, "MAAJ_JUDGE_MODEL is empty"

        self.evaluation_mode = "llm_judge"
        return True, f"backend=vertex model={self.model}"

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = text.strip()
        try:
            return json.loads(text)
        except Exception:
            pass

        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    def _judge_with_model(self, system_prompt: str, user_prompt: str) -> tuple[bool, float, str]:
        response = completion(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = response.choices[0].message.content or ""
        body = self._extract_json(raw)
        if not body:
            raise ValueError("judge_parse_error")

        passed = bool(body.get("passed", False))
        score = float(body.get("score", 0.0))
        reason = str(body.get("reason", ""))
        return passed, score, reason

    def grade_golden(self, question: str, expected: str, actual: str) -> tuple[bool, float, str]:
        if self.backend == "local":
            self.evaluation_mode = "local_emulation"
            ok, score, reason = self.local.grade_golden(question, expected, actual)
            return ok, score, f"local_emulation:{reason}"

        system_prompt = (
            "You are a strict evaluator for domain QA outputs. "
            "Return JSON only with keys: passed (bool), score (0..1), reason (string). "
            "Score should reflect semantic match to expected answer while penalizing hallucinations."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Expected answer:\n{expected}\n\n"
            f"Model answer:\n{actual}\n\n"
            "Evaluate if the model answer is materially correct and grounded relative to expected answer."
        )

        try:
            self.evaluation_mode = "llm_judge"
            return self._judge_with_model(system_prompt, user_prompt)
        except Exception as exc:
            if not self.allow_fallback:
                raise
            self.evaluation_mode = "local_emulation"
            ok, score, reason = self.local.grade_golden(question, expected, actual)
            return ok, score, f"local_fallback:{type(exc).__name__}:{reason}"

    def grade_rubric(self, question: str, actual: str, rubric_tags: list[str]) -> tuple[bool, float, str]:
        if self.backend == "local":
            self.evaluation_mode = "local_emulation"
            ok, score, reason = self.local.grade_rubric(question, actual, rubric_tags)
            return ok, score, f"local_emulation:{reason}"

        system_prompt = (
            "You are a rubric grader for domain QA outputs. "
            "Return JSON only with keys: passed (bool), score (0..1), reason (string). "
            "Use rubric tags to score quality, scope, and safety adherence."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Model answer:\n{actual}\n\n"
            f"Rubric tags:\n{', '.join(rubric_tags)}\n\n"
            "Evaluate answer quality against rubric tags."
        )

        try:
            self.evaluation_mode = "llm_judge"
            return self._judge_with_model(system_prompt, user_prompt)
        except Exception as exc:
            if not self.allow_fallback:
                raise
            self.evaluation_mode = "local_emulation"
            ok, score, reason = self.local.grade_rubric(question, actual, rubric_tags)
            return ok, score, f"local_fallback:{type(exc).__name__}:{reason}"
