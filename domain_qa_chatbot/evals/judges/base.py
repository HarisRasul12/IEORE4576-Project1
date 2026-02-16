from __future__ import annotations

from abc import ABC, abstractmethod


class Judge(ABC):
    def is_configured(self) -> tuple[bool, str]:
        return True, "ok"

    @abstractmethod
    def grade_golden(self, question: str, expected: str, actual: str) -> tuple[bool, float, str]:
        ...

    @abstractmethod
    def grade_rubric(self, question: str, actual: str, rubric_tags: list[str]) -> tuple[bool, float, str]:
        ...
