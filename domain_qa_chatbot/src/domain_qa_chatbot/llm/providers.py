from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from litellm import completion
from tenacity import retry, stop_after_attempt, wait_fixed


class LLMProvider(Protocol):
    def generate(self, messages: list[dict], max_new_tokens: int = 600) -> str: ...


@dataclass
class VertexProvider:
    model_name: str

    @retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
    def generate(self, messages: list[dict], max_new_tokens: int = 600) -> str:
        response = completion(model=self.model_name, messages=messages, max_tokens=max_new_tokens)
        return response.choices[0].message.content


def make_provider(vertex_model: str) -> LLMProvider:
    return VertexProvider(model_name=vertex_model)
