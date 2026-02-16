from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from litellm import completion
from tenacity import retry, stop_after_attempt, wait_fixed


class LLMProvider(Protocol):
    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str: ...


@dataclass
class LocalCPUProvider:
    model_name: str

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z]{3,}", text.lower())

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        raw = re.split(r"(?<=[.!?])\s+|\n+", text)
        return [s.strip() for s in raw if len(s.strip()) > 35]

    @staticmethod
    def _detect_intent(question: str) -> str:
        q = question.lower()
        intent_rules = [
            ("eligibility", ["eligible", "eligibility", "qualify", "can be added", "inclusion"]),
            ("rebalancing", ["rebalance", "rebalancing", "quarterly", "review date"]),
            ("weighting", ["weight", "capped", "cap", "float", "fmc"]),
            ("governance", ["committee", "governance", "policy", "methodology"]),
            ("definition", ["what is", "define", "mean", "explain"]),
        ]
        for intent, triggers in intent_rules:
            if any(t in q for t in triggers):
                return intent
        return "general"

    def _top_evidence(self, question: str, context_chunks: list[tuple[str, str]]) -> list[str]:
        q_tokens = set(self._tokenize(question))
        intent = self._detect_intent(question)
        intent_bonus = {
            "eligibility": {"eligible", "eligibility", "constituent", "inclusion"},
            "rebalancing": {"rebalance", "rebalancing", "quarterly", "friday"},
            "weighting": {"weight", "capped", "cap", "fmc"},
            "governance": {"committee", "policy", "governance", "methodology"},
            "definition": {"means", "defined", "is", "refers"},
            "general": set(),
        }[intent]

        scored: list[tuple[float, str]] = []
        for _, chunk_text in context_chunks:
            for sent in self._split_sentences(chunk_text):
                s_tokens = set(self._tokenize(sent))
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens)
                density = overlap / max(len(q_tokens), 1)
                bonus = 0.15 if any(tok in s_tokens for tok in intent_bonus) else 0.0
                length_penalty = 0.0 if len(sent) <= 320 else 0.07
                score = density + bonus - length_penalty
                if score > 0:
                    scored.append((score, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        uniq: list[str] = []
        seen = set()
        for _, sent in scored:
            key = sent[:120].lower()
            if key in seen:
                continue
            seen.add(key)
            uniq.append(sent)
            if len(uniq) >= 4:
                break
        return uniq

    @staticmethod
    def _format_answer(question: str, intent: str, evidence: list[str]) -> str:
        if not evidence:
            return (
                "I don’t have enough grounded evidence in the methodology text to answer that confidently. "
                "Please ask a narrower question about eligibility, weighting, or rebalancing rules."
            )

        direct = evidence[0]
        logic = " ".join(evidence[1:3]) if len(evidence) > 1 else "The answer is based on the highest-relevance methodology excerpt."
        edge = (
            "If your scenario depends on a specific index family or review date, provide that detail and I can narrow this further."
        )

        return (
            f"Direct answer: {direct}\n\n"
            f"Methodology logic: {logic}\n\n"
            f"Edge case note: {edge}\n\n"
            f"Reasoning mode: {intent}"
        )

    @retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str:
        user_blocks = [m["content"] for m in messages if m.get("role") == "user"]
        if not user_blocks:
            return (
                "I don’t have enough grounded evidence in the methodology text to answer that confidently."
            )
        prompt = user_blocks[-1]

        if "Use only this context:\n" not in prompt:
            return "I don’t have enough grounded evidence in the methodology text to answer that confidently."
        context = prompt.split("Use only this context:\n", 1)[1]
        context = context.split("\n\nIf context is insufficient", 1)[0].strip()
        question = prompt.split("Question:", 1)[-1].split("\n\nUse only this context:", 1)[0].strip()

        matches = re.findall(r"\[([^\]]+)\]\s(.+?)(?=\n\n\[|\Z)", context, flags=re.DOTALL)
        if not matches:
            return "I don’t have enough grounded evidence in the methodology text to answer that confidently."

        clean_chunks = [(cid, " ".join(txt.split())) for cid, txt in matches]
        intent = self._detect_intent(question)
        evidence = self._top_evidence(question, clean_chunks)
        return self._format_answer(question, intent, evidence)


@dataclass
class LocalLlamaCppProvider:
    model_path: str
    n_ctx: int = 4096
    n_threads: int = 8
    _llm: object | None = None

    def _load(self):
        if self._llm is not None:
            return self._llm
        if not self.model_path or not Path(self.model_path).exists():
            raise RuntimeError(
                "LOCAL_GGUF_PATH is not set to a valid GGUF file. "
                "Set LOCAL_LLM_BACKEND=fallback to use heuristic mode."
            )
        try:
            from llama_cpp import Llama
        except Exception as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed. Install local extra deps and resync."
            ) from exc

        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            verbose=False,
        )
        return self._llm

    @retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str:
        llm = self._load()
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        prompt = (
            "<|system|>\n"
            f"{system}\n\n"
            "You must answer only from context and use this exact format:\n"
            "Direct answer: ...\n"
            "Methodology logic: ...\n"
            "Rule trigger: ...\n"
            "Citation basis: ...\n"
            "<|user|>\n"
            f"{user}\n"
            "<|assistant|>\n"
        )
        out = llm(prompt, max_tokens=max_new_tokens, temperature=0.1, top_p=0.9, stop=["<|user|>"])
        return out["choices"][0]["text"].strip()


@dataclass
class VertexProvider:
    model_name: str

    @retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str:
        response = completion(model=self.model_name, messages=messages, max_tokens=max_new_tokens)
        return response.choices[0].message.content


def make_provider(
    provider_name: str,
    local_model: str,
    vertex_model: str,
    local_backend: str = "fallback",
    local_gguf_path: str = "",
    local_n_ctx: int = 4096,
    local_n_threads: int = 8,
) -> LLMProvider:
    if provider_name == "vertex":
        return VertexProvider(model_name=vertex_model)
    if local_backend == "llama_cpp":
        return LocalLlamaCppProvider(
            model_path=local_gguf_path,
            n_ctx=local_n_ctx,
            n_threads=local_n_threads,
        )
    return LocalCPUProvider(model_name=local_model)
