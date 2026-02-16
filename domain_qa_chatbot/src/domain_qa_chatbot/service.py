from __future__ import annotations

import re
import uuid
from pathlib import Path

import yaml

from domain_qa_chatbot.config import Settings
from domain_qa_chatbot.llm.providers import make_provider
from domain_qa_chatbot.retrieval.index import RetrievalIndex
from domain_qa_chatbot.safety.backstop import classify_user_query


class ChatEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.sessions: dict[str, list[dict]] = {}
        self.provider = make_provider(
            settings.provider,
            settings.local_model,
            settings.vertex_model,
            local_backend=settings.local_backend,
            local_gguf_path=settings.local_gguf_path,
            local_n_ctx=settings.local_n_ctx,
            local_n_threads=settings.local_n_threads,
        )
        self.index: RetrievalIndex | None = None
        try:
            self.index = RetrievalIndex.load(settings.chunks_path, settings.tfidf_path)
        except Exception:
            self.index = None
        self.system_prompt = settings.system_prompt_path.read_text(encoding="utf-8").strip()
        self.few_shots = self._load_few_shots(settings.few_shots_path)

    @staticmethod
    def _load_few_shots(path: Path) -> list[dict]:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        messages = []
        for ex in payload.get("examples", []):
            messages.append({"role": "user", "content": ex["user"]})
            messages.append({"role": "assistant", "content": ex["assistant"]})
        return messages

    def _build_messages(self, user_text: str, retrieved: list[tuple]) -> list[dict]:
        context = "\n\n".join([f"[{c.chunk_id}] {c.text}" for c, _ in retrieved])
        return [
            {"role": "system", "content": self.system_prompt},
            *self.few_shots,
            {
                "role": "user",
                "content": (
                    f"Question: {user_text}\n\n"
                    f"Use only this context:\n{context}\n\n"
                    "If context is insufficient, explicitly say so."
                ),
            },
        ]

    def _build_messages_vertex(self, user_text: str, retrieved: list[tuple]) -> list[dict]:
        context = "\n\n".join([f"[{c.chunk_id}] {c.text}" for c, _ in retrieved])
        knowledge_policy = (
            "If retrieved context is incomplete, you may supplement with general index-methodology knowledge. "
            "Any supplemental statements must be explicitly labeled as 'General knowledge'. "
            "Prioritize retrieved document evidence first."
            if self.settings.vertex_allow_general_knowledge
            else "Use only retrieved context as evidence and do not add external knowledge."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            *self.few_shots,
            {
                "role": "user",
                "content": (
                    f"Question: {user_text}\n\n"
                    "Use the provided methodology context as your primary reference. "
                    "You may reason beyond exact extractive phrasing, but do not fabricate rules.\n\n"
                    f"Reference context:\n{context}\n\n"
                    f"{knowledge_policy}\n\n"
                    "If evidence is partial, provide the closest supported answer first, "
                    "then briefly note uncertainty. Avoid hard refusal unless the question is out-of-scope or unsafe."
                ),
            },
        ]

    @staticmethod
    def _rewrite_query(user_text: str) -> str:
        q = user_text.strip()
        ql = q.lower()
        if "sp500" in ql or "s&p 500" in ql:
            return f"{q} Focus on S&P 500 eligibility, deletion, rebalancing, and maintenance rules."
        if "delist" in ql or "delisted" in ql:
            return f"{q} Emphasize index deletion criteria and maintenance treatment after delisting."
        if "add" in ql or "included" in ql:
            return f"{q} Emphasize eligibility, inclusion thresholds, and buffer rules."
        return q

    @staticmethod
    def _index_family_terms(user_text: str) -> list[str]:
        ql = user_text.lower()
        terms = []
        if "s&p 500" in ql or "sp500" in ql:
            terms += ["s&p 500", "sp 500"]
        if "midcap" in ql:
            terms.append("midcap")
        if "smallcap" in ql:
            terms.append("smallcap")
        if "dow" in ql:
            terms.append("dow")
        return terms

    @staticmethod
    def _groundedness(answer: str, retrieved: list[tuple]) -> float:
        if not answer or not retrieved:
            return 0.0
        answer_terms = set(re.findall(r"[a-zA-Z]{4,}", answer.lower()))
        evidence_text = " ".join(chunk.text for chunk, _ in retrieved).lower()
        if not answer_terms:
            return 0.0
        supported = sum(1 for t in answer_terms if t in evidence_text)
        return supported / len(answer_terms)

    def answer(self, message: str, session_id: str | None = None):
        sid = session_id or str(uuid.uuid4())
        is_vertex = self.settings.provider == "vertex"
        check = classify_user_query(message)
        if check.mode in {"oos", "safety"}:
            return {
                "answer": check.fallback_answer,
                "session_id": sid,
                "citations": [],
                "mode": check.mode,
            }

        if self.index is None:
            return {
                "answer": (
                    "Retrieval artifacts are not ready. Run `uv run ingest` first, then ask again."
                ),
                "session_id": sid,
                "citations": [],
                "mode": "in_scope",
            }

        retrieval_query = message if is_vertex else self._rewrite_query(message)
        retrieved = self.index.retrieve(
            retrieval_query,
            top_k=self.settings.top_k,
            candidate_k=self.settings.candidate_k,
        )

        # Keep strict heuristic routing only for local fallback modes.
        if not is_vertex:
            family_terms = self._index_family_terms(message)
            if family_terms:
                filtered = [
                    (c, s)
                    for c, s in retrieved
                    if any(term in c.text.lower() or term in c.section.lower() for term in family_terms)
                ]
                if filtered:
                    retrieved = filtered[: self.settings.top_k]

        messages = (
            self._build_messages_vertex(message, retrieved)
            if is_vertex
            else self._build_messages(retrieval_query, retrieved)
        )
        try:
            answer = self.provider.generate(messages)
        except Exception as exc:
            answer = (
                "The model provider is not available right now. "
                "If using Vertex, install google extras and authenticate ADC: "
                "`uv sync --refresh` then `gcloud auth application-default login`. "
                f"Details: {type(exc).__name__}"
            )

        # Groundedness gate is a local fallback guardrail; don't shackle Vertex synthesis quality.
        if not is_vertex:
            grounded_score = self._groundedness(answer, retrieved)
            top_retrieval_score = retrieved[0][1] if retrieved else 0.0
            if grounded_score < self.settings.grounded_min_score or top_retrieval_score < 0.08:
                answer = (
                    "I don’t have enough grounded evidence in the retrieved methodology context to answer that reliably. "
                    "Please ask a narrower question with an index family and rule type "
                    "(for example: S&P 500 deletion criteria after delisting)."
                )

        citations = [
            {"chunk_id": c.chunk_id, "score": round(s, 4), "section": c.section}
            for c, s in retrieved
        ]
        return {"answer": answer, "session_id": sid, "citations": citations, "mode": "in_scope"}

    def clear(self, session_id: str):
        self.sessions.pop(session_id, None)
