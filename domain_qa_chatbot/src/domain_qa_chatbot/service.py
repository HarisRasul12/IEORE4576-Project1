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

    @staticmethod
    def _is_add_delete_policy_query(text: str) -> bool:
        q = text.lower()
        has_add_delete = any(
            k in q
            for k in [
                "addition",
                "additions",
                "deletion",
                "deletions",
                "add rule",
                "delete rule",
                "inclusion criteria",
                "removal criteria",
                "requirements for addition",
                "deletion triggers",
            ]
        )
        has_decision = ChatEngine._is_ticker_decision_query(text)
        return has_add_delete and not has_decision

    @staticmethod
    def _is_ticker_decision_query(text: str) -> bool:
        q = text.lower()
        decision_signals = any(
            k in q
            for k in [
                "is this eligible",
                "is it eligible",
                "can be added",
                "can it be added",
                "should it be added",
                "should it be removed",
                "can it be removed",
                "eligible for s&p",
                "for s&p 500 addition",
                "for s&p 400 addition",
                "for s&p 600 addition",
                "deletion-triggered",
                "deletion triggered",
            ]
        )
        has_entity_token = bool(re.search(r"\b[A-Z]{1,5}\b", text)) or any(
            k in q for k in ["ticker", "company", "stock", "issuer"]
        )
        return decision_signals and has_entity_token

    @staticmethod
    def _contains_policy_refusal_language(answer: str) -> bool:
        t = answer.lower()
        bad_phrases = [
            "not able to fully answer",
            "not enough context",
            "context does not provide a comprehensive list",
            "provided context does not provide",
            "provided context is not exhaustive",
            "context is not exhaustive",
            "unable to fully answer",
            "cannot fully answer",
        ]
        return any(p in t for p in bad_phrases)

    @staticmethod
    def _soften_in_scope_refusal(answer: str) -> str:
        t = answer.strip()
        if not t:
            return t
        prefix = (
            "Here is the best supported summary based on the methodology rules and available evidence:\n\n"
        )
        return f"{prefix}{t}"

    @staticmethod
    def _policy_summary_template(user_text: str) -> str:
        q = user_text.lower()
        if "delet" in q and "add" not in q:
            return (
                "Deletion is triggered when a constituent no longer meets eligibility, is delisted "
                "(including moves to Pink Sheets/OTC Bulletin Board), or is impacted by merger/acquisition/"
                "restructuring events that invalidate index eligibility. The Index Committee can apply "
                "discretion for substantial violations, halted names, and deletion pricing when no achievable "
                "market price exists.\n\n"
                "Operationally, deletion announcements are governed by committee timing conventions, and removed "
                "names are generally subject to a one-year waiting period before re-screening."
            )
        return (
            "For additions, evaluate governance/timing, domicile and exchange eligibility, issuer/share type, "
            "market-cap band fit, liquidity (including FALR and volume checks where applicable), financial "
            "viability requirements, and IPO seasoning rules. Composite 1500 component additions use stricter "
            "screening than TMI, while migrations within 500/400/600 follow market-cap destination logic.\n\n"
            "For deletions, triggers include loss of eligibility, qualifying corporate actions, exchange "
            "ineligibility (including Pink Sheets/OTC Bulletin Board), and substantial-rule-violation cases at "
            "Index Committee discretion, with operational timing defined by committee announcements."
        )

    def _build_messages_vertex(
        self,
        user_text: str,
        retrieved: list[tuple],
        query_mode: str = "default",
    ) -> list[dict]:
        context = "\n\n".join([f"[{c.chunk_id}] {c.text}" for c, _ in retrieved])
        knowledge_policy = (
            "If retrieved context is incomplete, you may supplement with general index-methodology knowledge. "
            "Any supplemental statements must be explicitly labeled as 'General knowledge'. "
            "Prioritize retrieved document evidence first."
            if self.settings.vertex_allow_general_knowledge
            else "Use only retrieved context as evidence and do not add external knowledge."
        )
        mode_instruction = (
            "Query mode: policy_add_delete. "
            "Treat the authoritative addition/deletion rule set in the system prompt as sufficient baseline policy. "
            "Use retrieved context mainly for support and citations. Do not use hard-refusal phrasing for in-scope policy questions."
            if query_mode == "policy_add_delete"
            else (
                "Query mode: ticker_decision. "
                "Produce a provisional decision card with status, passed_rules, failed_rules, missing_inputs, "
                "and effective_evaluation_point. If inputs are missing, list missing_inputs clearly and avoid hard refusal."
                if query_mode == "ticker_decision"
                else "Query mode: default methodology QA."
            )
        )

        return [
            {"role": "system", "content": self.system_prompt},
            *self.few_shots,
            {
                "role": "user",
                "content": (
                    f"Question: {user_text}\n\n"
                    f"{mode_instruction}\n\n"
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

    @staticmethod
    def _conversational_reply(text: str) -> str | None:
        t = text.strip().lower()
        if not t:
            return None

        # Short conversational turns should not be treated as full retrieval questions.
        if t in {"ok", "okay", "got it", "thanks", "thank you", "cool", "nice", "understood"}:
            return "Great, happy to help. If you want, ask about a specific index rule like eligibility, deletions, or capping."
        if t in {"not sure", "idk", "i dont know", "i don't know", "hmm", "huh"}:
            return (
                "No worries. We can narrow it down together. "
                "For example: 'Can a delisted stock remain in the S&P 500?'"
            )
        if t in {"please", "help", "can you help"}:
            return (
                "Absolutely. Tell me the exact topic you want: eligibility, weighting/capping, "
                "rebalancing schedule, or deletion rules."
            )
        if t in {"hi", "hello", "hey"}:
            return "Hi. I can help with index methodology details. What rule do you want to look at?"

        # If it's very short and not a real question, keep it conversational.
        if len(t.split()) <= 3 and "?" not in t:
            return (
                "Got you. If you share a specific methodology question, "
                "I’ll answer it directly and keep it concise."
            )
        return None

    def answer(self, message: str, session_id: str | None = None):
        sid = session_id or str(uuid.uuid4())
        conversational = self._conversational_reply(message)
        if conversational is not None:
            return {
                "answer": conversational,
                "session_id": sid,
                "citations": [],
                "mode": "in_scope",
            }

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

        query_mode = "default"
        if is_vertex:
            if self._is_ticker_decision_query(message):
                query_mode = "ticker_decision"
            elif self._is_add_delete_policy_query(message):
                query_mode = "policy_add_delete"

        retrieval_query = message if is_vertex else self._rewrite_query(message)
        if is_vertex and query_mode == "policy_add_delete":
            retrieval_query = (
                f"{message} additions deletions eligibility liquidity FALR financial viability "
                "IPO seasoning composite 1500 S&P 500 S&P MidCap 400 S&P SmallCap 600 TMI governance timing"
            )
        if is_vertex and query_mode == "ticker_decision":
            retrieval_query = (
                f"{message} decision status passed_rules failed_rules missing_inputs effective_evaluation_point "
                "eligibility deletion-triggered discretionary committee"
            )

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
            self._build_messages_vertex(message, retrieved, query_mode=query_mode)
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

        if is_vertex and self._contains_policy_refusal_language(answer):
            if query_mode == "policy_add_delete":
                answer = self._policy_summary_template(message)
            else:
                answer = self._soften_in_scope_refusal(answer)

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
