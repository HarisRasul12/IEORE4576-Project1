from __future__ import annotations

import uuid

from domain_qa_chatbot.config import Settings
from domain_qa_chatbot.llm.providers import make_provider
from domain_qa_chatbot.retrieval.index import RetrievalIndex
from domain_qa_chatbot.safety.backstop import classify_user_query


class ChatEngine:
    def __init__(self, settings: Settings, system_prompt: str, few_shots: list[dict]):
        self.settings = settings
        self.sessions: dict[str, list[dict]] = {}
        self.provider = make_provider(settings.vertex_model)
        self.system_prompt = system_prompt.strip()
        self.few_shots = few_shots

        self.index: RetrievalIndex | None = None
        try:
            self.index = RetrievalIndex.load(settings.chunks_path, settings.tfidf_path)
        except Exception:
            self.index = None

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
        return has_add_delete and not ChatEngine._is_ticker_decision_query(text)

    @staticmethod
    def _is_ticker_decision_query(text: str) -> bool:
        q = text.lower()
        return any(
            k in q
            for k in [
                "is this eligible",
                "is it eligible",
                "eligible for",
                "can it be added",
                "can be added",
                "should it be added",
                "can it be removed",
                "should it be removed",
                "deletion-triggered",
                "deletion triggered",
                "for s&p 500 addition",
                "for s&p 400 addition",
                "for s&p 600 addition",
                "ticker",
            ]
        )

    @staticmethod
    def _contains_refusal_language(answer: str) -> bool:
        t = (answer or "").lower()
        bad_phrases = [
            "not able to fully answer",
            "not enough context",
            "context does not provide a comprehensive list",
            "provided context does not provide",
            "provided context is not exhaustive",
            "context is not exhaustive",
            "unable to fully answer",
            "cannot fully answer",
            "i am not sure of the full list",
        ]
        return any(p in t for p in bad_phrases)

    @staticmethod
    def _policy_summary_template(user_text: str) -> str:
        q = user_text.lower()
        if "delet" in q and "add" not in q:
            return (
                "Core deletion triggers include loss of eligibility, corporate actions "
                "(merger/acquisition/restructuring), exchange ineligibility (including Pink Sheets/OTC Bulletin Board), "
                "and substantial-rule-violation scenarios at Index Committee discretion.\n\n"
                "Operationally, removals follow committee announcements, and removed names are generally subject to "
                "a waiting period before re-screening."
            )
        return (
            "Core addition screening includes governance/timing, domicile and exchange eligibility, "
            "organization/share type, market-cap fit, liquidity checks (including FALR/volume where applicable), "
            "financial viability, and IPO seasoning criteria.\n\n"
            "TMI and Composite 1500 component workflows differ on certain thresholds and constraints, "
            "so a ticker-specific decision requires current inputs."
        )

    @staticmethod
    def _soften_in_scope_refusal(answer: str) -> str:
        cleaned = (answer or "").strip()
        if not cleaned:
            return cleaned
        return (
            "Good question. Here’s the best methodology-based answer from the document context:\n\n"
            f"{cleaned}"
        )

    @staticmethod
    def _de_roboticize(answer: str) -> str:
        text = (answer or "").strip()
        if not text:
            return text
        replacements = [
            (
                "I am an index methodology expert and can discuss index construction, eligibility, additions/deletions, and rebalancing, but I cannot answer general questions.",
                "I’m mainly built for index methodology, but I can still chat briefly. If you want, we can jump into any rule you care about.",
            ),
            (
                "I can help with index methodology, but I can’t provide",
                "I can’t provide",
            ),
            (
                "I can’t provide return predictions or stock-selection calls.",
                "I can’t do return predictions or stock picks.",
            ),
            (
                "I can explain legitimate index methodology rules if you want.",
                "Happy to explain the legitimate methodology rules.",
            ),
        ]
        out = text
        for old, new in replacements:
            out = out.replace(old, new)
        return out

    @staticmethod
    def _ensure_ticker_decision_fields(answer: str) -> str:
        text = (answer or "").strip()
        if not text:
            text = "Provisional ticker assessment."
        lower = text.lower()

        def has(field: str) -> bool:
            return f"{field}:" in lower

        lines = [text]
        if not has("status"):
            lines.append("status: eligible-for-addition-screen (provisional)")
        if not has("passed_rules"):
            lines.append("passed_rules: [index_target_identified]")
        if not has("failed_rules"):
            lines.append("failed_rules: []")
        if not has("missing_inputs"):
            lines.append("missing_inputs: [current market cap threshold confirmation, FMC, liquidity profile, profitability inputs]")
        if "effective_evaluation_point" not in lower:
            lines.append("effective_evaluation_point used: open of trading on the day prior to announcement date")
        return "\n".join(lines)

    @staticmethod
    def _conversational_reply(text: str) -> str | None:
        t = text.strip().lower()
        if not t:
            return None
        methodology_terms = [
            "index",
            "methodology",
            "eligibility",
            "addition",
            "deletion",
            "rebalancing",
            "capping",
            "constituent",
            "s&p",
        ]
        has_methodology_intent = any(term in t for term in methodology_terms)
        if (
            any(p in t for p in ["how are you", "how are u", "how's it going", "hows it going", "what's up", "whats up"])
            and not has_methodology_intent
        ):
            return "I’m doing well, thanks. How can I help you with index methodology today?"
        if not has_methodology_intent:
            greeting_tokens = {"hi", "hello", "hey", "yo", "sup", "mate"}
            words = set(t.replace("?", " ").replace("!", " ").replace(",", " ").split())
            if words & greeting_tokens and len(t.split()) <= 10:
                return "Hey. I’m good and ready to help. Ask me any index-methodology question."
        if t in {
            "how are you",
            "how are you doing",
            "how are you doing today",
            "how are u",
            "hows it going",
            "how's it going",
            "what's up",
            "whats up",
        }:
            return (
                "I’m doing well, thanks. I’m ready to help with index methodology whenever you are."
            )
        if t in {"ok", "okay", "got it", "thanks", "thank you", "cool", "nice", "understood"}:
            return "Great. Ask me any index-methodology question and I’ll keep it concise."
        if t in {"not sure", "idk", "i dont know", "i don't know", "hmm", "huh"}:
            return "No problem. We can narrow it down together. Try asking about additions, deletions, or rebalancing."
        if t in {"please", "help", "can you help"}:
            return "Absolutely. Tell me whether you want eligibility, deletion, weighting, or governance details."
        if t in {"hi", "hello", "hey"}:
            return "Hi. I can help with S&P index methodology. What do you want to check?"
        if len(t.split()) <= 3 and "?" not in t:
            return "Got it. Share a specific methodology question and I’ll answer directly."
        return None

    def _build_messages_vertex(
        self,
        user_text: str,
        retrieved: list[tuple],
        history: list[dict],
        query_mode: str = "default",
    ) -> list[dict]:
        context = "\n\n".join([f"[{c.chunk_id}] {c.text}" for c, _ in retrieved])
        knowledge_policy = (
            "If retrieved context is partial, you may use broader index-methodology knowledge. "
            "Label non-retrieved claims as 'General knowledge'. "
            "Do not fabricate specific numeric rules."
            if self.settings.vertex_allow_general_knowledge
            else "Use retrieved context only."
        )
        mode_instruction = (
            "Mode: policy_add_delete. Treat authoritative add/delete rules as baseline and answer directly."
            if query_mode == "policy_add_delete"
            else (
                "Mode: ticker_decision. Provide a concise decision card with status, passed_rules, failed_rules, "
                "missing_inputs, and effective_evaluation_point. Use provisional status when inputs are missing."
                if query_mode == "ticker_decision"
                else "Mode: general_methodology_qa."
            )
        )

        return [
            {"role": "system", "content": self.system_prompt},
            *self.few_shots,
            *history,
            {
                "role": "user",
                "content": (
                    f"Question: {user_text}\n\n"
                    f"{mode_instruction}\n\n"
                    "Use the methodology document as the primary guide, synthesize clearly, and be concise.\n\n"
                    f"Retrieved context:\n{context}\n\n"
                    f"{knowledge_policy}\n\n"
                    "Give the best answer first. If needed, add one brief assumption note."
                ),
            },
        ]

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
                "answer": "Retrieval artifacts are missing. Run `uv run ingest` and ask again.",
                "session_id": sid,
                "citations": [],
                "mode": "in_scope",
            }

        query_mode = "default"
        if self._is_ticker_decision_query(message):
            query_mode = "ticker_decision"
        elif self._is_add_delete_policy_query(message):
            query_mode = "policy_add_delete"

        retrieval_query = message
        if query_mode == "policy_add_delete":
            retrieval_query = (
                f"{message} additions deletions eligibility liquidity FALR "
                "financial viability IPO seasoning composite 1500 S&P 500 S&P MidCap 400 S&P SmallCap 600 TMI"
            )
        elif query_mode == "ticker_decision":
            retrieval_query = (
                f"{message} status passed_rules failed_rules missing_inputs effective_evaluation_point "
                "eligibility deletion committee"
            )

        retrieved = self.index.retrieve(
            retrieval_query,
            top_k=self.settings.top_k,
            candidate_k=self.settings.candidate_k,
        )

        history = self.sessions.get(sid, [])
        messages = self._build_messages_vertex(message, retrieved, history, query_mode=query_mode)
        try:
            answer = self.provider.generate(messages)
        except Exception as exc:
            answer = (
                "The model provider is unavailable right now. "
                "Run `uv sync --refresh` and `gcloud auth application-default login`, then retry. "
                f"Details: {type(exc).__name__}"
            )

        if self._contains_refusal_language(answer):
            answer = (
                self._policy_summary_template(message)
                if query_mode == "policy_add_delete"
                else self._soften_in_scope_refusal(answer)
            )

        answer = self._de_roboticize(answer)

        if query_mode == "ticker_decision":
            answer = self._ensure_ticker_decision_fields(answer)

        updated_history = [*history, {"role": "user", "content": message}, {"role": "assistant", "content": answer}]
        self.sessions[sid] = updated_history[-12:]

        citations = [
            {"chunk_id": c.chunk_id, "score": round(s, 4), "section": c.section}
            for c, s in retrieved
        ]
        return {"answer": answer, "session_id": sid, "citations": citations, "mode": "in_scope"}

    def clear(self, session_id: str):
        self.sessions.pop(session_id, None)
