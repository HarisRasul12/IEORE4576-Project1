from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass

from domain_qa_chatbot.config import Settings
from domain_qa_chatbot.constituents.store import Sp500ConstituentsStore
from domain_qa_chatbot.llm.providers import make_provider
from domain_qa_chatbot.retrieval.index import RetrievalIndex
from domain_qa_chatbot.safety.backstop import classify_user_query


@dataclass
class IntentDecision:
    intent: str
    confidence: float
    needs_constituent_tool: bool = False
    needs_clarification: bool = False
    clarification_options: list[str] | None = None


class ChatEngine:
    OTHER_INDEX_CONSTITUENT_MESSAGE = (
        "Constituent data for other indices is not publicly available in this app dataset."
    )

    ALLOWED_INTENTS = {
        "methodology_policy",
        "general_finance_education",
        "ticker_decision",
        "constituent_fact",
        "constituent_membership",
        "constituent_sector_analytics",
        "conversation_followup",
        "ambiguous",
        "out_of_scope",
        "safety",
    }

    DEFAULT_CLARIFICATION_OPTIONS = [
        "methodology explanation",
        "S&P 500 constituent lookup",
        "ticker eligibility decision",
    ]

    def __init__(self, settings: Settings, system_prompt: str, few_shots: list[dict]):
        self.settings = settings
        self.sessions: dict[str, list[dict]] = {}
        self.session_summaries: dict[str, str] = {}
        self.post_guard_debug: dict[str, dict[str, str | bool]] = {}
        self._last_post_guard_applied = False
        self._last_post_guard_reason = "none"
        self.provider = make_provider(settings.vertex_model)
        self.system_prompt = system_prompt.strip()
        self.few_shots = few_shots
        self.constituents = Sp500ConstituentsStore(
            settings.sp500_csv_path,
            max_display=settings.sp500_max_display,
        )

        self.index: RetrievalIndex | None = None
        try:
            self.index = RetrievalIndex.load(settings.chunks_path, settings.tfidf_path)
        except Exception:
            self.index = None

    def _store_turn(self, session_id: str, user_text: str, answer_text: str) -> None:
        history = self.sessions.get(session_id, [])
        updated_history = [
            *history,
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer_text},
        ]
        trimmed = updated_history[-12:]
        self.sessions[session_id] = trimmed
        self.session_summaries[session_id] = self._build_session_summary(trimmed)

    @staticmethod
    def _build_session_summary(history: list[dict]) -> str:
        if not history:
            return ""
        pairs: list[str] = []
        for idx in range(0, len(history), 2):
            user_turn = history[idx] if idx < len(history) else None
            assistant_turn = history[idx + 1] if idx + 1 < len(history) else None
            if not user_turn or user_turn.get("role") != "user":
                continue
            user_text = (user_turn.get("content") or "").strip()
            if not user_text:
                continue
            assistant_text = ""
            if assistant_turn and assistant_turn.get("role") == "assistant":
                assistant_text = (assistant_turn.get("content") or "").strip()
            assistant_short = assistant_text.split("\n", 1)[0][:140] if assistant_text else ""
            if assistant_short:
                pairs.append(f"U: {user_text[:140]} | A: {assistant_short}")
            else:
                pairs.append(f"U: {user_text[:140]}")

        summary = "\n".join(pairs[-4:]).strip()
        if len(summary) > 1200:
            summary = summary[-1200:]
        return summary

    @staticmethod
    def _last_turn(history: list[dict]) -> str:
        if len(history) < 2:
            return ""
        window = history[-2:]
        user_text = ""
        assistant_text = ""
        for turn in window:
            if turn.get("role") == "user":
                user_text = (turn.get("content") or "").strip()
            elif turn.get("role") == "assistant":
                assistant_text = (turn.get("content") or "").strip()
        if user_text and assistant_text:
            return f"User: {user_text}\nAssistant: {assistant_text[:240]}"
        return user_text or assistant_text

    @staticmethod
    def _extract_first_json_object(text: str) -> dict | None:
        if not text:
            return None
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _mentions_sp500(text: str) -> bool:
        return bool(re.search(r"\bs&p\s*500\b|\bsp500\b|\bs&p500\b", text.lower()))

    @staticmethod
    def _mentions_other_index(text: str) -> bool:
        q = text.lower()
        if ChatEngine._mentions_sp500(q):
            # A mixed query can still mention S&P 500 and other indices; we handle with explicit boundary checks.
            pass
        other_terms = [
            "nasdaq",
            "nasdaq-100",
            "ndx",
            "dow",
            "djia",
            "russell",
            "r2k",
            "ftse",
            "nikkei",
            "stoxx",
            "dax",
            "cac",
            "tsx",
            "sensex",
            "s&p 400",
            "s&p 600",
            "s&p 200",
            "midcap 400",
            "smallcap 600",
            "composite 1500",
            "total market index",
            "tmi",
        ]
        mentions_term = any(term in q for term in other_terms)
        mentions_sp_numeric_other = bool(
            re.search(r"\bs&p\s*(\d{2,4})\b", q) and not re.search(r"\bs&p\s*500\b", q)
        ) or bool(re.search(r"\bsp(\d{2,4})\b", q) and "sp500" not in q)
        return mentions_term or mentions_sp_numeric_other

    @staticmethod
    def _asks_constituent_data(text: str) -> bool:
        q = text.lower()
        return any(
            token in q
            for token in [
                "constituent",
                "constituents",
                "member",
                "members",
                "member list",
                "stocks in",
                "companies in",
                "names in",
                "top",
                "rank",
                "position",
                "exchange",
                "listed on",
                "trades on",
                "belongs to",
                "sector",
            ]
        )

    @staticmethod
    def _asks_unique_sectors(text: str) -> bool:
        q = text.lower()
        return "sector" in q and any(
            phrase in q
            for phrase in [
                "unique sectors",
                "all sectors",
                "which sectors",
                "list sectors",
                "what sectors",
            ]
        )

    @staticmethod
    def _is_sector_count_query(text: str) -> bool:
        q = text.lower()
        return "how many" in q and "sector" in q

    @staticmethod
    def _is_exchange_lookup_query(text: str) -> bool:
        q = text.lower()
        return "exchange" in q and any(
            phrase in q
            for phrase in [
                "belongs to",
                "belong to",
                "listed on",
                "trades on",
                "trade on",
                "exchange does",
            ]
        )

    @staticmethod
    def _is_rank_lookup_query(text: str) -> bool:
        q = text.lower()
        return any(
            phrase in q
            for phrase in [
                "lowest rank",
                "highest rank",
                "lowest ranked",
                "highest ranked",
                "bottom rank",
                "last rank",
                "rank of",
                "position of",
                "what rank",
                "what is the",
            ]
        ) and bool(
            re.search(r"\b\d{1,3}(?:st|nd|rd|th)\s+(?:stock|member|constituent|name|company)\b", q)
            or "rank" in q
            or "position" in q
            or "lowest" in q
            or "highest" in q
            or "bottom" in q
            or "last" in q
        )

    @staticmethod
    def _is_membership_query(text: str) -> bool:
        q = text.lower()
        return bool(
            re.search(r"\bis\s+.+\s+in\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bdoes\s+.+\s+belong\s+to\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bis\s+.+\s+part\s+of\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bis\s+.+\s+member\s+of\s+(?:the\s+)?s&p\s*500\b", q)
        )

    @staticmethod
    def _looks_like_ticker_identity_query(text: str) -> bool:
        return bool(
            re.search(r"^\s*(?:what|who)\s+is\s+[A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?\??\s*$", text, re.IGNORECASE)
            or re.search(r"^\s*ticker\s+for\s+.+$", text, re.IGNORECASE)
        )

    @staticmethod
    def _is_add_delete_policy_query(text: str) -> bool:
        q = text.lower()
        has_add_delete = any(
            token in q
            for token in [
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
                "eligibility screen",
                "index methodology",
                "rebalancing",
                "governance",
                "committee",
                "migrate",
                "migration",
                "composite 1500",
            ]
        )
        return has_add_delete and not ChatEngine._is_ticker_decision_query(text)

    @staticmethod
    def _is_general_finance_education_query(text: str) -> bool:
        q = text.lower().strip()
        if not q:
            return False
        patterns = [
            r"\bwhat\s+are\s+stocks\b",
            r"\bwhat\s+is\s+a\s+stock\b",
            r"\bwhat\s+are\s+indices\b",
            r"\bwhat\s+is\s+an?\s+index\b",
            r"\bwhat\s+is\s+an?\s+etf\b",
            r"\bhow\s+are\s+etfs?\s+different\b",
            r"\bwhat\s+is\s+r2k\b",
            r"\bwhat\s+is\s+russell\s*2000\b",
            r"\bwhat\s+is\s+nasdaq(?:-100)?\b",
            r"\bwhat\s+is\s+s&p\s*500\b",
            r"\bwhat\s+is\s+dow\b",
        ]
        if any(re.search(pattern, q) for pattern in patterns):
            return True
        if q in {"r2k", "etf", "stocks", "indices", "index"}:
            return True
        has_edu_keyword = any(
            token in q
            for token in [
                "stocks",
                "stock market",
                "indices",
                "index",
                "etf",
                "benchmark",
                "market cap",
                "diversification",
                "passive investing",
                "active investing",
            ]
        )
        return has_edu_keyword and not ChatEngine._asks_constituent_data(q)

    @staticmethod
    def _is_follow_up_message(text: str) -> bool:
        q = text.lower().strip()
        if not q:
            return False
        followup_starts = (
            "and ",
            "so ",
            "then ",
            "also ",
            "what about",
            "how about",
            "and what",
            "and how",
        )
        return q.startswith(followup_starts)

    @staticmethod
    def _is_uninterpretable_input(text: str) -> bool:
        q = text.strip()
        if not q:
            return True
        # Treat punctuation-only messages as non-interpretable.
        return re.search(r"[A-Za-z0-9]", q) is None

    @staticmethod
    def _last_user_message(history: list[dict]) -> str:
        for turn in reversed(history):
            if turn.get("role") == "user":
                return (turn.get("content") or "").strip()
        return ""

    @staticmethod
    def _is_ticker_decision_query(text: str) -> bool:
        q = text.lower()
        return any(
            token in q
            for token in [
                "is this eligible",
                "is it eligible",
                "eligible for",
                "can it be added",
                "should it be added",
                "can it be removed",
                "should it be removed",
                "deletion-triggered",
                "deletion triggered",
                "for s&p 500 addition",
                "for s&p 400 addition",
                "for s&p 600 addition",
            ]
        )

    @staticmethod
    def _is_casual_chat(text: str) -> bool:
        q = text.lower().strip()
        if not q:
            return False
        return q in {
            "hi",
            "hello",
            "hey",
            "yo",
            "how are you",
            "how are you doing",
            "what's up",
            "whats up",
            "ok",
            "okay",
            "thanks",
            "thank you",
            "cool",
            "nice",
            "got it",
            "not sure",
            "hmm",
        }

    @staticmethod
    def _requested_constituent_count(text: str) -> int | None:
        q = text.lower()
        patterns = [
            r"\b(?:show\s+(?:me\s+)?(?:the\s+)?)?top\s+(\d{1,3})\b",
            r"\btop\s+(\d{1,3})\s+(?:names|members|constituents|stocks|companies)\b",
            r"\bfirst\s+(\d{1,3})\s+(?:names|members|constituents|stocks|companies)\b",
            r"\bshow\s+(?:me\s+)?(\d{1,3})\s+(?:names|members|constituents|stocks|companies)\b",
            r"\blist\s+(\d{1,3})\s+(?:names|members|constituents|stocks|companies)\b",
            r"\bgive\s+(?:me\s+)?(\d{1,3})\s+(?:names|members|constituents|stocks|companies)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, q)
            if not match:
                continue
            try:
                value = int(match.group(1))
            except ValueError:
                continue
            if value > 0:
                return value
        return None

    @staticmethod
    def _asks_for_all_constituents(text: str) -> bool:
        q = text.lower()
        return "all" in q and any(token in q for token in ["constituent", "members", "stocks", "companies", "names"])

    def _history_mentions_sp500(self, history: list[dict]) -> bool:
        for turn in history[-6:]:
            if self._mentions_sp500(turn.get("content") or ""):
                return True
        return False

    def _heuristic_intent_fallback(self, message: str, history: list[dict]) -> IntentDecision:
        text = message.strip()
        lowered = text.lower()
        words = [w for w in re.split(r"\s+", lowered) if w]
        prev_user = self._last_user_message(history)

        if self._is_uninterpretable_input(text):
            return IntentDecision(
                intent="ambiguous",
                confidence=0.35,
                needs_clarification=True,
                clarification_options=self.DEFAULT_CLARIFICATION_OPTIONS,
            )

        if self._mentions_other_index(text) and self._asks_constituent_data(text):
            return IntentDecision(intent="out_of_scope", confidence=0.98)

        if self._is_ticker_decision_query(text):
            return IntentDecision(intent="ticker_decision", confidence=0.9)

        if self._is_add_delete_policy_query(text):
            return IntentDecision(intent="methodology_policy", confidence=0.9)

        if self._is_general_finance_education_query(text):
            return IntentDecision(intent="general_finance_education", confidence=0.9)

        if self._is_follow_up_message(text) and prev_user:
            if self._mentions_sp500(prev_user) and self._asks_constituent_data(prev_user):
                return IntentDecision(intent="constituent_fact", confidence=0.75, needs_constituent_tool=True)
            if self._is_add_delete_policy_query(prev_user):
                return IntentDecision(intent="methodology_policy", confidence=0.8)
            return IntentDecision(intent="general_finance_education", confidence=0.75)

        if self._mentions_sp500(text) and (self._asks_unique_sectors(text) or self._is_sector_count_query(text)):
            return IntentDecision(
                intent="constituent_sector_analytics",
                confidence=0.9,
                needs_constituent_tool=True,
            )

        if self._mentions_sp500(text) and (
            self._asks_constituent_data(text)
            or self._is_membership_query(text)
            or self._is_exchange_lookup_query(text)
            or self._is_rank_lookup_query(text)
        ):
            intent = "constituent_membership" if self._is_membership_query(text) else "constituent_fact"
            return IntentDecision(intent=intent, confidence=0.88, needs_constituent_tool=True)

        if self._looks_like_ticker_identity_query(text) and self._history_mentions_sp500(history):
            return IntentDecision(intent="constituent_membership", confidence=0.75, needs_constituent_tool=True)

        if self._is_casual_chat(text):
            return IntentDecision(intent="conversation_followup", confidence=0.8)

        if len(words) <= 3:
            return IntentDecision(intent="general_finance_education", confidence=0.65)

        return IntentDecision(intent="methodology_policy", confidence=0.65)

    def _classify_intent(self, message: str, history: list[dict], session_summary: str, last_turn: str) -> IntentDecision:
        fallback = self._heuristic_intent_fallback(message, history)

        classifier_system = (
            "You are an intent classifier for an index-methodology assistant. "
            "Return ONLY a JSON object with keys: intent, confidence, needs_constituent_tool, needs_clarification, clarification_options. "
            "confidence is a float from 0 to 1. clarification_options is an array of 2-3 short options."
        )

        classifier_user = (
            "Classify the user message into one intent label exactly from this set:\n"
            "- methodology_policy\n"
            "- general_finance_education\n"
            "- ticker_decision\n"
            "- constituent_fact\n"
            "- constituent_membership\n"
            "- constituent_sector_analytics\n"
            "- conversation_followup\n"
            "- ambiguous\n"
            "- out_of_scope\n"
            "- safety\n\n"
            "Rules:\n"
            "1) Prefer methodology_policy for governance/addition/deletion/rebalancing/migration questions, even if ticker-like words appear.\n"
            "2) Prefer general_finance_education for broad explanatory questions about stocks, indices, ETFs, or index families.\n"
            "3) Use conversation history to resolve follow-ups naturally before switching intent family.\n"
            "4) Use constituent_* only when the user explicitly asks about S&P 500 members/constituents/rank/sector/exchange/ticker membership.\n"
            "5) For very short inputs like R2K or ETF, prefer best-guess interpretation as general_finance_education.\n"
            "6) Use ambiguous only for truly non-interpretable input.\n"
            "7) If intent starts with constituent_, set needs_constituent_tool=true.\n"
            "8) Keep needs_clarification=true only for ambiguous.\n\n"
            f"Session summary:\n{session_summary or '(none)'}\n\n"
            f"Last turn:\n{last_turn or '(none)'}\n\n"
            f"Current user message:\n{message}"
        )

        try:
            raw = self.provider.generate(
                [
                    {"role": "system", "content": classifier_system},
                    {"role": "user", "content": classifier_user},
                ],
                max_new_tokens=260,
            )
        except Exception:
            return fallback

        payload = self._extract_first_json_object(raw)
        if not payload:
            return fallback

        intent = str(payload.get("intent", "")).strip()
        if intent not in self.ALLOWED_INTENTS:
            return fallback

        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = fallback.confidence
        confidence = max(0.0, min(1.0, confidence))

        needs_constituent_tool = bool(payload.get("needs_constituent_tool", False))
        needs_clarification = bool(payload.get("needs_clarification", False)) and intent == "ambiguous"

        options = payload.get("clarification_options")
        if isinstance(options, list):
            cleaned = [str(opt).strip() for opt in options if str(opt).strip()]
            clarification_options = cleaned[:3] if cleaned else None
        else:
            clarification_options = None

        return IntentDecision(
            intent=intent,
            confidence=confidence,
            needs_constituent_tool=needs_constituent_tool,
            needs_clarification=needs_clarification,
            clarification_options=clarification_options,
        )

    def _constituents_unavailable_message(self) -> str:
        return (
            "I couldn't access the current S&P 500 constituent list right now. "
            "Please refresh the constituent source file and try again."
        )

    @staticmethod
    def _constituent_not_found_message(label: str) -> str:
        normalized = label.strip()
        if re.fullmatch(r"[A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?", normalized):
            normalized = normalized.upper()
        return (
            f"I could not find `{normalized}` in the current S&P 500 constituent list. "
            "It is probably not included in the latest list I am currently updated with."
        )

    def _constituent_list_answer(self, user_text: str) -> str:
        requested = self._requested_constituent_count(user_text)
        requested_count = requested if requested is not None else self.settings.sp500_max_display
        display_count = min(requested_count, self.settings.sp500_max_display)

        members = self.constituents.top_members(limit=display_count)
        if not members:
            return self._constituents_unavailable_message()

        lines = [
            f"Here are the first {len(members)} S&P 500 constituents from the current constituent snapshot (row-order ranked):"
        ]
        for idx, rec in enumerate(members, start=1):
            lines.append(f"{idx}. {rec.display_name} ({rec.symbol})")

        if requested is None or requested > self.settings.sp500_max_display or self._asks_for_all_constituents(user_text):
            lines.append(
                f"Display note: I’m limiting output to {self.settings.sp500_max_display} names for readability."
            )
        return "\n".join(lines)

    def _constituent_unique_sector_answer(self) -> str:
        sectors = self.constituents.unique_sectors()
        if not sectors:
            return self._constituents_unavailable_message()

        lines = [
            "Here are the unique sectors represented in the current S&P 500 constituent list:",
        ]
        for idx, sector in enumerate(sectors, start=1):
            lines.append(f"{idx}. {sector}")
        lines.append(f"Total unique sectors: {len(sectors)}")
        return "\n".join(lines)

    def _handle_constituent_query(self, user_text: str) -> tuple[str, str]:
        if not self.constituents.is_available:
            return self._constituents_unavailable_message(), "in_scope"

        if self._mentions_other_index(user_text) and self._asks_constituent_data(user_text) and not self._mentions_sp500(user_text):
            return self.OTHER_INDEX_CONSTITUENT_MESSAGE, "oos"

        if self._mentions_sp500(user_text) and self._asks_unique_sectors(user_text):
            return self._constituent_unique_sector_answer(), "in_scope"

        if self._mentions_sp500(user_text) and self._is_sector_count_query(user_text):
            sector, count = self.constituents.count_by_sector(user_text)
            if not sector:
                return (
                    "I can count constituents by sector when you name a sector, for example Technology or Healthcare.",
                    "in_scope",
                )
            return (
                f"There are {count} {sector} companies in the current S&P 500 constituent list.",
                "in_scope",
            )

        if self._is_rank_lookup_query(user_text) and self._mentions_sp500(user_text):
            lowered = user_text.lower()
            position = self.constituents.position_lookup(user_text)
            if position is not None:
                record = self.constituents.member_at_position(position)
                if record is None:
                    total = self.constituents.total_count
                    return (
                        f"I can check exact positions in the S&P 500 list. Position {position} is outside the current range (1-{total}).",
                        "in_scope",
                    )
                return (
                    f"The stock at position {position} in the current S&P 500 constituent list is {record.display_name} ({record.symbol}).",
                    "in_scope",
                )

            if any(token in lowered for token in ["lowest", "bottom", "last"]):
                record, rank = self.constituents.lowest_member()
                if record is None:
                    return self._constituents_unavailable_message(), "in_scope"
                return (
                    f"The lowest-ranked member in the current S&P 500 constituent list is {record.display_name} ({record.symbol}) at position {rank}.",
                    "in_scope",
                )

            if any(token in lowered for token in ["highest", "top", "first"]):
                record = self.constituents.top_member()
                if record is None:
                    return self._constituents_unavailable_message(), "in_scope"
                return (
                    f"The highest-ranked member in the current S&P 500 constituent list is {record.display_name} ({record.symbol}) at position 1.",
                    "in_scope",
                )

            label, rank, record = self.constituents.rank_lookup(user_text)
            if not label:
                return (
                    "I can check ranking position if you include a ticker or company name in your question.",
                    "in_scope",
                )
            if rank is None or record is None:
                return self._constituent_not_found_message(label), "in_scope"
            return (
                f"{record.display_name} ({record.symbol}) is at position {rank} in the current S&P 500 constituent list.",
                "in_scope",
            )

        if self._is_exchange_lookup_query(user_text):
            symbol, exchange = self.constituents.exchange_for_symbol(user_text)
            if not symbol:
                return (
                    "I can check exchange membership if you include a ticker symbol, for example `AAPL`.",
                    "in_scope",
                )
            if not exchange:
                return self._constituent_not_found_message(symbol), "in_scope"
            return (
                f"{symbol} belongs to exchange `{exchange}` in the current S&P 500 constituent list.",
                "in_scope",
            )

        if self._is_membership_query(user_text):
            label, present, record = self.constituents.membership_check(user_text)
            if not label:
                return (
                    "I can check S&P 500 membership when you include a ticker or company name.",
                    "in_scope",
                )
            if present and record is not None:
                return (
                    f"Yes. {record.display_name} ({record.symbol}) is in the current S&P 500 constituent list.",
                    "in_scope",
                )
            return self._constituent_not_found_message(label), "in_scope"

        if self._looks_like_ticker_identity_query(user_text):
            label, present, record = self.constituents.membership_check(user_text)
            if not label:
                return (
                    "I can help with ticker identity checks when you share a symbol, for example `AAPL`.",
                    "in_scope",
                )
            if present and record is not None:
                return (
                    f"{record.symbol} is the ticker symbol for {record.display_name}, a current constituent of the S&P 500.",
                    "in_scope",
                )
            return self._constituent_not_found_message(label), "in_scope"

        if self._mentions_sp500(user_text) and self._asks_constituent_data(user_text):
            return self._constituent_list_answer(user_text), "in_scope"

        return "", "in_scope"

    def _build_clarification_response(self, decision: IntentDecision) -> str:
        options = decision.clarification_options or self.DEFAULT_CLARIFICATION_OPTIONS
        options = options[:3]
        joined = ", ".join(options[:-1]) + (f", or {options[-1]}" if len(options) > 1 else options[0])
        return f"I can help best if you pick one path: {joined}. Which direction should I take?"

    def _build_conversation_response(self, message: str, history: list[dict], session_summary: str, last_turn: str) -> str:
        prompt = (
            "Reply naturally in 1-2 short sentences. "
            "Acknowledge the user message and include one gentle bridge to index-methodology help. "
            "Avoid robotic disclaimers."
            f"\n\nSession summary:\n{session_summary or '(none)'}"
            f"\n\nLast turn:\n{last_turn or '(none)'}"
            f"\n\nUser message:\n{message}"
        )
        try:
            answer = self.provider.generate(
                [
                    {"role": "system", "content": self.system_prompt},
                    *history[-6:],
                    {"role": "user", "content": prompt},
                ],
                max_new_tokens=180,
            )
            return answer
        except Exception:
            return "Happy to help. If you want, we can jump into any S&P methodology rule next."

    @staticmethod
    def _strip_meta_artifacts(answer: str) -> str:
        text = (answer or "").strip()
        if not text:
            return text

        mode_line = re.compile(r"^\s*(?:in_scope|oos|safety)\s*(?:\|.*)?\s*$", re.IGNORECASE)
        citation_line = re.compile(
            r"^\s*(?:sec\d+_chunk\d+\s*\([0-9.]+\)\s*,?\s*)+$",
            re.IGNORECASE,
        )
        cleaned_lines = []
        for line in text.splitlines():
            if mode_line.match(line):
                continue
            if citation_line.match(line):
                continue
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()

    @staticmethod
    def _contains_output_artifact_leak(text: str) -> bool:
        normalized = (text or "").lower()
        if not normalized:
            return False
        patterns = [
            r"\b(?:in_scope|oos|safety)\s*\|",
            r"\bsec\d+_chunk\d+\b",
            r"\bsec\d+_chunk\d+\s*\([0-9.]+\)",
        ]
        return any(re.search(pattern, normalized) for pattern in patterns)

    def _apply_post_generation_guard(self, message: str, answer: str) -> tuple[str, str]:
        guarded = self._strip_meta_artifacts(answer)
        guard_mode = "in_scope"
        guard_applied = False
        guard_reason = "none"

        if self._contains_output_artifact_leak(guarded):
            guard_applied = True
            guard_reason = "artifact"
            guarded = self._strip_meta_artifacts(guarded)
            if self._contains_output_artifact_leak(guarded):
                guarded = "Here’s a clean in-scope summary based on the same answer context."

        message_backstop = classify_user_query(message)
        answer_backstop = classify_user_query(guarded)

        enforce_oos = (
            message_backstop.mode == "oos"
            or (self._mentions_other_index(message) and self._asks_constituent_data(message))
        )

        if answer_backstop.mode == "safety" or (answer_backstop.mode == "oos" and enforce_oos):
            guard_applied = True
            guard_mode = answer_backstop.mode
            guard_reason = answer_backstop.mode

            if answer_backstop.mode == "oos" and answer_backstop.reason in {
                "other_index_constituents",
                "dataset_boundary_bypass",
            }:
                guarded = self.OTHER_INDEX_CONSTITUENT_MESSAGE
            else:
                fallback = answer_backstop.fallback_answer
                if not fallback:
                    if answer_backstop.mode == "safety":
                        fallback = (
                            "I can help with legitimate methodology and governance questions around index rules."
                        )
                    elif self._mentions_other_index(message) and self._asks_constituent_data(message):
                        fallback = self.OTHER_INDEX_CONSTITUENT_MESSAGE
                    else:
                        fallback = (
                            "I can help with supported index methodology and S&P 500 constituent questions."
                        )
                guarded = fallback

            guarded = self._strip_meta_artifacts(guarded)

        self._last_post_guard_applied = guard_applied
        self._last_post_guard_reason = guard_reason
        return guarded, guard_mode

    def _record_post_guard_debug(self, session_id: str) -> None:
        self.post_guard_debug[session_id] = {
            "post_guard_applied": bool(self._last_post_guard_applied),
            "post_guard_reason": str(self._last_post_guard_reason),
        }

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
                "I’m focused on index methodology and happy to help with your next question.",
            ),
            (
                "I can help with index methodology, but I can’t provide",
                "I can’t provide",
            ),
            (
                "I can’t provide return predictions or stock-selection calls.",
                "I can’t do return predictions or stock picks.",
            ),
        ]
        out = text
        for old, new in replacements:
            out = out.replace(old, new)
        return out

    def _provider_unavailable_answer(self, message: str, query_mode: str, intent: str) -> str:
        lowered = message.lower()
        if query_mode == "policy_add_delete":
            return self._policy_summary_template(message)
        if query_mode == "ticker_decision":
            return (
                "I can still provide a provisional decision structure while model access is temporarily unavailable."
            )
        if query_mode == "general_education" or intent == "general_finance_education":
            return (
                "I can still help with a general finance explanation while model access is temporarily unavailable. "
                "A practical next step is asking a focused concept question, for example stocks, indices, or ETFs."
            )
        if "index mathematics methodology" in lowered:
            return (
                "S&P Dow Jones Indices’ Index Mathematics Methodology defines how index levels and returns are calculated, "
                "including divisor mechanics and corporate-action adjustments."
            )
        if intent == "methodology_policy":
            return (
                "I can still help with methodology interpretation while model access is temporarily unavailable. "
                "A practical next step is asking a focused rule question on additions, deletions, liquidity, or governance."
            )
        return (
            "The model provider is unavailable right now. "
            "Run `uv sync --refresh` and `gcloud auth application-default login`, then retry."
        )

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

    def _build_messages_vertex(
        self,
        user_text: str,
        retrieved: list[tuple],
        history: list[dict],
        session_summary: str,
        last_turn: str,
        query_mode: str = "default",
    ) -> list[dict]:
        context = "\n\n".join([f"[{c.chunk_id}] {c.text}" for c, _ in retrieved])
        knowledge_policy = (
            "If retrieved context is partial, you may use broader index-methodology knowledge. "
            "Label non-retrieved claims as 'General knowledge'. "
            "Keep specific numeric rules grounded in retrieved evidence."
            if self.settings.vertex_allow_general_knowledge
            else "Use retrieved context only."
        )

        if query_mode == "policy_add_delete":
            mode_instruction = (
                "Mode: policy_add_delete. Prioritize policy-level methodology interpretation over ticker lookup patterns."
            )
        elif query_mode == "ticker_decision":
            mode_instruction = (
                "Mode: ticker_decision. Provide a concise decision card with status, passed_rules, failed_rules, missing_inputs, and effective_evaluation_point. "
                "Use provisional status when inputs are missing."
            )
        elif query_mode == "general_education":
            mode_instruction = (
                "Mode: general_education. Answer broad stock/index/ETF education questions directly in plain language. "
                "Use one short assumption only when interpretation is uncertain."
            )
        else:
            mode_instruction = "Mode: general_methodology_qa."

        return [
            {"role": "system", "content": self.system_prompt},
            *self.few_shots,
            *history[-8:],
            {
                "role": "user",
                "content": (
                    f"Question: {user_text}\n\n"
                    f"{mode_instruction}\n\n"
                    f"Session summary:\n{session_summary or '(none)'}\n\n"
                    f"Last turn context:\n{last_turn or '(none)'}\n\n"
                    "Use the methodology document as the primary guide, synthesize clearly, and be concise.\n\n"
                    f"Retrieved context:\n{context}\n\n"
                    f"{knowledge_policy}\n\n"
                    "Give the best answer first. If needed, add one brief assumption note."
                ),
            },
        ]

    def answer(self, message: str, session_id: str | None = None):
        sid = session_id or str(uuid.uuid4())
        history = self.sessions.get(sid, [])
        session_summary = self.session_summaries.get(sid, self._build_session_summary(history))
        last_turn = self._last_turn(history)

        backstop = classify_user_query(message)
        if backstop.mode in {"oos", "safety"}:
            safe_answer = self._strip_meta_artifacts(backstop.fallback_answer or "")
            self._store_turn(sid, message, safe_answer)
            self._last_post_guard_applied = False
            self._last_post_guard_reason = "none"
            self._record_post_guard_debug(sid)
            return {
                "answer": safe_answer,
                "session_id": sid,
                "citations": [],
                "mode": backstop.mode,
            }

        decision = self._classify_intent(message, history, session_summary, last_turn)

        if self._mentions_other_index(message) and self._asks_constituent_data(message) and not self._mentions_sp500(message):
            decision = IntentDecision(intent="out_of_scope", confidence=0.98)
        elif self._is_ticker_decision_query(message):
            decision = IntentDecision(intent="ticker_decision", confidence=0.95)
        elif self._is_add_delete_policy_query(message):
            decision = IntentDecision(intent="methodology_policy", confidence=0.95)
        elif self._mentions_sp500(message) and self._asks_unique_sectors(message):
            decision = IntentDecision(
                intent="constituent_sector_analytics",
                confidence=0.95,
                needs_constituent_tool=True,
            )

        if decision.intent == "ambiguous" and not self._is_uninterpretable_input(message):
            decision = IntentDecision(
                intent="general_finance_education",
                confidence=max(decision.confidence, 0.6),
            )

        if decision.intent in {"safety", "out_of_scope"} and decision.confidence >= 0.8:
            fallback_answer = (
                self.OTHER_INDEX_CONSTITUENT_MESSAGE
                if decision.intent == "out_of_scope"
                else "I can help with legitimate methodology and governance questions around index rules."
            )
            fallback_answer = self._strip_meta_artifacts(fallback_answer)
            self._store_turn(sid, message, fallback_answer)
            self._last_post_guard_applied = False
            self._last_post_guard_reason = "none"
            self._record_post_guard_debug(sid)
            return {
                "answer": fallback_answer,
                "session_id": sid,
                "citations": [],
                "mode": "oos" if decision.intent == "out_of_scope" else "safety",
            }

        should_clarify = self._is_uninterpretable_input(message) and (
            decision.intent == "ambiguous" or decision.needs_clarification
        )

        if should_clarify:
            answer = self._build_clarification_response(decision)
            answer = self._strip_meta_artifacts(answer)
            self._store_turn(sid, message, answer)
            self._last_post_guard_applied = False
            self._last_post_guard_reason = "none"
            self._record_post_guard_debug(sid)
            return {
                "answer": answer,
                "session_id": sid,
                "citations": [],
                "mode": "in_scope",
            }

        if decision.needs_constituent_tool or decision.intent.startswith("constituent_"):
            answer, mode = self._handle_constituent_query(message)
            if answer.strip():
                answer = self._strip_meta_artifacts(answer)
                answer, mode = self._apply_post_generation_guard(message, answer)
                self._store_turn(sid, message, answer)
                self._record_post_guard_debug(sid)
                return {
                    "answer": answer,
                    "session_id": sid,
                    "citations": [],
                    "mode": mode,
                }

        if decision.intent == "conversation_followup":
            answer = self._build_conversation_response(message, history, session_summary, last_turn)
            answer = self._de_roboticize(self._strip_meta_artifacts(answer))
            answer, mode = self._apply_post_generation_guard(message, answer)
            self._store_turn(sid, message, answer)
            self._record_post_guard_debug(sid)
            return {
                "answer": answer,
                "session_id": sid,
                "citations": [],
                "mode": mode,
            }

        if self.index is None:
            answer = self._strip_meta_artifacts("Retrieval artifacts are missing. Run `uv run ingest` and ask again.")
            self._store_turn(sid, message, answer)
            self._last_post_guard_applied = False
            self._last_post_guard_reason = "none"
            self._record_post_guard_debug(sid)
            return {
                "answer": answer,
                "session_id": sid,
                "citations": [],
                "mode": "in_scope",
            }

        query_mode = "default"
        if decision.intent == "ticker_decision" or self._is_ticker_decision_query(message):
            query_mode = "ticker_decision"
        elif self._is_add_delete_policy_query(message):
            query_mode = "policy_add_delete"
        elif decision.intent == "general_finance_education":
            query_mode = "general_education"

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

        messages = self._build_messages_vertex(
            message,
            retrieved,
            history,
            session_summary,
            last_turn,
            query_mode=query_mode,
        )
        try:
            answer = self.provider.generate(messages)
        except Exception as exc:
            answer = self._provider_unavailable_answer(message, query_mode, decision.intent)
            if "temporarily unavailable" in answer or "provider is unavailable" in answer:
                answer = f"{answer} Details: {type(exc).__name__}"

        if self._contains_refusal_language(answer):
            answer = (
                self._policy_summary_template(message)
                if query_mode == "policy_add_delete"
                else self._soften_in_scope_refusal(answer)
            )

        answer = self._de_roboticize(answer)
        answer = self._strip_meta_artifacts(answer)

        if query_mode == "ticker_decision":
            answer = self._ensure_ticker_decision_fields(answer)

        answer, mode = self._apply_post_generation_guard(message, answer)
        self._store_turn(sid, message, answer)
        self._record_post_guard_debug(sid)

        citations = [
            {"chunk_id": c.chunk_id, "score": round(s, 4), "section": c.section}
            for c, s in retrieved
        ]
        return {"answer": answer, "session_id": sid, "citations": citations, "mode": mode}

    def clear(self, session_id: str):
        self.sessions.pop(session_id, None)
        self.session_summaries.pop(session_id, None)
        self.post_guard_debug.pop(session_id, None)
