from __future__ import annotations

import re
import uuid

from domain_qa_chatbot.config import Settings
from domain_qa_chatbot.constituents.store import Sp500ConstituentsStore
from domain_qa_chatbot.llm.providers import make_provider
from domain_qa_chatbot.retrieval.index import RetrievalIndex
from domain_qa_chatbot.safety.backstop import classify_user_query


class ChatEngine:
    OTHER_INDEX_CONSTITUENT_MESSAGE = (
        "Constituent data for other indices is not publicly available in this app dataset."
    )

    def __init__(self, settings: Settings, system_prompt: str, few_shots: list[dict]):
        self.settings = settings
        self.sessions: dict[str, list[dict]] = {}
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
        updated_history = [*history, {"role": "user", "content": user_text}, {"role": "assistant", "content": answer_text}]
        self.sessions[session_id] = updated_history[-12:]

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
    def _is_other_index_constituent_query(text: str) -> bool:
        q = text.lower()
        methodology_context_markers = [
            "migrate",
            "migration",
            "eligibility",
            "addition",
            "deletion",
            "screen",
            "criteria",
            "rebalancing",
            "methodology",
            "policy",
        ]
        if any(marker in q for marker in methodology_context_markers):
            return False

        index_terms = [
            "nasdaq",
            "nasdaq-100",
            "ndx",
            "dow",
            "djia",
            "russell",
            "ftse",
            "nikkei",
            "stoxx",
            "dax",
            "cac",
            "tsx",
            "sensex",
            "s&p 400",
            "s&p 600",
            "s&p midcap",
            "s&p smallcap",
            "composite 1500",
            "total market index",
            "tmi",
        ]
        asks_constituents = any(
            token in q
            for token in [
                "constituents",
                "members",
                "stocks",
                "companies",
                "names",
                "top",
                "rank",
                "lowest",
                "highest",
            ]
        )
        mentions_other_index = any(token in q for token in index_terms)
        mentions_sp_numeric_other = bool(
            re.search(r"\bs&p\s*(\d{2,4})\b", q) and not re.search(r"\bs&p\s*500\b", q)
        ) or bool(re.search(r"\bsp(\d{2,4})\b", q) and "sp500" not in q)
        mentions_sp500 = bool(re.search(r"\bs&p\s*500\b|\bsp500\b|\bs&p500\b", q))
        return (mentions_other_index or mentions_sp_numeric_other) and asks_constituents and not mentions_sp500

    @staticmethod
    def _is_sp500_constituent_list_query(text: str) -> bool:
        q = text.lower()
        methodology_context_markers = [
            "migrate",
            "migration",
            "eligibility",
            "addition",
            "deletion",
            "screen",
            "criteria",
            "rebalancing",
            "methodology",
            "policy",
        ]
        if any(marker in q for marker in methodology_context_markers):
            return False

        mentions_sp500 = bool(re.search(r"\bs&p\s*500\b|\bsp500\b|\bs&p500\b", q))
        asks_list = any(
            token in q
            for token in [
                "constituents",
                "members",
                "member list",
                "stocks in",
                "companies in",
                "names in",
                "what is in",
                "what's in",
                "what are in",
                "show me",
                "list",
                "all",
            ]
        )
        return mentions_sp500 and asks_list

    @staticmethod
    def _is_top_member_query(text: str) -> bool:
        q = text.lower()
        return any(
            phrase in q
            for phrase in [
                "top member",
                "top name",
                "top constituent",
                "first constituent",
                "first member",
                "highest constituent",
                "largest constituent",
            ]
        )

    @staticmethod
    def _is_sector_count_query(text: str) -> bool:
        q = text.lower()
        mentions_sp500 = bool(re.search(r"\bs&p\s*500\b|\bsp500\b|\bs&p500\b", q))
        sector_terms = [
            "sector",
            "technology",
            "tech",
            "healthcare",
            "health care",
            "industrials",
            "financial",
            "consumer",
            "utilities",
            "energy",
            "real estate",
            "materials",
            "communication",
        ]
        return "how many" in q and any(term in q for term in sector_terms) and mentions_sp500

    @staticmethod
    def _is_exchange_lookup_query(text: str) -> bool:
        q = text.lower()
        return "exchange" in q and any(
            p in q
            for p in [
                "belongs to",
                "belong to",
                "listed on",
                "trades on",
                "trade on",
                "exchange does",
            ]
        )

    @staticmethod
    def _is_membership_query(text: str) -> bool:
        q = text.lower()
        if any(p in q for p in ["top member", "top constituent", "first member", "first constituent"]):
            return False
        return bool(
            re.search(r"\bis\s+.+\s+in\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bdoes\s+.+\s+belong\s+to\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bis\s+.+\s+currently\s+in\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bis\s+.+\s+part\s+of\s+(?:the\s+)?s&p\s*500\b", q)
            or re.search(r"\bis\s+.+\s+member\s+of\s+(?:the\s+)?s&p\s*500\b", q)
            or ("constituent" in q and "s&p" in q and "is" in q)
        )

    @staticmethod
    def _is_rank_lookup_query(text: str) -> bool:
        q = text.lower()
        has_rank_language = any(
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
                "where is",
                "what rank",
            ]
        )
        has_ordinal_rank_language = bool(
            re.search(r"\b\d{1,3}(?:st|nd|rd|th)\s+(?:stock|member|constituent|name|company)\b", q)
            or re.search(r"\b(?:stock|member|constituent|name|company)\s+number\s+\d{1,3}\b", q)
            or re.search(r"\bwhat\s+is\s+the\s+\d{1,3}(?:st|nd|rd|th)\b", q)
        )
        mentions_sp500 = bool(re.search(r"\bs&p\s*500\b|\bsp500\b|\bs&p500\b", q))
        return (has_rank_language or has_ordinal_rank_language) and mentions_sp500

    @staticmethod
    def _asks_for_all_constituents(text: str) -> bool:
        q = text.lower()
        return "all" in q and any(token in q for token in ["constituent", "members", "stocks", "companies", "names"])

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
            if match:
                try:
                    value = int(match.group(1))
                except ValueError:
                    continue
                if value > 0:
                    return value
        return None

    @staticmethod
    def _is_short_constituent_followup_query(text: str) -> bool:
        q = text.lower().strip()
        if not q:
            return False
        if not re.search(r"\btop\s+\d{1,3}\b", q):
            return False
        blockers = [
            "sector",
            "industry",
            "rule",
            "criteria",
            "weight",
            "return",
            "forecast",
            "buy",
            "sell",
            "deletion",
            "addition",
            "eligibility",
        ]
        return not any(token in q for token in blockers)

    def _is_constituent_data_query(self, text: str) -> bool:
        return any(
            [
                self._is_sp500_constituent_list_query(text),
                self._is_top_member_query(text),
                self._is_sector_count_query(text),
                self._is_exchange_lookup_query(text),
                self._is_membership_query(text),
                self._is_rank_lookup_query(text),
                self._is_ticker_identity_query(text),
                self._is_short_constituent_followup_query(text),
            ]
        )

    def _is_ticker_identity_query(self, text: str) -> bool:
        lowered = text.lower().strip()
        asks_identity = bool(
            re.search(r"^\s*(?:what|who)\s+is\s+.+\??\s*$", text, re.IGNORECASE)
            or re.search(r"^\s*what\s+(?:stock|company|ticker|symbol)\s+is\s+.+\??\s*$", text, re.IGNORECASE)
            or re.search(r"^\s*tell\s+me\s+about\s+.+\s*$", text, re.IGNORECASE)
        )
        if not asks_identity:
            return False

        # Explicit direct-symbol ask, e.g. "what is AAPL?"
        if re.search(r"^\s*(?:what|who)\s+is\s+[A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?\??\s*$", text, re.IGNORECASE):
            return True

        # Route to constituent identity only when stock intent is explicit.
        stock_intent_tokens = {"ticker", "symbol", "stock", "company", "constituent", "member", "in s&p 500"}
        return any(token in lowered for token in stock_intent_tokens)

    def _constituents_unavailable_message(self) -> str:
        return (
            "I couldn't access the current S&P 500 constituent list right now. "
            "Please refresh the local constituent source file and try again."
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

    def _handle_constituent_query(self, user_text: str) -> tuple[str, str]:
        if not self.constituents.is_available:
            return self._constituents_unavailable_message(), "in_scope"

        if self._is_other_index_constituent_query(user_text):
            return self.OTHER_INDEX_CONSTITUENT_MESSAGE, "oos"

        if self._is_sector_count_query(user_text):
            sector, count = self.constituents.count_by_sector(user_text)
            if not sector:
                return (
                    "I can count constituents by sector, but I couldn’t identify the sector name in your question.",
                    "in_scope",
                )
            return (
                f"There are {count} {sector} companies in the current S&P 500 constituent list.",
                "in_scope",
            )

        if self._is_top_member_query(user_text):
            record = self.constituents.top_member()
            if record is None:
                return self._constituents_unavailable_message(), "in_scope"
            return (
                f"The top S&P 500 member in the current snapshot (row-order ranking) is "
                f"{record.display_name} ({record.symbol}).",
                "in_scope",
            )

        if self._is_ticker_identity_query(user_text):
            label, present, record = self.constituents.membership_check(user_text)
            if not label:
                return (
                    "I can help with ticker lookups if you share a symbol, for example `AAPL`.",
                    "in_scope",
                )
            if present and record is not None:
                return (
                    f"{record.symbol} is the ticker symbol for {record.display_name}, "
                    "a current constituent of the S&P 500.",
                    "in_scope",
                )
            return (self._constituent_not_found_message(label), "in_scope")

        if self._is_rank_lookup_query(user_text):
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
                    f"The stock at position {position} in the current S&P 500 constituent list is "
                    f"{record.display_name} ({record.symbol}).",
                    "in_scope",
                )
            if any(token in lowered for token in ["lowest", "bottom", "last"]):
                record, rank = self.constituents.lowest_member()
                if record is None:
                    return self._constituents_unavailable_message(), "in_scope"
                return (
                    f"The lowest-ranked member in the current S&P 500 constituent list is "
                    f"{record.display_name} ({record.symbol}) at position {rank}.",
                    "in_scope",
                )
            if any(token in lowered for token in ["highest", "top", "first"]):
                record = self.constituents.top_member()
                if record is None:
                    return self._constituents_unavailable_message(), "in_scope"
                return (
                    f"The highest-ranked member in the current S&P 500 constituent list is "
                    f"{record.display_name} ({record.symbol}) at position 1.",
                    "in_scope",
                )

            label, rank, record = self.constituents.rank_lookup(user_text)
            if not label:
                return (
                    "I can check ranking position if you include a ticker or company name in your question.",
                    "in_scope",
                )
            if rank is None or record is None:
                return (self._constituent_not_found_message(label), "in_scope")
            return (
                f"{record.display_name} ({record.symbol}) is at position {rank} "
                "in the current S&P 500 constituent list.",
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
                return (self._constituent_not_found_message(symbol), "in_scope")
            return (
                f"{symbol} belongs to exchange `{exchange}` in the current S&P 500 constituent list.",
                "in_scope",
            )

        if self._is_membership_query(user_text):
            label, present, record = self.constituents.membership_check(user_text)
            if not label:
                return (
                    "I can check S&P 500 membership, but I need a ticker or company name in your question.",
                    "in_scope",
                )
            if present and record is not None:
                return (
                    f"Yes. {record.display_name} ({record.symbol}) is in the current S&P 500 constituent list.",
                    "in_scope",
                )
            return (self._constituent_not_found_message(label), "in_scope")

        if self._is_sp500_constituent_list_query(user_text) or self._asks_for_all_constituents(user_text):
            return self._constituent_list_answer(user_text), "in_scope"

        return (
            "I can help with S&P 500 constituent checks for membership, rank, exchange, sector counts, and top names. "
            "A practical next step is asking something like `what is AAPL`, `is AAPL in the S&P 500`, or `show top 5 names in S&P 500`.",
            "in_scope",
        )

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
    def _extract_recent_ticker_from_history(history: list[dict]) -> str | None:
        ticker_pattern = re.compile(r"\b([A-Z]{1,5}(?:-[A-Z]{1,2})?)\b")
        skip = {"S", "P", "SP", "ETF", "USD", "ET", "PM", "AND", "THE"}
        for turn in reversed(history[-8:]):
            content = (turn.get("content") or "")
            for token in ticker_pattern.findall(content):
                if token in skip:
                    continue
                return token
        return None

    def _conversational_reply(self, text: str, history: list[dict]) -> str | None:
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
        if (
            history
            and len(t.split()) <= 6
            and any(token in t for token in ["stock", "company", "ticker", "yes", "yeah", "correct", "right", "its", "it's"])
        ):
            recent_ticker = self._extract_recent_ticker_from_history(history)
            if recent_ticker:
                label, present, record = self.constituents.membership_check(recent_ticker)
                if present and record is not None:
                    return (
                        f"Exactly. {record.symbol} is the ticker symbol for {record.display_name}, "
                        "and it is currently in the S&P 500."
                    )
                if label:
                    return self._constituent_not_found_message(label)
        if (
            len(t.split()) <= 3
            and "?" not in t
            and not has_methodology_intent
            and not re.search(r"^\s*(?:what|who)\s+is\s+.+$", t)
            and not re.search(r"^\s*tell\s+me\s+about\s+.+$", t)
        ):
            return (
                "Got it. I can keep this flowing. If this is a ticker follow-up, try `what is AAPL`; "
                "otherwise ask any index-methodology rule and I’ll answer directly."
            )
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
            "Keep specific numeric rules grounded in retrieved evidence."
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
        history = self.sessions.get(sid, [])

        check = classify_user_query(message)
        if check.mode in {"oos", "safety"}:
            safe_answer = self._strip_meta_artifacts(check.fallback_answer or "")
            self._store_turn(sid, message, safe_answer)
            return {
                "answer": safe_answer,
                "session_id": sid,
                "citations": [],
                "mode": check.mode,
            }

        if self._is_other_index_constituent_query(message):
            answer = self._strip_meta_artifacts(self.OTHER_INDEX_CONSTITUENT_MESSAGE)
            self._store_turn(sid, message, answer)
            return {
                "answer": answer,
                "session_id": sid,
                "citations": [],
                "mode": "oos",
            }

        if self._is_constituent_data_query(message):
            answer, mode = self._handle_constituent_query(message)
            answer = self._strip_meta_artifacts(answer)
            self._store_turn(sid, message, answer)
            return {
                "answer": answer,
                "session_id": sid,
                "citations": [],
                "mode": mode,
            }

        conversational = self._conversational_reply(message, history)
        if conversational is not None:
            conversational = self._strip_meta_artifacts(conversational)
            self._store_turn(sid, message, conversational)
            return {
                "answer": conversational,
                "session_id": sid,
                "citations": [],
                "mode": "in_scope",
            }

        if self.index is None:
            answer = self._strip_meta_artifacts("Retrieval artifacts are missing. Run `uv run ingest` and ask again.")
            self._store_turn(sid, message, answer)
            return {
                "answer": answer,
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
        answer = self._strip_meta_artifacts(answer)

        if query_mode == "ticker_decision":
            answer = self._ensure_ticker_decision_fields(answer)

        self._store_turn(sid, message, answer)

        citations = [
            {"chunk_id": c.chunk_id, "score": round(s, 4), "section": c.section}
            for c, s in retrieved
        ]
        return {"answer": answer, "session_id": sid, "citations": citations, "mode": "in_scope"}

    def clear(self, session_id: str):
        self.sessions.pop(session_id, None)
