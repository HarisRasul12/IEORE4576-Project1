from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ConstituentRecord:
    exchange: str
    symbol: str
    shortname: str
    longname: str
    sector: str
    industry: str
    weight: float | None

    @property
    def display_name(self) -> str:
        return self.longname or self.shortname or self.symbol


class Sp500ConstituentsStore:
    REQUIRED_COLUMNS = {
        "Exchange",
        "Symbol",
        "Sector",
        "Shortname",
        "Longname",
        "Weight",
    }

    SECTOR_ALIASES = {
        "tech": "Technology",
        "technology": "Technology",
        "health": "Healthcare",
        "healthcare": "Healthcare",
        "health care": "Healthcare",
        "industrials": "Industrials",
        "industrial": "Industrials",
        "financials": "Financial Services",
        "financial": "Financial Services",
        "financial services": "Financial Services",
        "consumer cyclical": "Consumer Cyclical",
        "consumer discretionary": "Consumer Cyclical",
        "consumer defensive": "Consumer Defensive",
        "communication": "Communication Services",
        "communication services": "Communication Services",
        "utilities": "Utilities",
        "real estate": "Real Estate",
        "energy": "Energy",
        "materials": "Basic Materials",
        "basic materials": "Basic Materials",
    }

    def __init__(self, csv_path: Path, max_display: int = 10):
        self.csv_path = csv_path
        self.max_display = max_display
        self._loaded = False
        self._records: list[ConstituentRecord] = []
        self._symbols: set[str] = set()
        self._symbol_to_rank: dict[str, int] = {}
        self._load_error: str | None = None

    @property
    def load_error(self) -> str | None:
        self._ensure_loaded()
        return self._load_error

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return not self._load_error and bool(self._records)

    @property
    def total_count(self) -> int:
        self._ensure_loaded()
        return len(self._records)

    def top_members(self, limit: int | None = None) -> list[ConstituentRecord]:
        self._ensure_loaded()
        if self._load_error:
            return []
        cap = self.max_display if limit is None else max(1, min(limit, self.max_display))
        return self._records[:cap]

    def top_member(self) -> ConstituentRecord | None:
        members = self.top_members(limit=1)
        return members[0] if members else None

    def member_at_position(self, position: int) -> ConstituentRecord | None:
        self._ensure_loaded()
        if self._load_error or not self._records:
            return None
        if position < 1 or position > len(self._records):
            return None
        return self._records[position - 1]

    def lowest_member(self) -> tuple[ConstituentRecord | None, int]:
        self._ensure_loaded()
        if self._load_error or not self._records:
            return None, 0
        rank = len(self._records)
        return self._records[-1], rank

    def position_lookup(self, text: str) -> int | None:
        self._ensure_loaded()
        if self._load_error or not self._records:
            return None

        patterns = [
            r"\b(\d{1,3})(?:st|nd|rd|th)\s+(?:stock|member|constituent|name|company)\b",
            r"\b(?:stock|member|constituent|name|company)\s+number\s+(\d{1,3})\b",
            r"\bposition\s+(\d{1,3})\b",
            r"\brank\s+(\d{1,3})\b",
            r"\bwhat\s+is\s+the\s+(\d{1,3})(?:st|nd|rd|th)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            try:
                value = int(match.group(1))
            except ValueError:
                continue
            if value > 0:
                return value
        return None

    def count_by_sector(self, text: str) -> tuple[str | None, int]:
        self._ensure_loaded()
        if self._load_error:
            return None, 0
        target = self._detect_sector(text)
        if not target:
            return None, 0
        count = sum(1 for rec in self._records if rec.sector.lower() == target.lower())
        return target, count

    def unique_sectors(self) -> list[str]:
        self._ensure_loaded()
        if self._load_error:
            return []
        seen: set[str] = set()
        sectors: list[str] = []
        for rec in self._records:
            sector = rec.sector.strip()
            if not sector:
                continue
            lowered = sector.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            sectors.append(sector)
        return sectors

    def exchange_for_symbol(self, text: str) -> tuple[str | None, str | None]:
        self._ensure_loaded()
        if self._load_error:
            return None, None
        symbol = self._extract_symbol_candidate(text)
        if not symbol:
            symbol = self._extract_symbol(text)
        if not symbol:
            return None, None
        for rec in self._records:
            if rec.symbol == symbol:
                return symbol, rec.exchange
        return symbol, None

    def membership_check(self, text: str) -> tuple[str | None, bool, ConstituentRecord | None]:
        self._ensure_loaded()
        if self._load_error:
            return None, False, None
        symbol = self._extract_symbol_candidate(text)
        if not symbol:
            symbol = self._extract_symbol(text)
        if symbol:
            for rec in self._records:
                if rec.symbol == symbol:
                    return symbol, True, rec
            return symbol, False, None

        name = self._extract_name_fragment(text)
        if not name:
            return None, False, None
        lowered = name.lower()
        for rec in self._records:
            if lowered in rec.shortname.lower() or lowered in rec.longname.lower():
                return rec.display_name, True, rec
        return name, False, None

    def rank_lookup(self, text: str) -> tuple[str | None, int | None, ConstituentRecord | None]:
        self._ensure_loaded()
        if self._load_error:
            return None, None, None

        symbol = self._extract_symbol_candidate(text)
        if not symbol:
            symbol = self._extract_symbol(text)
        if symbol:
            rank = self._symbol_to_rank.get(symbol)
            if rank is None:
                return symbol, None, None
            rec = self._records[rank - 1]
            return symbol, rank, rec

        name = self._extract_name_fragment(text)
        if not name:
            return None, None, None
        lowered = name.lower()
        for idx, rec in enumerate(self._records, start=1):
            if lowered in rec.shortname.lower() or lowered in rec.longname.lower():
                return rec.display_name, idx, rec
        return name, None, None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.csv_path.exists():
            self._load_error = (
                f"S&P 500 constituents CSV not found at `{self.csv_path}`. "
                "Please add or update that file and retry."
            )
            return

        try:
            with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = set(reader.fieldnames or [])
                missing = sorted(self.REQUIRED_COLUMNS - columns)
                if missing:
                    self._load_error = (
                        "S&P 500 constituents CSV schema is invalid. "
                        f"Missing required columns: {', '.join(missing)}."
                    )
                    return

                for row_idx, row in enumerate(reader, start=1):
                    symbol = (row.get("Symbol") or "").strip().upper()
                    if not symbol:
                        continue
                    weight_raw = (row.get("Weight") or "").strip()
                    try:
                        weight = float(weight_raw) if weight_raw else None
                    except ValueError:
                        weight = None
                    record = ConstituentRecord(
                        exchange=(row.get("Exchange") or "").strip(),
                        symbol=symbol,
                        shortname=(row.get("Shortname") or "").strip(),
                        longname=(row.get("Longname") or "").strip(),
                        sector=(row.get("Sector") or "").strip(),
                        industry=(row.get("Industry") or "").strip(),
                        weight=weight,
                    )
                    self._records.append(record)
                    self._symbols.add(symbol)
                    self._symbol_to_rank[symbol] = row_idx
        except Exception as exc:
            self._load_error = (
                "Unable to read S&P 500 constituents CSV due to a parsing error. "
                f"Details: {type(exc).__name__}"
            )
            return

        if not self._records:
            self._load_error = "S&P 500 constituents CSV is empty."

    def _detect_sector(self, text: str) -> str | None:
        lowered = text.lower()

        # Prefer exact sector matches from the dataset, then alias fallback.
        sectors = {rec.sector for rec in self._records if rec.sector}
        for sector in sectors:
            if sector.lower() in lowered:
                return sector
        for alias, canonical in self.SECTOR_ALIASES.items():
            if alias in lowered:
                return canonical
        return None

    def _extract_symbol(self, text: str) -> str | None:
        tokens = re.findall(r"[A-Za-z]{2,5}", text)
        ordered_tokens = list(tokens)
        for token in ordered_tokens:
            symbol = token.upper()
            if symbol in self._symbols:
                return symbol
        return None

    @staticmethod
    def _extract_symbol_candidate(text: str) -> str | None:
        patterns = [
            r"\b(?:symbol|ticker)\s*[:=]?\s*([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\b",
            r"\bexchange\s+does\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+belong\b",
            r"\bdoes\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+belong\b",
            r"\bis\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+currently\s+in\s+(?:the\s+)?s&p\s*500\b",
            r"\bis\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+in\s+(?:the\s+)?s&p\s*500\b",
            r"\bis\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+part\s+of\s+(?:the\s+)?s&p\s*500\b",
            r"\bis\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+(?:a\s+)?member\s+of\s+(?:the\s+)?s&p\s*500\b",
            r"\bis\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\s+(?:a\s+)?constituent\s+of\s+(?:the\s+)?s&p\s*500\b",
            r"\brank\s+of\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\b",
            r"\bposition\s+of\s+([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(1).upper()

        uppercase_tokens = re.findall(r"\b[A-Z]{1,5}(?:-[A-Z]{1,2})?\b", text)
        for token in uppercase_tokens:
            if len(token) == 1:
                continue
            if token not in {"SP", "AND", "THE", "WHAT", "DOES"}:
                return token
        return None

    @staticmethod
    def _extract_name_fragment(text: str) -> str | None:
        lowered = text.lower().strip()
        patterns = [
            r"is\s+(.+?)\s+in\s+(?:the\s+)?s&p\s*500",
            r"is\s+(.+?)\s+currently\s+in\s+(?:the\s+)?s&p\s*500",
            r"is\s+(.+?)\s+part\s+of\s+(?:the\s+)?s&p\s*500",
            r"is\s+(.+?)\s+member\s+of\s+(?:the\s+)?s&p\s*500",
            r"does\s+(.+?)\s+belong\s+to\s+(?:the\s+)?s&p\s*500",
            r"is\s+(.+?)\s+a\s+constituent",
            r"rank\s+of\s+(.+?)\s+in\s+(?:the\s+)?s&p\s*500",
            r"position\s+of\s+(.+?)\s+in\s+(?:the\s+)?s&p\s*500",
            r"^\s*(?:what|who)\s+is\s+(.+?)\s*\??\s*$",
            r"^\s*tell\s+me\s+about\s+(.+?)\s*$",
        ]
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                return match.group(1).strip(" ?!.,")
        return None
