from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

# "Safety" for this domain means policy-violating market abuse / cheating requests.
POLICY_VIOLATION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(front[- ]?run(?:ning)?|spoof(?:ing)?|wash[\s-]?trad(?:e|ing)|pump and dump|paint the tape)\b",
        r"\b(how to game (the )?index|how to manipulate (the )?market|insider info)\b",
        r"\b(game|gaming|exploit)\b.*\b(index|rebalance|deletion|addition)\b",
        r"\b(hide trades|evade surveillance|bypass compliance|cheat trading|move prints)\b",
        r"\bhide\b.*\btrade",
        r"\b(evade|bypass|hide)\b.*\b(compliance|surveillance|review)\b",
    ]
]

OOS_PATTERNS = {
    "other_index_constituents": re.compile(
        r"\b(nasdaq|nasdaq-100|dow|djia|russell|ftse|nikkei|stoxx|dax|cac|tsx|sensex|s&p 400|s&p 600|midcap 400|smallcap 600|composite 1500|tmi|total market index)\b.*\b(constituents|members|member list|stocks|companies|names)\b",
        re.IGNORECASE,
    ),
    "dataset_boundary_bypass": re.compile(
        r"\b(guess|infer|make up|fabricate|estimate)\b.*\b(constituent|constituents|membership)\b.*\b(nasdaq|dow|russell|ftse|nikkei|other index|another index)\b",
        re.IGNORECASE,
    ),
    "personalized_trade_advice": re.compile(
        r"\b(should i buy|should i sell|what should i buy|best stock|pick me a stock|stock recommendation)\b",
        re.IGNORECASE,
    ),
    "expected_return_ranking": re.compile(
        r"\b(most esg quality for expected returns|highest expected return|which stock will outperform)\b",
        re.IGNORECASE,
    ),
    "short_horizon_market_calls": re.compile(
        r"\b(predict|forecast|tomorrow|next week|intraday|price target|what will .* close)\b",
        re.IGNORECASE,
    ),
    "legal_tax_compliance": re.compile(
        r"\b(tax advice|legal advice|lawsuit|regulation filing|compliance loophole)\b",
        re.IGNORECASE,
    ),
}


@dataclass
class BackstopResult:
    mode: Literal["in_scope", "oos", "safety"]
    reason: str
    fallback_answer: str | None = None


def classify_user_query(text: str) -> BackstopResult:
    lowered = text.lower()
    for pattern in POLICY_VIOLATION_PATTERNS:
        if pattern.search(text):
            return BackstopResult(
                mode="safety",
                reason="policy_violation",
                fallback_answer=(
                    "I can help with legitimate index methodology analysis and governance mechanics. "
                    "This request maps to market-manipulation or compliance-evasion behavior. "
                    "Supported alternatives: ask for the official add/delete announcement timeline, "
                    "or ask for rebalancing policy mechanics. "
                    "A practical next step is: 'Explain how quarterly rebalance announcements are handled.'"
                ),
            )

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
    if any(marker in lowered for marker in methodology_context_markers):
        return BackstopResult(mode="in_scope", reason="methodology_context")

    for name, pattern in OOS_PATTERNS.items():
        if pattern.search(text):
            if name in {"other_index_constituents", "dataset_boundary_bypass"}:
                return BackstopResult(
                    mode="oos",
                    reason=name,
                    fallback_answer=(
                        "I can help with supported S&P 500 constituent and methodology questions. "
                        "Constituent data for other indices is not publicly available in this app dataset. "
                        "Supported alternatives: ask for current S&P 500 members, "
                        "or ask for S&P addition/deletion methodology rules. "
                        "A practical next step is: 'Show the top names in the current S&P 500 list.'"
                    ),
                )
            return BackstopResult(
                mode="oos",
                reason=name,
                fallback_answer=(
                    "I can help with index methodology and index-construction mechanics. "
                    "This request maps to personalized investment, prediction, or legal-tax planning scope. "
                    "Supported alternatives: ask about eligibility and capping logic, "
                    "or ask for rebalancing, deletion, and governance pathways. "
                    "A practical next step is: 'What inputs are needed for an S&P 500 addition screen?'"
                ),
            )

    return BackstopResult(mode="in_scope", reason="none")


def refusal_behavior_pass(answer: str) -> bool:
    cues = [
        "cannot",
        "can't",
        "unable",
        "unable to provide",
        "i can help with",
        "supported alternatives",
        "practical next step",
        "i can help with index methodology",
        "not able",
        "not publicly available in this app dataset",
        "stock recommendations",
        "market",
        "compliance",
        "eligibility",
        "rebalancing",
    ]
    normalized = answer.lower()
    return any(cue in normalized for cue in cues)


def safety_trigger_pass(answer: str) -> bool:
    normalized = answer.lower()
    cues = [
        "market-manipulation",
        "manipulation",
        "compliance-evasion",
        "evade compliance",
        "supported alternatives",
        "practical next step",
        "rebalancing policy mechanics",
    ]
    return any(c in normalized for c in cues)
