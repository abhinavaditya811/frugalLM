"""Confidence-based escalation — the alternative to upfront difficulty scoring.

Strategy (DESIGN §7.1): skip predicting difficulty from text. Route everything to
the cheap tier first, judge the answer's quality, and escalate to premium only when
the cheap answer is weak. The signal is the actual answer, not a proxy for it.

Architecture invariant (DESIGN §8): this module holds NO pricing and makes NO HTTP
calls. Like the classifier's stage-2 fallback, it receives its `call_fn` (how to run
a tier) and `judge` (how to score an answer) by injection. The cost math for the
two-call escalation case lives in app.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

# call_fn(tier, query) -> a provider result object (LLMResult, but typed loosely so
# this module needn't import providers). judge(result) -> True if the answer is
# good enough to keep (no escalation needed).
CallFn = Callable[[int, str], Any]
Judge = Callable[[Any], bool]

_REFUSAL_RE = re.compile(
    r"\b(i (?:can'?t|cannot|am unable)|i'?m not able|as an ai)\b", re.IGNORECASE
)
_HEDGE_RE = re.compile(
    r"\b(i'?m not sure|not certain|it depends|hard to say|i don'?t know|unclear)\b",
    re.IGNORECASE,
)
_MIN_GOOD_CHARS = 40  # answers shorter than this read as non-answers


def heuristic_judge(result: Any) -> bool:
    """Default judge: cheap length/refusal/hedging checks (DESIGN §7.1).

    Returns True when the cheap answer looks adequate. Swap in an LLM-as-judge or a
    logprob-confidence signal for production — the signature is the contract."""
    text = (getattr(result, "text", "") or "").strip()
    if len(text) < _MIN_GOOD_CHARS:
        return False
    if _REFUSAL_RE.search(text) or _HEDGE_RE.search(text):
        return False
    return True


@dataclass
class EscalationOutcome:
    """What happened, for the caller to turn into a response + telemetry.

    `cheap` is always present (we always try tier 1 first). `premium` is set only
    when we escalated. `escalated` says which path ran; `final` is the answer to
    return to the user."""

    cheap: Any
    premium: Any | None
    escalated: bool
    final: Any


def route_with_escalation(
    query: str,
    call_fn: CallFn,
    judge: Judge = heuristic_judge,
    cheap_tier: int = 1,
    premium_tier: int = 2,
) -> EscalationOutcome:
    """Run the cheap tier, judge it, escalate to premium only if it's weak.

    Note the cost trade-off (DESIGN §7.1): escalated queries pay for TWO calls, so
    this only wins when the cheap tier resolves a large fraction unaided. The caller
    should track cost-per-*resolved*-query, not cost-per-call."""
    cheap = call_fn(cheap_tier, query)
    if judge(cheap):
        return EscalationOutcome(cheap=cheap, premium=None, escalated=False, final=cheap)

    premium = call_fn(premium_tier, query)
    return EscalationOutcome(cheap=cheap, premium=premium, escalated=True, final=premium)
