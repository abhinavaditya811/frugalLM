"""Two-stage complexity classifier → tier (1=cheap, 2=premium).

Architecture invariant (DESIGN §3, §4, §8): this module decides tiers from TEXT
FEATURES ONLY. It imports no provider or HTTP code. Stage 2 (the small-model
tiebreaker) is injected as a callable, so the classifier stays pure and testable.

Provenance (DESIGN §4.1): the *approach* — heuristic difficulty scoring on length,
code presence, and keyword markers — is the recognized heuristic-based family from
the routing literature. The specific weights and the [0.35, 0.65] band are invented
and uncalibrated. Treat the numbers as hand-tuned guesses, not validated constants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

# Tuning knobs. Widen the band to lean on the model more (higher accuracy, higher
# classification cost); narrow it to lean on heuristics (cheaper, more misroutes).
# DESIGN §4 specifies [0.35, 0.65]; widened to [0.25, 0.75] for open-ended traffic,
# where most queries don't match the regex markers and are better adjudicated by the
# injected model tiebreaker than guessed by the heuristic.
AMBIGUOUS_LOW = 0.25
AMBIGUOUS_HIGH = 0.75

# Phrases that signal genuine reasoning/synthesis → push toward premium (tier 2).
# To fix an UNDER-escalation miss (a hard query routed cheap), add a pattern here.
REASONING_MARKERS = [
    r"\bcompare\b",
    r"\bcontrast\b",
    r"\bderive\b",
    r"\bprove\b",
    r"\bwhy\b.*\bnot\b",
    r"\btrade[- ]?offs?\b",
    r"\bexplain why\b",
    r"\breason(?:ing)? through\b",
    r"\bstep[- ]by[- ]step\b",
    r"\bimplications?\b",
    r"\bcritique\b",
    r"\bevaluate\b",
    r"\barchitect(?:ure)?\b",
    r"\bdebug\b",
]

# Phrases that signal routine retrieve/summarize/classify work → push toward cheap
# (tier 1). To fix an OVER-escalation miss, add a pattern here or lower a weight.
ROUTINE_MARKERS = [
    r"\bsummariz(?:e|e this|e the)\b",
    r"\btl;?dr\b",
    r"\bdefine\b",
    r"\bwhat is\b",
    r"\bwho is\b",
    r"\bwhen (?:is|was|did)\b",
    r"\blist\b",
    r"\btranslate\b",
    r"\bspell[- ]?check\b",
    r"\brephrase\b",
    r"\bone[- ]line\b",
]

_CODE_RE = re.compile(r"```|\bdef \b|\bclass \b|[{};]\s*$|=>|</?\w+>", re.MULTILINE)
_WORD_RE = re.compile(r"\S+")

# Weights (DESIGN §4.1: invented, not from any paper).
_W_CODE = 0.30
_W_REASONING = 0.50  # per marker, capped below
_W_SUBQUESTIONS = 0.20
_W_ROUTINE = 0.22  # per marker, subtracted
_LONG_WORDS = 80  # length at which the length signal saturates
_W_LENGTH = 0.25


@dataclass
class Classification:
    tier: int
    score: float
    used_fallback: bool


def _count(patterns: list[str], text: str) -> int:
    return sum(1 for p in patterns if re.search(p, text))


def score_query(query: str) -> float:
    """Stage 1 heuristic. Returns a complexity score in [0, 1]; higher = harder."""
    text = query.lower()
    words = len(_WORD_RE.findall(query))

    score = 0.0
    # Length: scales linearly up to _LONG_WORDS, then saturates.
    score += _W_LENGTH * min(1.0, words / _LONG_WORDS)
    # Code presence is a strong complexity signal.
    if _CODE_RE.search(query):
        score += _W_CODE
    # Reasoning markers (capped at 2 so one verbose prompt can't dominate).
    score += _W_REASONING * min(2, _count(REASONING_MARKERS, text))
    # Multiple sub-questions: several '?' or an enumerated/"and ... and" structure.
    if query.count("?") >= 2 or re.search(r"\b1\.\s|\b2\.\s|\band\b.*\band\b", text):
        score += _W_SUBQUESTIONS
    # Routine markers pull back toward cheap.
    score -= _W_ROUTINE * _count(ROUTINE_MARKERS, text)

    return max(0.0, min(1.0, score))


def classify(
    query: str,
    model_fallback: Optional[Callable[[str], int]] = None,
) -> Classification:
    """Two-stage tier decision.

    Stage 1 is free. If the score lands in the ambiguous band [0.35, 0.65] and a
    `model_fallback` is provided, defer to it (stage 2). Otherwise decide on the
    score alone (boundary at the band midpoint).

    `model_fallback(query) -> tier` is injected so this module never touches a
    provider. When absent (e.g. offline eval without a real model), we fall back to
    the heuristic midpoint — which is why eval accuracy is not a real-model number.
    """
    score = score_query(query)

    if score <= AMBIGUOUS_LOW:
        return Classification(tier=1, score=score, used_fallback=False)
    if score >= AMBIGUOUS_HIGH:
        return Classification(tier=2, score=score, used_fallback=False)

    # Ambiguous band.
    if model_fallback is not None:
        return Classification(tier=model_fallback(query), score=score, used_fallback=True)
    midpoint = (AMBIGUOUS_LOW + AMBIGUOUS_HIGH) / 2
    return Classification(tier=2 if score >= midpoint else 1, score=score, used_fallback=False)
