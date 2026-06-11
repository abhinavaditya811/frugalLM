"""FastAPI surface, telemetry, and the cost/baseline math.

Responsibilities (DESIGN §3): the HTTP endpoints, the in-memory telemetry, and the
savings math. This module owns NO pricing constants and NO heuristic constants — it
pulls rates from config.py and thresholds from classifier.py. For every answered
call it logs BOTH the routed cost and the all-premium baseline (DESIGN §5, §8); the
classifier's stage-2 model overhead is logged too, so it counts *against* savings.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

import classifier
import config
import escalation
import providers

app = FastAPI(title="FrugalLM — cost-tiered LLM router")


# --------------------------------------------------------------------------- #
# Telemetry (in-memory, intentionally simple — DESIGN §5, §7).                 #
# --------------------------------------------------------------------------- #
def _new_state() -> dict:
    return {
        "calls": 0,             # answered user queries
        "tier1": 0,             # ...that landed on the cheap tier
        "tier2": 0,             # ...that landed on the premium tier
        "routed_cost": 0.0,     # actual USD spent serving answers
        "baseline_cost": 0.0,   # counterfactual all-premium USD for same tokens
        "classification_cost": 0.0,  # stage-2 model overhead (counts against savings)
        "classification_calls": 0,
        "escalations": 0,       # /route_with_escalation calls that escalated to premium
    }


_state = _new_state()


def _log_answer(tier: int, result: providers.LLMResult) -> tuple[float, float]:
    """Record one answered call: actual routed cost + the premium baseline for the
    same token counts. Returns (routed, baseline) for the response body."""
    routed = config.cost_usd(config.MODELS[tier], result.prompt_tokens, result.completion_tokens)
    baseline = config.cost_usd(
        config.MODELS[config.PREMIUM_TIER], result.prompt_tokens, result.completion_tokens
    )
    _state["calls"] += 1
    _state["tier1" if tier == 1 else "tier2"] += 1
    _state["routed_cost"] += routed
    _state["baseline_cost"] += baseline
    return routed, baseline


def _record_classification(result: providers.LLMResult) -> None:
    """Log the cost of a stage-2 tiebreaker call so its overhead is subtracted from
    savings — otherwise the headline figure would be dishonest (DESIGN §5)."""
    _state["classification_cost"] += config.cost_usd(
        config.CLASSIFIER_MODEL, result.prompt_tokens, result.completion_tokens
    )
    _state["classification_calls"] += 1


# --------------------------------------------------------------------------- #
# Provider wiring (injected into classifier + escalation, which stay HTTP-free).#
# --------------------------------------------------------------------------- #
def _call_tier(tier: int, query: str) -> providers.LLMResult:
    cfg = config.MODELS[tier]
    return providers.call(cfg.provider, cfg.model, query)


def _parse_leading_tier(text: str) -> Optional[int]:
    """Read a tier from a model's reply only when it cleanly leads with the digit
    (a real model following the classify instruction). Mock replies don't, so they
    fall through to the heuristic midpoint — keeping mock mode deterministic."""
    stripped = text.strip()
    if stripped.startswith("1"):
        return 1
    if stripped.startswith("2"):
        return 2
    return None


def _model_fallback(query: str) -> int:
    """Stage-2 classifier tiebreaker (DESIGN §4). Asks the cheap model to label the
    query, logs the overhead, and parses the answer. With no real key the call is
    mocked and unparseable, so we tie-break on the heuristic score's midpoint."""
    prompt = (
        "Classify the complexity of the user query. Reply with exactly '1' if it is "
        "a simple retrieve/summarize/lookup task, or '2' if it needs multi-step "
        f"reasoning, synthesis, or code.\n\nQuery: {query}"
    )
    result = providers.call(
        config.CLASSIFIER_MODEL.provider, config.CLASSIFIER_MODEL.model, prompt
    )
    _record_classification(result)

    tier = _parse_leading_tier(result.text)
    if tier is not None:
        return tier
    midpoint = (classifier.AMBIGUOUS_LOW + classifier.AMBIGUOUS_HIGH) / 2
    # Bias toward catching under-escalation: ties go premium (DESIGN §4).
    return 2 if classifier.score_query(query) >= midpoint else 1


def _llm_judge(query: str, result: providers.LLMResult) -> bool:
    """Optional LLM-as-judge for escalation. Grades the cheap answer *against the
    question* with the cheap model; falls back to the heuristic judge when the grade
    is unparseable (e.g. mocks). Bound to the query via a closure at the call site so
    escalation.py's `judge(result)` contract stays clean."""
    answer = (result.text or "").strip()
    prompt = (
        "You are grading whether the ANSWER correctly and completely resolves the "
        "QUESTION. Reply with exactly 'YES' if it does, or 'NO' if it is wrong, "
        f"incomplete, evasive, or low quality.\n\nQUESTION:\n{query}\n\nANSWER:\n{answer}"
    )
    graded = providers.call(
        config.CLASSIFIER_MODEL.provider, config.CLASSIFIER_MODEL.model, prompt
    )
    _record_classification(graded)
    verdict = graded.text.strip().upper()
    if verdict.startswith("YES"):
        return True
    if verdict.startswith("NO"):
        return False
    return escalation.heuristic_judge(result)


# --------------------------------------------------------------------------- #
# Request/response models.                                                     #
# --------------------------------------------------------------------------- #
class RouteRequest(BaseModel):
    query: str


class EscalationRequest(BaseModel):
    query: str
    use_llm_judge: bool = False


# --------------------------------------------------------------------------- #
# Endpoints.                                                                    #
# --------------------------------------------------------------------------- #
@app.post("/route")
def route(req: RouteRequest) -> dict:
    """Upfront-classification strategy: pick a tier from the query, then answer."""
    decision = classifier.classify(req.query, model_fallback=_model_fallback)
    result = _call_tier(decision.tier, req.query)
    routed, baseline = _log_answer(decision.tier, result)
    return {
        "tier": decision.tier,
        "score": round(decision.score, 3),
        "used_fallback": decision.used_fallback,
        "model": result.model,
        "mocked": result.mocked,
        "answer": result.text,
        "routed_cost_usd": routed,
        "baseline_cost_usd": baseline,
    }


@app.post("/route_with_escalation")
def route_with_escalation(req: EscalationRequest) -> dict:
    """Confidence-based strategy (DESIGN §7.1): cheap first, escalate if weak. The
    two-call cost math for escalated queries lives here, not in escalation.py."""
    judge = (lambda r: _llm_judge(req.query, r)) if req.use_llm_judge else escalation.heuristic_judge
    outcome = escalation.route_with_escalation(
        req.query, call_fn=_call_tier, judge=judge, premium_tier=config.PREMIUM_TIER
    )

    # Routed cost = every call actually made. Baseline = all-premium for the final
    # answer's token counts. Logged into the same telemetry as /route.
    routed = config.cost_usd(config.MODELS[1], outcome.cheap.prompt_tokens, outcome.cheap.completion_tokens)
    if outcome.escalated:
        routed += config.cost_usd(
            config.MODELS[config.PREMIUM_TIER],
            outcome.premium.prompt_tokens,
            outcome.premium.completion_tokens,
        )
        _state["escalations"] += 1
    baseline = config.cost_usd(
        config.MODELS[config.PREMIUM_TIER],
        outcome.final.prompt_tokens,
        outcome.final.completion_tokens,
    )

    _state["calls"] += 1
    _state["tier2" if outcome.escalated else "tier1"] += 1
    _state["routed_cost"] += routed
    _state["baseline_cost"] += baseline

    return {
        "escalated": outcome.escalated,
        "tier": config.PREMIUM_TIER if outcome.escalated else 1,
        "model": outcome.final.model,
        "mocked": outcome.final.mocked,
        "answer": outcome.final.text,
        "routed_cost_usd": routed,
        "baseline_cost_usd": baseline,
    }


@app.get("/metrics")
def metrics() -> dict:
    """North-star metrics (DESIGN §5): tier-hit ratio, savings %, cost-per-call.
    Net routed cost includes classifier overhead so savings is honest."""
    calls = _state["calls"]
    baseline = _state["baseline_cost"]
    net_routed = _state["routed_cost"] + _state["classification_cost"]
    savings_pct = (baseline - net_routed) / baseline * 100 if baseline else 0.0
    return {
        "calls": calls,
        "tier1": _state["tier1"],
        "tier2": _state["tier2"],
        "tier1_ratio": _state["tier1"] / calls if calls else 0.0,
        "escalations": _state["escalations"],
        "classification_calls": _state["classification_calls"],
        "routed_cost_usd": round(_state["routed_cost"], 6),
        "classification_cost_usd": round(_state["classification_cost"], 6),
        "baseline_cost_usd": round(baseline, 6),
        "savings_pct": round(savings_pct, 2),
        "cost_per_call_usd": round(net_routed / calls, 6) if calls else 0.0,
    }


@app.post("/reset")
def reset() -> dict:
    """Clear telemetry (handy between eval runs / demos)."""
    global _state
    _state = _new_state()
    return {"ok": True}
