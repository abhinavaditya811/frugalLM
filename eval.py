"""Offline proof number — no server, no API keys required.

Runs the classifier over a fixed 24-query set, routes each through the MOCK
providers (DESIGN §6), and reports the headline figures: tier-hit ratio and
cost-vs-premium savings %. Run after any change (`python eval.py`).

Honesty caveat (CLAUDE.md "Known caveat"): `fake_fallback` below is a deterministic
stub, NOT a real small model. So the tier decisions in the ambiguous band are not
real-model decisions, and the accuracy here demonstrates the *mechanism*, not that
the classifier is good (DESIGN §4.1). For true accuracy, point the eval at the live
`app._model_fallback` (which calls a real model when keys are present).
"""

from __future__ import annotations

import os

# Force the offline/mock path BEFORE importing providers, so the proof number is
# hermetic and reproducible even when provider keys are present in the environment.
# DESIGN §3: eval.py must NOT hit live APIs by default. To measure against a live
# model instead, run with keys set and call app._model_fallback directly.
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("DEEPSEEK_API_KEY", None)

import classifier  # noqa: E402
import config  # noqa: E402
import providers  # noqa: E402

# (query, expected_hard). expected_hard=True means a correct router sends it to the
# premium tier (2). Used only for the under/over-escalation diagnostic — never for
# the savings math.
EVAL_SET: list[tuple[str, bool]] = [
    # --- routine: should land on tier 1 ---
    ("Summarize this paragraph in one line.", False),
    ("Define photosynthesis.", False),
    ("What is the capital of France?", False),
    ("Translate 'good morning' to Spanish.", False),
    ("List three primary colors.", False),
    ("Who is the author of Pride and Prejudice?", False),
    ("Rephrase this sentence more politely.", False),
    ("When did World War II end?", False),
    ("Give me a tl;dr of the meeting notes.", False),
    ("Spell-check this short email.", False),
    ("What is RAG in one sentence?", False),
    ("List the days of the week.", False),
    # --- complex: should land on tier 2 ---
    ("Compare MoE vs dense transformers and explain why one scales better.", True),
    ("Derive the gradient of the softmax cross-entropy loss step by step.", True),
    ("Debug why this Python function returns None:\n```\ndef f(x):\n    y = x*2\n```", True),
    ("Critique the trade-offs of optimistic vs pessimistic locking.", True),
    ("Explain why a B-tree is preferred over a hash index for range queries.", True),
    ("Design the architecture for a multi-tenant rate limiter and justify it.", True),
    ("Prove that the halting problem is undecidable.", True),
    ("Evaluate whether to shard by user_id or by tenant_id, and reason through it.", True),
    ("Why does gradient descent not converge here, and how would you fix it?", True),
    ("Compare and contrast TCP and QUIC for a low-latency video pipeline.", True),
    ("Refactor this class and explain the trade-offs of each change.", True),
    ("Walk through the implications of CAP for a globally-replicated store.", True),
]


def fake_fallback(query: str) -> int:
    """Deterministic stage-2 stub (NO model call). Ties go premium, matching the
    anti-under-escalation bias in app._model_fallback's offline path."""
    midpoint = (classifier.AMBIGUOUS_LOW + classifier.AMBIGUOUS_HIGH) / 2
    return 2 if classifier.score_query(query) >= midpoint else 1


def main() -> None:
    tier1 = tier2 = 0
    routed_cost = baseline_cost = 0.0
    under = []  # hard query routed cheap (a regression to watch — DESIGN §4)
    over = []   # easy query routed premium

    print(f"{'tier':>4}  {'score':>5}  {'fb':>2}  query")
    print("-" * 72)
    for query, expected_hard in EVAL_SET:
        decision = classifier.classify(query, model_fallback=fake_fallback)
        cfg = config.MODELS[decision.tier]
        result = providers.call(cfg.provider, cfg.model, query)  # mock (no keys)

        routed_cost += config.cost_usd(cfg, result.prompt_tokens, result.completion_tokens)
        baseline_cost += config.cost_usd(
            config.MODELS[config.PREMIUM_TIER], result.prompt_tokens, result.completion_tokens
        )

        if decision.tier == 1:
            tier1 += 1
            if expected_hard:
                under.append(query)
        else:
            tier2 += 1
            if not expected_hard:
                over.append(query)

        fb = "y" if decision.used_fallback else " "
        print(f"{decision.tier:>4}  {decision.score:>5.2f}  {fb:>2}  {query.splitlines()[0][:52]}")

    total = tier1 + tier2
    savings = (baseline_cost - routed_cost) / baseline_cost * 100 if baseline_cost else 0.0

    print("-" * 72)
    print(f"queries           : {total}")
    print(f"tier-1 (cheap)    : {tier1}  ({tier1 / total * 100:.1f}%)")
    print(f"tier-2 (premium)  : {tier2}  ({tier2 / total * 100:.1f}%)")
    print(f"routed cost (mock): ${routed_cost:.6f}")
    print(f"premium baseline  : ${baseline_cost:.6f}")
    print(f"SAVINGS vs premium: {savings:.1f}%")
    print(f"under-escalations : {len(under)} (hard query sent to tier 1 — watch this)")
    print(f"over-escalations  : {len(over)} (easy query sent to tier 2)")
    for q in under:
        print(f"   UNDER: {q.splitlines()[0][:60]}")
    for q in over:
        print(f"   OVER : {q.splitlines()[0][:60]}")


if __name__ == "__main__":
    main()
