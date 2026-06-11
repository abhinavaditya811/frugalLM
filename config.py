"""Pricing + tier→model mapping. THE single source of cost truth.

Architecture invariant (DESIGN §3, §8): pricing lives ONLY here. No other module
may hardcode a dollar amount or a per-token rate. Changing a provider's price is a
one-row edit in `MODELS` (or `CLASSIFIER_MODEL`). This module makes no routing
decisions and issues no HTTP calls — it only describes models and computes cost
from token counts.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """How to reach a model and what it costs.

    `provider` is the dispatch key into `providers._DISPATCH` (kept as a plain
    string so config.py never imports provider code). `model` is the id handed to
    that provider. Rates are USD per 1,000,000 tokens — the unit every public
    price sheet quotes, so a price change is a literal copy-paste.
    """

    provider: str
    model: str
    input_per_mtok: float
    output_per_mtok: float


# Tier 1 = cheap, Tier 2 = premium. The classifier picks a tier number; this table
# is the only place that says what a tier actually costs and which model serves it.
#
# Prices below are the June-2026 public rates that motivate the project (DESIGN §1):
#   - DeepSeek V4-Pro (served via the OpenAI-compatible endpoint as `deepseek-chat`)
#     after its permanent price cut — frontier-tier long-context at a fraction of
#     premium pricing.
#   - Claude Opus 4.8 — the premium tier ($5 / $25 per 1M tokens).
MODELS: dict[int, ModelConfig] = {
    1: ModelConfig("deepseek", "deepseek-chat", input_per_mtok=0.28, output_per_mtok=0.42),
    2: ModelConfig("anthropic", "claude-opus-4-8", input_per_mtok=5.00, output_per_mtok=25.00),
}

# The tier every routed call is measured against. Savings = (premium baseline cost)
# minus (actual routed cost) for the same token counts (DESIGN §5).
PREMIUM_TIER = 2

# Stage-2 classifier tiebreaker model (DESIGN §4). It only fires for queries whose
# heuristic score lands in the ambiguous band, so it must be cheap. We reuse the
# tier-1 provider; swap to `ModelConfig("anthropic", "claude-haiku-4-5", 1.00, 5.00)`
# if you want an Anthropic small model instead.
CLASSIFIER_MODEL = ModelConfig(
    "deepseek", "deepseek-chat", input_per_mtok=0.28, output_per_mtok=0.42
)


def cost_usd(model: ModelConfig, prompt_tokens: int, completion_tokens: int) -> float:
    """USD for a single call. The only function that turns tokens into dollars."""
    return (
        prompt_tokens * model.input_per_mtok
        + completion_tokens * model.output_per_mtok
    ) / 1_000_000
