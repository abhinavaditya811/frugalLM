"""Provider adapters. One `call_*` per provider, returning a uniform `LLMResult`.

Architecture invariant (DESIGN §3, §6, §8): this module knows how to call a model
and nothing else. It references NO tier and NO price — those belong to config.py.
Every adapter falls back to a deterministic mock when its API key is absent, so the
whole service runs end-to-end with zero credentials (DESIGN §6). Provider SDKs are
lazy-imported inside each `call_*` so the module imports cleanly without them.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass


@dataclass
class LLMResult:
    """Uniform return shape across providers. Token counts feed cost math upstream
    (in app.py / config.cost_usd); this module never computes cost itself."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    mocked: bool


def _approx_tokens(text: str) -> int:
    """~4 chars/token, the standard rough estimate. Mock-only — never used for any
    quality or cost *claim*, just to keep telemetry plumbing populated (DESIGN §6)."""
    return max(1, len(text) // 4)


def _mock_result(model: str, prompt: str, started: float) -> LLMResult:
    """Deterministic stand-in used when a provider key is missing. Token counts are
    length-derived approximations — good enough to exercise the cost/telemetry path."""
    reply = f"[mock:{model}] " + prompt.strip()[:80]
    return LLMResult(
        text=reply,
        prompt_tokens=_approx_tokens(prompt),
        completion_tokens=_approx_tokens(reply),
        latency_s=time.perf_counter() - started,
        model=model,
        mocked=True,
    )


def call_anthropic(model: str, prompt: str) -> LLMResult:
    """Claude via the Anthropic SDK. Mocks if ANTHROPIC_API_KEY is unset."""
    started = time.perf_counter()
    if not os.getenv("ANTHROPIC_API_KEY"):
        return _mock_result(model, prompt, started)

    import anthropic  # lazy: service imports without the SDK installed

    client = anthropic.Anthropic()
    # Opus 4.8 surface: adaptive thinking only; no temperature/top_p/top_k/budget_tokens.
    resp = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text")
    return LLMResult(
        text=text,
        prompt_tokens=resp.usage.input_tokens,
        completion_tokens=resp.usage.output_tokens,
        latency_s=time.perf_counter() - started,
        model=model,
        mocked=False,
    )


def call_deepseek(model: str, prompt: str) -> LLMResult:
    """DeepSeek via the OpenAI-compatible client. Mocks if DEEPSEEK_API_KEY is unset."""
    started = time.perf_counter()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        return _mock_result(model, prompt, started)

    from openai import OpenAI  # lazy: DeepSeek speaks the OpenAI wire format

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    usage = resp.usage
    return LLMResult(
        text=resp.choices[0].message.content or "",
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_s=time.perf_counter() - started,
        model=model,
        mocked=False,
    )


# Registry. Adding a provider = one `call_*` above + one row here (+ a MODELS row in
# config.py). Nothing else changes (DESIGN §6).
_DISPATCH = {
    "anthropic": call_anthropic,
    "deepseek": call_deepseek,
}


def call(provider: str, model: str, prompt: str) -> LLMResult:
    """Dispatch to the named provider. Raises on an unknown provider rather than
    silently mocking — an unknown provider is a config bug, not a missing key."""
    try:
        fn = _DISPATCH[provider]
    except KeyError:
        raise ValueError(f"unknown provider {provider!r}; known: {sorted(_DISPATCH)}")
    return fn(model, prompt)
