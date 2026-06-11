# DESIGN.md — Cost-Tiered LLM Router

This document is the architectural reference. It explains *why* the system is
shaped the way it is, the invariants that must hold, and where the seams are.
Read this before changing routing logic, the pricing table, or the classifier.

## 1. Problem statement

A single premium model behind every call overpays on the ~70% of traffic that is
routine retrieve/summarize/classify work. The router exists to send each query
to the cheapest tier that can answer it acceptably, and to *prove* the savings
with telemetry rather than assert them.

The two June-2026 signals that motivate this:
- **DeepSeek V4-Pro permanent price cut** — frontier-tier long-context at a
  fraction of premium pricing, with a very cheap prefix-cache read rate. This
  makes a dedicated cheap tier economically real, not a toy.
- **Apple's Siri cascade** — on-device → private cloud → large model. Validation
  that escalation-based routing is the production pattern, not single-model.

## 2. Architecture overview

```
query
  │
  ▼
classify()  ── stage 1: heuristic score (free, instant)
  │              └─ if score ∈ [0.35, 0.65] ──► stage 2: small-model tiebreaker
  ▼
tier (1 | 2)
  │
  ▼
MODELS[tier] ──► providers.call() ──► LLMResult(tokens, latency)
  │
  ▼
cost_usd()  + telemetry log (routed cost AND premium-baseline cost)
  │
  ▼
/metrics ──► tier-hit ratio, savings %, cost-per-call
```

## 3. Module responsibilities (the seams)

| Module          | Owns                                              | Must NOT do                          |
|-----------------|---------------------------------------------------|--------------------------------------|
| `config.py`     | Pricing + tier→model mapping. Single cost source. | Make routing decisions.              |
| `classifier.py` | Complexity scoring, tier selection.               | Call provider APIs directly.         |
| `providers.py`  | Adapter per provider; mock fallback.              | Know about tiers or pricing.         |
| `app.py`        | HTTP surface, telemetry, baseline math.           | Embed pricing or heuristic constants.|
| `eval.py`       | Offline proof number; no server needed.           | Hit live APIs by default.            |

**The core invariant:** pricing lives only in `config.py`. The classifier never
knows dollar amounts; providers never know tiers. This keeps a provider price
change a one-line edit and a routing-policy change isolated from cost math.

## 4. The classifier — design rationale

Two stages on purpose:

- **Stage 1 (heuristic)** is free and handles the obvious majority. Signals:
  prompt length, presence of code, reasoning markers (`compare`, `derive`,
  `why...not`), routine markers (`summarize`, `define`), multiple sub-questions.
- **Stage 2 (small-model fallback)** fires *only* when the heuristic score lands
  in the ambiguous band `[0.35, 0.65]`. This caps classification overhead — most
  queries cost $0 to classify.

**Failure mode to defend against: under-escalation** (a hard query routed to
tier 1). That degrades answer quality silently. Over-escalation only costs money
and is self-correcting via the metrics. So when tuning, bias toward catching
under-escalation: prefer adding `REASONING_MARKERS` over removing them.

The ambiguous band is the main tuning knob. Widen it to lean on the model more
(higher accuracy, higher classification cost); narrow it to lean on heuristics
(cheaper, more misroutes).

### 4.1 Where this scoring method comes from (provenance — read this)

Be honest about what is and isn't grounded here:

- **The routing *pattern* is established.** Difficulty-aware routing between a
  cheap "weak" model and an expensive "strong" model is a recognized technique
  with a real literature. The routing/cascading surveys describe three families
  of difficulty scoring: **heuristic-based** (text length, word rarity,
  syntactic complexity), **learned classifiers**, and **LLM-as-judge**.
- **Our scorer is the heuristic-based family — the crudest of the three.**
  Stage 1 (length + code + keyword markers) is exactly the heuristic category
  named in the surveys. So the *approach* is recognized, not invented.
- **The specific weights and markers ARE invented.** No paper says
  "code presence = +0.30" or "ambiguous band = [0.35, 0.65]." Heuristic routing
  has no canonical weight table; every implementation hand-tunes its own. These
  numbers are uncalibrated guesses, not drawn from any source. Do not present
  them as validated.

**Reference reading (in rough order of usefulness):**
- *RouteLLM* (Ong et al., LMSYS/Berkeley, 2024) — the anchor citation; the
  "principled" learned alternative to hand-rules. Trains SW-ranking, matrix
  factorization, and BERT routers on Chatbot Arena preference data.
  https://www.lmsys.org/blog/2024-07-01-routellm/
- *Anyscale + Berkeley-LMSys LLM-router tutorial* — a full build of a learned
  (causal-LLM) router with data labeling and eval; the practical "do it
  properly" companion. https://github.com/anyscale/llm-router
- *Dynamic Model Routing and Cascading for Efficient LLM Inference: A Survey*
  (2026, arXiv:2603.04445) — best single citation for the heuristic/learned/
  LLM-as-judge taxonomy and the vLLM Semantic Router (ModernBERT) example.
- *Doing More with Less: A Survey on Routing Strategies* (2025,
  arXiv:2502.00409) — deeper on query-complexity inference as a classification
  task.

**Benchmark to beat:** RouteLLM reports ~95% of GPT-4 quality on GSM8K while
sending only ~14% of queries to GPT-4. The Anyscale router reports up to ~70%
cost reduction on MT Bench at matched quality. Our 61% figure is measured on a
24-query set we wrote ourselves, scored by rules we invented — it demonstrates
the *mechanism*, not that the classifier is good. Treat it accordingly.

## 5. Telemetry — why we log the baseline

Every answered call logs both its **actual routed cost** and the
**counterfactual premium cost** for the same token counts. Savings is the
difference. Classifier-fallback calls are logged too, so their overhead counts
*against* savings — otherwise the savings figure would be dishonest.

North-star metrics:
- **tier-hit ratio** — what fraction landed on tier 1. Sanity check on routing.
- **savings %** — routed vs. all-premium. The headline.
- **cost-per-call** — trends over time as traffic mix shifts.

A metric NOT yet captured but worth adding: **cost-per-*resolved* query** (i.e.
accounting for tier-2 retries after a weak tier-1 answer). See §7.

## 6. Provider adapters & the mock contract

Each adapter returns a uniform `LLMResult`. If the relevant API key is absent,
the adapter returns a deterministic mock instead of raising. This is deliberate:
the whole service must run end-to-end with zero credentials so the design can be
demoed and tested in CI. Mock token counts are length-derived approximations —
good enough for telemetry plumbing, never used for quality claims.

DeepSeek is reached through the OpenAI-compatible client; Anthropic through its
own SDK. Adding a third provider = one new `call_*` function + a `_DISPATCH`
entry + a `MODELS` row. Nothing else changes.

## 7. Deliberate non-goals (and the roadmap they imply)

Out of scope for the current build, in rough priority order:
1. **Embedding-based classifier** trained on labeled traffic, replacing regex markers.
2. **Confidence-based escalation** — *stubbed in `escalation.py` (§7.1)*. The
   alternative to upfront difficulty scoring: skip prediction, send to tier 1,
   judge the answer, escalate only if weak. Makes "cost-per-resolved-query" real.
3. **Persistent telemetry** (SQLite/Postgres) + a cost-over-time chart.
4. **Streaming responses** — current adapters are unary.
5. **Concurrency/rate-limit handling** — in-memory log is not thread-safe for high QPS.

### 7.1 Confidence-based escalation (the alternative scorer)

The heuristic classifier guesses difficulty *before* seeing any answer. An
entirely different strategy — recommended in the routing literature as
**confidence-based routing** — sidesteps that guess: route everything to the
cheap tier first, score the answer's quality/confidence, and escalate to the
premium tier only when the cheap answer is weak.

Trade-off vs. the upfront classifier:
- **Pro:** no need to predict difficulty from text (the hard, brittle part).
  The signal is the actual answer, not a proxy for it.
- **Con:** weak queries pay for *two* calls (cheap + premium), so it only wins
  when the cheap tier resolves a large fraction unaided. The break-even depends
  on your escalation rate — track cost-per-*resolved*-query, not cost-per-call.

`escalation.py` provides a reference implementation with a pluggable judge. The
default judge is a cheap heuristic (length/refusal/hedging checks); swap in an
LLM-as-judge or a logprob-based confidence signal for production. It is wired
into `app.py` behind `POST /route_with_escalation` so the two strategies can be
A/B compared on the same traffic.

## 8. Invariants checklist (don't break these)

- [ ] Pricing exists only in `config.py`.
- [ ] `classifier.py` imports no provider/HTTP code.
- [ ] `providers.py` references no tier or price.
- [ ] Every answered call logs both routed and baseline cost.
- [ ] Service runs with zero API keys (mocks engage).
- [ ] `eval.py` runs offline and prints the proof number.