# FrugalLM — a cost-tiered LLM router

Classify each query's complexity, route it to the cheapest tier that can answer
acceptably, and **prove** the savings with telemetry instead of asserting them.

- **Tier 1 (cheap):** DeepSeek V4-Pro, via its OpenAI-compatible endpoint.
- **Tier 2 (premium):** Claude Opus 4.8.

The service runs end-to-end with **zero API keys** — every provider falls back to a
deterministic mock — so it can be demoed, tested, and eval'd offline.

See `DESIGN.md` for the *why* and the invariants; `CLAUDE.md` for the *how*.

## Quick start

```bash
pip install -r requirements.txt

# The offline proof number — no server, no keys (run after any change)
python eval.py

# The service (mocks, zero keys)
uvicorn app:app --reload
```

### Running against live models

Put your keys in `.env` (copy from `.env.example`; `.env` is gitignored), then export
them into the shell before starting the server — plain `uvicorn` does not read `.env`:

```bash
set -a && source .env && set +a   # export every var in .env
uvicorn app:app --reload
```

A blank key falls back to that provider's mock, so you can run one tier live and one
mocked. `eval.py` deliberately ignores `.env` and forces mocks, keeping the proof
number hermetic (DESIGN §3).

### Endpoints

| Method | Path                      | Purpose                                                        |
|--------|---------------------------|----------------------------------------------------------------|
| POST   | `/route`                  | Upfront classification → answer.                               |
| POST   | `/route_with_escalation`  | Cheap-first, escalate-if-weak (DESIGN §7.1).                   |
| GET    | `/metrics`                | tier-hit ratio, savings %, cost-per-call.                      |
| POST   | `/reset`                  | Clear in-memory telemetry.                                     |

### Which strategy?

- **`/route` (upfront classification)** suits **keyword-clear or known-domain** traffic,
  where the heuristic markers fire reliably. Its blind spot: keyword-free hard tasks
  (math word problems, "write a program…") score near zero and route cheap — verified
  on a diverse MT-Bench sample (see below).
- **`/route_with_escalation` (recommended for open-ended traffic)** doesn't predict
  difficulty — it runs the cheap tier, judges the answer, and escalates only if weak.
  On the same diverse sample it kept cheaply-solvable "hard" tasks cheap and escalated
  only genuine weak answers. Pair it with `use_llm_judge=true`.
  **Caveat:** the default judge grades the cheap model's answer with the *cheap model*
  — a lenient, self-serving judge. For production use an independent/stronger judge or
  a logprob-confidence signal.

```bash
curl -s localhost:8000/route -H 'content-type: application/json' \
  -d '{"query":"Summarize this in one line."}' | jq           # → tier 1
curl -s localhost:8000/route -H 'content-type: application/json' \
  -d '{"query":"Compare MoE vs dense and explain why."}' | jq # → tier 2
curl -s localhost:8000/route_with_escalation -H 'content-type: application/json' \
  -d '{"query":"What is RAG?","use_llm_judge":false}' | jq
curl -s localhost:8000/metrics | jq
curl -s -X POST localhost:8000/reset | jq
```

## Files

| File             | Role                                                                     |
|------------------|--------------------------------------------------------------------------|
| `config.py`      | Pricing + tier→model map. **The only place dollar amounts live.**        |
| `providers.py`   | One `call_*` adapter per provider; uniform `LLMResult`; mock fallback.   |
| `classifier.py`  | Two-stage complexity scorer → tier. Text features only; no HTTP.         |
| `escalation.py`  | Confidence-based escalation (cheap→judge→maybe premium). Injected deps.  |
| `app.py`         | FastAPI surface, in-memory telemetry, routed-vs-baseline cost math.      |
| `eval.py`        | Offline proof number over a fixed 24-query set. No live APIs by default. |

## How it routes (DESIGN §4)

1. **Stage 1 — heuristic (free):** score the query in `[0, 1]` from length, code
   presence, reasoning markers (`compare`, `derive`, `why…not`, …), routine markers
   (`summarize`, `define`, …), and multiple sub-questions.
2. **Stage 2 — small-model tiebreaker:** fires *only* when the score lands in the
   ambiguous band `[0.25, 0.75]` (widened from DESIGN's `[0.35, 0.65]` for open-ended
   traffic). Most queries cost $0 to classify. The fallback is injected, so the
   classifier itself never makes an HTTP call.

The band is the main tuning knob. The bias is toward catching **under-escalation**
(a hard query routed cheap, which silently degrades quality) over over-escalation
(which only costs money and is self-correcting via `/metrics`).

## Sample eval output

`python eval.py` on the current 24-query set (mock providers, deterministic
`fake_fallback` stub):

```
queries           : 24
tier-1 (cheap)    : 12  (50.0%)
tier-2 (premium)  : 12  (50.0%)
routed cost (mock): $0.007688
premium baseline  : $0.011800
SAVINGS vs premium: 34.8%
under-escalations : 0 (hard query sent to tier 1 — watch this)
over-escalations  : 0 (easy query sent to tier 2)
```

**Read this honestly (DESIGN §4.1):** the eval set is a deliberate **50/50** easy/hard
mix — a classifier stress test, not a traffic sample. DESIGN §1 estimates real traffic
is ~70% routine, so a production mix would show a *higher* tier-1 ratio and higher
savings than the 34.8% above. The number demonstrates the *mechanism* (zero
misroutes in either direction here), not that the heuristic weights are calibrated —
they are hand-tuned guesses, and `fake_fallback` is a deterministic stub, not a real
model. For true accuracy, point the eval at the live `app._model_fallback`.

## Architecture invariants (do not break — DESIGN §8)

- Pricing exists **only** in `config.py`.
- `classifier.py` imports no provider/HTTP code (model fallback is injected).
- `providers.py` references no tier or price.
- Every answered call logs **both** routed and premium-baseline cost; stage-2
  classifier overhead is logged too, so it counts against savings.
- The service runs with **zero API keys** (mocks engage).
- `eval.py` runs offline and prints the proof number.

## Changelog

- **2026-06-08** — Initial implementation of all modules (`config`, `providers`,
  `classifier`, `escalation`, `app`, `eval`) + `requirements.txt`. Premium tier set to
  Claude Opus 4.8 (`claude-opus-4-8`, $5/$25 per 1M); cheap tier to DeepSeek V4-Pro via
  the OpenAI-compatible client. Tuned the reasoning-marker weight (→0.50) so
  single-marker hard queries reach the ambiguous band rather than being confidently
  misrouted cheap; eval shows **50.0% tier-1, 34.8% savings, 0 under/over-escalations**.
  Added `.env` / `.env.example` / `.gitignore` for live-model credentials.
- **2026-06-08** — Live-validated both providers (Opus 4.8 + DeepSeek). A diverse
  MT-Bench sanity check showed upfront classification under-escalates keyword-free hard
  tasks (math, code-gen), so widened the band to `[0.25, 0.75]` and repositioned
  **`/route_with_escalation` as the recommended path for open-ended traffic** (67%
  savings vs 8% for upfront on a comparable diverse sample). Made the LLM judge grade
  the answer *against the question*. Known limitation: the judge is the cheap model
  grading itself — use an independent judge in production.
