# CLAUDE.md

Operational guide for Claude Code working in this repo. Read `DESIGN.md` for the
*why*; this file is the *how* — commands, conventions, and guardrails.

## What this is

A cost-tiered LLM router (FastAPI). Classifies each query's complexity, routes to
a cheap tier (DeepSeek V4-Pro) or a premium tier (Claude Opus), and reports
tier-hit ratio and cost-vs-premium savings. Runs with mocks when API keys are absent.

## Commands

```bash
# Install
pip install -r requirements.txt

# Run the proof number (no server, no keys needed) — DO THIS AFTER ANY CHANGE
python eval.py

# Run the service
uvicorn app:app --reload

# Smoke-test the endpoints
curl -s localhost:8000/route -H 'content-type: application/json' \
  -d '{"query":"Summarize this in one line."}' | jq        # expect tier 1
curl -s localhost:8000/route -H 'content-type: application/json' \
  -d '{"query":"Compare MoE vs dense and explain why."}' | jq  # expect tier 2
curl -s localhost:8000/metrics | jq
curl -s -X POST localhost:8000/reset | jq

# Alternative strategy: confidence-based escalation (DESIGN.md §7.1)
# Cheap tier first, judge the answer, escalate only if weak.
curl -s localhost:8000/route_with_escalation -H 'content-type: application/json' \
  -d '{"query":"What is RAG?","use_llm_judge":false}' | jq

# Syntax-check everything quickly
python -c "import ast; [ast.parse(open(f).read()) for f in ['config.py','classifier.py','providers.py','escalation.py','app.py','eval.py']]; print('ok')"
```

## Verification gate (run before declaring any change done)

1. `python eval.py` must run clean and print a savings %.
2. If you touched routing/classifier, **report the new tier-hit ratio and
   savings %** in your summary — don't just say "done."
3. New tier-1 misroutes of *hard* queries (under-escalation) are a regression.
   Check with the per-query diagnostic in DESIGN §4 before/after.
4. **Line-count check** — no file may exceed ~400 lines. Run:
   `wc -l *.py | sort -n` and split any file at/over the ceiling (see Conventions).
5. **Update `README.md`** before ending the session (see "End-of-session" below).

## Architecture rules — DO NOT VIOLATE

These mirror the invariants in `DESIGN.md`. They are the point of the project:

- **Pricing lives ONLY in `config.py`.** Never hardcode a dollar amount or
  per-token rate anywhere else. Changing a provider's price = edit one row.
- **`classifier.py` must not import provider or HTTP code.** It decides tiers
  from text features only. The model fallback is injected as a callable.
- **`providers.py` must not reference tiers or prices.** It only knows how to
  call a model and return a uniform `LLMResult`.
- **`app.py` must log BOTH routed cost and the premium baseline** for every
  answered call, and log classifier-fallback overhead too. Savings math depends
  on this; dropping the baseline log silently corrupts `/metrics`.
- **The service must always run with zero API keys.** If you add a provider,
  keep the mock fallback path. Never make a key mandatory at import time.
- **`escalation.py` holds no pricing and makes no HTTP calls.** Like the
  classifier's model fallback, it receives a `call_fn` and a `judge` by
  injection. Cost math for escalated (two-call) queries lives in `app.py`.

## Conventions

- **No file over ~300–400 lines.** This is a hard ceiling, not a suggestion.
  When a file approaches it, do NOT keep appending — split the cohesive piece
  out into its own module (a `*_utils.py` helper, or a new domain file) and
  import the functions back in. Readability and reviewability come first.
  Current sizes are well under the cap; keep them there.
  - Example: if `app.py` grows, move the cost-math + telemetry helpers into
    `telemetry.py` and import them. If `classifier.py` grows, move the marker
    lists into `markers.py`.
  - A split must preserve the architecture invariants above (e.g. a new helper
    pulled out of `classifier.py` still must not import HTTP/provider code).
- Python 3.12, standard library + the deps in `requirements.txt`. Don't add
  heavyweight deps without a reason noted in `DESIGN.md` §7.
- Lazy-import provider SDKs (inside the `call_*` function), so the service
  imports cleanly without them installed.
- Keep functions small and single-purpose; comments explain *why*, not *what*.
- Telemetry is in-memory and intentionally simple. If you make it persistent,
  update `DESIGN.md` §5 and §7.

## Tuning the classifier (the most common task)

- The ambiguous band `[0.35, 0.65]` in `classifier.py` is the main knob. Wider =
  more model-fallback calls (better accuracy, higher classification cost).
- To fix an **under-escalation** miss, add a pattern to `REASONING_MARKERS`.
- To fix an **over-escalation** miss, add a pattern to `ROUTINE_MARKERS` or
  lower that signal's weight.
- After any change, re-run `python eval.py` and confirm tier-1 ratio AND that no
  hard query dropped to tier 1.

## Known caveat

`eval.py`'s `fake_fallback` is a deterministic stub so the harness runs without
keys. It is NOT the real classifier — for true accuracy numbers, point the eval
at the live `_model_fallback` from `app.py`. Don't quote eval accuracy as if it
used a real model unless you've made that swap.

## End-of-session ritual (do this before wrapping up)

`README.md` is the living record of the project and **must be updated at the end
of every session** in which anything changed. Before you finish:

1. Update the **file list** in `README.md` if any module was added/removed/renamed.
2. Update the **sample eval output** if the savings % or tier-hit ratio changed
   (re-run `python eval.py` and paste current numbers).
3. Add a one-line entry to the **Changelog** section noting what this session did
   (date + summary). Keep it terse; this is the project's memory across sessions.
4. If a new endpoint, module, or convention was introduced, make sure it's
   reflected in `README.md` *and* cross-referenced in `DESIGN.md`/this file.

Treat README as the deliverable a reviewer reads first — if it's stale, the
session isn't done.

## When adding a provider (checklist)

1. Add a `call_<provider>()` in `providers.py` returning `LLMResult`, with a
   mock fallback when the key is missing.
2. Register it in `_DISPATCH`.
3. Add a `ModelConfig` row in `config.py` `MODELS` (or as a classifier model).
4. Run `python eval.py`; confirm nothing broke.
5. Note the addition in `DESIGN.md` if it changes the tier structure.