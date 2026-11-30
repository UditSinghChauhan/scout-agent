# ADR 0005: Free-tier router, quota ledger, and no parallel step execution

**Status:** Accepted. Recorded 2026-11-30; the router dates from the first version, the quota ledger from `aebef75`, the model allow-list and headroom from `0353d0a`.

## Context

Scout must run without paid keys. The free tiers it uses are small and per model: on Groq each model gets 30 requests/minute, 1,000 requests/day, 8,000 tokens/minute and 200,000 tokens/day, with quotas independent per model; Gemini publishes no free-tier table, and `gemini-3.8-flash` was measured at 20 requests/day (sources and check dates in [`scout/config.py`](../../scout/config.py)). A full run makes 16–50 LLM calls and uses 19k–58k tokens (the 12 committed runs in [`evals/results.md`](../../evals/results.md)), so a few runs can exhaust a model for the day, and rate-limit waits already take a large share of wall-clock time (127 s of 220 s in run `20261129-031659-d651`).

## Decision

- **Router** ([`scout/router.py`](../../scout/router.py)): two tiers (`smart`, `fast`) with ordered candidates across three Groq models and two Gemini models. A daily-quota error, or a 429 whose wait exceeds `router_max_wait_s`, puts the candidate in cooldown and fails over; 401/403/404 disable it for the run; short 429s and 5xx back off and retry. Every switch is an event in the trace and the UI.
- **Quota ledger** ([`scout/quota.py`](../../scout/quota.py), [ADR 0003](0003-sqlite-for-memory-and-quota.md)): requests and tokens per model per quota day, with each provider's reset time. The router skips a model at 90% of its daily cap during intake, planning, execution and critique, and lets synthesis, verification and reflection use the last 10% so a started brief can finish. When every model is at its cap the run stops with budget reason `quota`. The eval suite runs a pre-flight check against the same ledger and stops cleanly with the reset time.
- **Sequential steps:** plan steps run one at a time.

## Consequences

- Runs survive provider outages and quota exhaustion mid-run, and the trace says exactly which model answered each call.
- Free-tier use is predictable: `scout quota` shows today's usage, and the suite never starts a run the remaining quota cannot cover.
- Runs are slow: rate-limit waits took 29–58% of wall-clock time in the 5 committed runs that recorded them, which the UI reports separately as "Waiting" vs "Active".
- **Why not parallel steps:** steps are not independent. The critic's verdict on step *n* (retry with a new approach, add a follow-up, mark unknown) changes what runs next; memory hits can answer later steps from facts the earlier ones stored; and the retry and follow-up budgets are per run. Under per-model limits of 30 requests and 8,000 tokens per minute, running steps concurrently would mostly turn into 429 waits and earlier quota exhaustion, not a faster brief. Parallelising independent steps is listed as future work, for when paid or higher limits make it pay off.

## Alternatives

- **One paid model:** simpler and faster; excluded by the project's no-paid-API constraint.
- **Local models (Ollama):** free and unlimited, but too slow and weak at the JSON protocol on typical laptops for 40-call runs.
- **Retry-only, no ledger:** works until a model's daily cap is hit mid-run, then wastes calls discovering it; the ledger makes the cap visible before the call.
- **Parallel step execution:** see Consequences.
