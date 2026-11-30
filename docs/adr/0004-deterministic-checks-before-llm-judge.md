# ADR 0004: Deterministic provenance and verification before any LLM judge

**Status:** Accepted. Recorded 2026-11-30; the verifier dates from the first version, the provenance check from `17e8102`, the judge from the eval-scoring PR.

## Context

A research brief is only useful if its claims are supported by real sources. LLMs judging LLM output share the same failure modes (they accept fluent, unsupported text), cost quota, and vary between runs. Before `17e8102` there was a concrete gap: `Finding.snippet` was written by the executor model and stored unchecked, so the rule "numbers must appear in the cited snippet" could pass on a snippet the model made up.

## Decision

Trust is established in code first, in this order:

1. **Provenance** ([`scout/agent/executor.py`](../../scout/agent/executor.py)): each tool records the text it showed the model for each URL (search title and snippet, fetched page text, stored fact snippet). A finding is accepted only if its snippet is found in that text after normalising case, whitespace, quotes and dashes: an exact substring, or one contiguous block covering at least 85% of the snippet. The stored snippet is replaced by the matching span of the original source text, so later stages only ever see real source text. Rejections are traced as `evidence_rejected` and counted in `snippets_rejected`.
2. **Verification** ([`scout/agent/verifier.py`](../../scout/agent/verifier.py)): every claim must cite existing evidence, and every number in a claim must appear in a cited snippet. Flagged claims get one LLM revision pass; anything still failing moves to *Unknowns* instead of the brief.
3. **LLM judge, last and only for evaluation** ([`scout/judge.py`](../../scout/judge.py)): claim support and blind pairwise comparisons, run on saved briefs, never inside the agent. The judge must not be a generation model, sees no config or run id, and pairwise verdicts count only when both position orders agree. Hand labels measure judge–human agreement.

## Consequences

- Every published claim cites evidence whose snippet exists in retrieved source text; the UI's trust panel shows this per claim, and marks older runs "recorded before provenance check".
- The deterministic checks are cheap, reproducible and unit-tested; their numbers (`pre-verify coverage`, `flagged`, `snippets_rejected`) are regenerated from traces by `scout eval --from-runs`.
- Limits: provenance proves the snippet came from the retrieved text, not that the claim's paraphrase is faithful to it; the numeric check is exact after normalisation ("1.05 billion" does not match "$1,050 million"). Semantic support is what the judge and hand labels measure.
- Strict matching rejects some honest findings (6 in run `20261129-031659-d651`), at the price of a less complete brief.

## Alternatives

- **LLM-as-judge inside the loop:** catches paraphrase errors, but costs a call per claim on a free tier and is itself unverified.
- **Embedding similarity between snippet and source:** tolerant of paraphrase, which is exactly what a quoted snippet must not be.
- **No check (trust the model's citations):** the pre-`17e8102` state; it let invented snippets through.
