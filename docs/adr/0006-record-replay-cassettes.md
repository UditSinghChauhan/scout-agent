# ADR 0006: Record/replay cassettes

**Status:** Accepted. Recorded 2026-11-30; the decision dates from `80018e2`.

## Context

A live run spends free-tier quota ([ADR 0005](0005-free-tier-router-quota-ledger-sequential-steps.md)) and depends on today's web, so it cannot be repeated exactly. Debugging a run, changing a deterministic stage (verifier rules, brief rendering, metrics) or demonstrating the agent should not need new LLM or search calls. Committed traces support the UI and evals, but a trace records what happened, not the inputs needed to re-execute the agent.

## Decision

`scout run --record` writes `runs/<run_id>/cassette.jsonl` ([`scout/cassette.py`](../../scout/cassette.py)), append-only: a header (run id, goal, settings, start time), then one line per LLM call (request, reply or error, and the router's provider switches), per `web_search` / `fetch_page` transport call, and per reading of the run's monotonic clock, so budget and backoff decisions replay too. Requests are keyed by the sha256 of their canonical JSON; the LLM key covers messages and parameters but not the provider or model, and identical requests are answered in recorded order. `scout replay-run runs/<run_id>` re-executes the agent from the cassette into `<run_dir>/replay/` and checks that `report.md` is reproduced byte for byte. Replay is strict: a request with no recorded answer raises `CassetteMissError` instead of making a live call, and replay never sleeps.

## Consequences

- A recorded run can be re-executed offline, for free and in seconds, which makes regressions in deterministic code visible as a byte-level diff.
- The UI's default replay needs only traces; cassettes are for re-execution, not for the demo.
- Cassettes contain fetched page text, so they stay local (gitignored) and are never committed; only traces, reports and metrics are, after a privacy check.
- Any change to prompts or request parameters changes the keys, so old cassettes stop replaying past that point (by design: a miss fails loudly).

## Alternatives

- **HTTP-level recording (vcrpy):** records transport details and secrets-bearing headers, and is tied to one HTTP client; Scout records at the backend and tool interface instead.
- **Response caching only:** the search and page caches already save calls, but a cache cannot reproduce the order of identical requests or the clock.
- **Mocks per test:** used in the test suite (`FakeLLM`, `FakeSearch`), but they cannot reproduce a real run.
