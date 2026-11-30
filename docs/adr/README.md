# Architecture decision records

One page per decision: Context, Decision, Consequences, Alternatives. They were written on 2026-11-30, after the fact, to record why the code looks the way it does; each points at the code that implements it.

| ADR | Decision |
|---|---|
| [0001](0001-no-agent-framework.md) | No agent framework: a hand-written state machine that yields events |
| [0002](0002-json-actions-over-native-tool-calls.md) | JSON actions validated by Pydantic instead of native tool calls |
| [0003](0003-sqlite-for-memory-and-quota.md) | SQLite for memory and the quota ledger |
| [0004](0004-deterministic-checks-before-llm-judge.md) | Deterministic provenance and verification before any LLM judge |
| [0005](0005-free-tier-router-quota-ledger-sequential-steps.md) | Free-tier router, quota ledger, and no parallel step execution |
| [0006](0006-record-replay-cassettes.md) | Record/replay cassettes |
