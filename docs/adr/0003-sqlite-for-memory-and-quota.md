# ADR 0003: SQLite for memory and the quota ledger

**Status:** Accepted. Recorded 2026-11-30; memory dates from the first version, the quota ledger from `aebef75`.

## Context

Scout learns with use: verified facts per entity (with source URL, capture time and a volatility tag), source reliability scores, Reflexion-style strategy lessons with votes, and user feedback. Later it also had to remember free-tier usage per model across runs and processes ([ADR 0005](0005-free-tier-router-quota-ledger-sequential-steps.md)). Anyone who clones the repository should be able to run it with no services to install, and the eval suite needs to copy a finished memory to start "warm" runs from it.

## Decision

One SQLite file per memory ([`scout/memory/store.py`](../../scout/memory/store.py)) with tables `runs`, `facts`, `sources`, `lessons`, `feedback` and, since schema migration v2, `quota_usage`, read and written by [`scout/quota.py`](../../scout/quota.py). Recall is relevance-ranked in Python over the stored facts; freshness comes from the volatility tag (stable facts 7 days, news 2 days). Ledger writes that fail are logged and ignored, so bookkeeping can never break a run. `scout reset` deletes the files, and recovers from a corrupt database (`3cd798c`).

## Consequences

- Zero setup, transactional writes, a single file that the suite copies to create warm-memory runs.
- The quota ledger survives across processes, so `scout quota`, live runs and the suite all see the same usage.
- Concurrency is limited to one writer at a time, fine for a single-user agent and the sequential suite, not for a multi-user service.
- No vector search: fact recall is keyword- and entity-based. Fuzzy recall is listed as future work.
- The UI's Insights tab rebuilds runs, lessons and source scores from committed traces instead, so it works on a fresh clone without any database.

## Alternatives

- **Postgres:** multi-user and concurrent, but a service to run for a demo that should start with `pip install` and no keys.
- **A vector database (Chroma, FAISS):** better fuzzy recall; adds a dependency and embeddings calls that cost quota, for a memory of a few hundred facts.
- **JSON files:** simplest, but no transactions or queries, and concurrent writers (UI feedback during a run) could corrupt them.
