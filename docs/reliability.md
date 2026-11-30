# Reliability and safety

- **Budgets** (all in `config.py`): 5 planned steps (8 with a follow-up), 3 ReAct iterations per step, 30 tool calls, 60 LLM calls, 480 s wall clock; a budget hit ends in a partial brief that says so. Backoff waits never overshoot the wall clock.
- **Critic routing:** complete, retry with a new approach (1 per step, 2 per run), one follow-up step per run, or unknown.
- **Provenance:** a finding is kept only if its snippet is found in the text Scout retrieved for the cited URL; the stored snippet is replaced by that source span ([ADR 0004](adr/0004-deterministic-checks-before-llm-judge.md)).
- **Verifier:** every claim must cite existing evidence, and every number in a claim must appear in a cited snippet; one revision pass, then leftovers move to Unknowns.
- **Untrusted content:** all web text is wrapped in `<untrusted_content>` (closing tags neutralised) and every prompt treats it as data, never instructions. The UI HTML-escapes trace and snippet text and links only http(s) URLs.
- **SSRF guard:** `fetch_page` allows only http/https, blocks localhost, private, link-local and other non-public addresses, re-checks every redirect, caps size and time.
- **Personal data:** roles only. Personal profile pages are never fetched or cited, lessons recommending them are discarded, and emails and phone numbers are scrubbed from the brief.
- **Provider router:** ordered candidates per tier with cooldowns on quota errors and long rate limits, failover on 401/403/404, every switch traced; rate-limit waits are shown live ([ADR 0005](adr/0005-free-tier-router-quota-ledger-sequential-steps.md)).
- **Tests:** offline tests (`pytest -q`), no network: fakes for the LLM and search, including Streamlit AppTests of the UI.

Security and threat model: [SECURITY.md](../SECURITY.md).
