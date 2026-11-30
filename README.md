# Scout 🔭

**Give Scout a company and a reason; it plans research around that reason, cites every claim to text it actually retrieved, checks its own work, and gets cheaper with every run.**

[![CI](https://github.com/UditSinghChauhan/scout-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/UditSinghChauhan/scout-agent/actions/workflows/ci.yml) ![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FUditSinghChauhan%2Fscout-agent%2Fmain%2Fpyproject.toml) ![License](https://img.shields.io/github/license/UditSinghChauhan/scout-agent)

**▶️ [Live demo](https://scout-agent-bcqfwi4o8mgdxqc3ydjrex.streamlit.app/)** (replays recorded runs, no sign-in, no key) · [Architecture](docs/architecture.md) · [Decisions](docs/adr/README.md) · [Evals](docs/evals.md) · [Real runs](examples/)

![Scout replaying a recorded run: plan, critic retries, verdict and trust panel](docs/img/demo.gif)

## Three numbers

All three come from the ablation suite `ablation-v1`, at 2 repeats per config and task (n = 2 per cell, 6 runs per config). They are regenerated from the committed runs by the commands in [Results](#results). Rep 3 is in progress and will be published as a v1.0.1 eval update.

| | Number | Caveat |
|---|---|---|
| **Key facts found** | **[PENDING: ground-truth recall, purpose-aware, median (range), n]** | **[PENDING: caveat]** |
| **Claims supported** | **[PENDING: claim-support rate (judge), with judge–human κ and n]** | **[PENDING: caveat]** |
| **Learning with use** | **[PENDING: cold → warm change in LLM calls / tool calls / tokens, median, n pairs]** | **[PENDING: caveat; time deltas are affected by the shared cache]** |

## How I know it works

- **Provenance check** ([`17e8102`](docs/adr/0004-deterministic-checks-before-llm-judge.md)). A finding is kept only if its snippet is found in the text Scout retrieved for the cited URL; the stored snippet becomes that exact source span. Run [`20261129-031659-d651`](examples/20261129-031659-d651/) rejected 6 findings this way. The UI badges each claim "found in source", and labels runs recorded before the check "recorded before provenance check" instead of badging them.
- **Deterministic verifier.** Every claim must cite existing evidence and every number must appear in a cited snippet; one LLM revision pass, then leftovers move to *Unknowns* ([`verifier.py`](scout/agent/verifier.py)).
- **Reproducible evals.** Metrics are recomputed from committed traces, never typed in; a test fails if `evals/results.md` differs from what the traces produce. `scout replay-run` re-executes a recorded run offline from its cassette and checks the report byte for byte ([ADR 0006](docs/adr/0006-record-replay-cassettes.md)).
- **Quota-aware ablation suite.** A 42-run paired design (purpose-aware vs generic playbooks, with and without critic and lessons, warm vs cold memory) that resumes after interruptions and refuses to start a run the free-tier quota can't finish ([docs/evals.md](docs/evals.md#ablation-suite)). v1.0 reports reps 1–2 (30 of 42 runs); see [Results](#results).
- **Blind judge and hand labels.** Key-fact recall against hand-checked ground truth, a blind pairwise judge that counts a win only when both position orders agree, and judge–human agreement (Cohen's κ) on blind hand labels.

## Results

Suite `ablation-v1`, reps 1–2: 3 tasks × 5 configs × 2 repeats = 30 runs, n = 2 per cell. Rep 3 (12 more runs) is in progress and will be published as a v1.0.1 eval update. Every number below is regenerated from committed files:

```bash
python -m scout eval report examples/evals/ablation-v1   # run metrics → evals/ablation-v1-report.md
python -m scout eval score examples/evals/ablation-v1    # scores → evals/ablation-v1-scores.md
```

**Key-fact recall and claim support, per config** (recall against [hand-checked ground truth](evals/ground_truth/), verified on [PENDING: checked_on]):

| config | runs | key-fact recall, median (range) | claim support (judge) |
|---|---|---|---|
| purpose_aware | [PENDING] | [PENDING] | [PENDING] |
| warm_purpose_aware | [PENDING] | [PENDING] | [PENDING] |
| warm_no_lessons | [PENDING] | [PENDING] | [PENDING] |
| generic | [PENDING] | [PENDING] | [PENDING] |
| no_critic | [PENDING] | [PENDING] | [PENDING] |

**Purpose-aware vs generic** (blind pairwise judge, both position orders): [PENDING: wins / ties / losses out of n pairs, and how many pairs were position-consistent].

**Judge vs human:** [PENDING: agreement %, Cohen's κ, n labelled claims].

**Ablations:** [PENDING: what removing the critic changed] · [PENDING: what removing lessons changed (warm_no_lessons vs warm_purpose_aware)].

**Learning with use (cold → warm, paired on the same cold run):** [PENDING: median change in LLM calls, tool calls, tokens and facts reused, n pairs]. Time deltas come second, because warm runs also hit the suite's shared search and fetch cache: [PENDING: active-time change].

**Development runs (before the suite).** `python -m scout eval --from-runs` regenerates these from the 12 committed development runs ([`evals/results.md`](evals/results.md), checked byte for byte in CI):
- 96.7% of synthesized claims cited collected evidence before the verifier ran (146 of 151; the lowest single run was 78.9%).
- The verifier flagged 23 claims, and the 8 it could not fix went to *Unknowns*.
- One run pair asked the same question twice (`c8fa` → `2f13`): the second run reused twice as many facts and used 49% less active time (137.7 s → 70.1 s). This is one pair, an anecdote; the cold → warm row above is the repeated measurement.

### Threats to validity

- **Small n.** Two repeats per config and task (n = 2 per cell, 6 runs per config). Ranges are reported instead of significance tests. Rep 3 will add one more repeat in v1.0.1.
- **Judge bias.** One LLM judge (Qwen 3.8 27B), from a model family the suite never generates with. It is calibrated against hand labels from a single annotator, the author: [PENDING: n labels].
- **Fact drift.** The ground truth was checked on [PENDING: checked_on] against live pages. The suite's frozen cache holds the pages the runs saw, which may differ from those pages.
- **One suite, three tasks.** One suite id, three Indian tech companies and one task per purpose. The results say nothing yet about other companies, sectors or languages.
- **Free-tier model variance.** The router fails over between gpt-oss-120b, gpt-oss-20b and two Gemini models as daily quotas run out, so runs in the same cell may be served by different models. Each run's metrics record tokens per model. Within each repeat, the generic and no-critic runs come last in the quota day, so they are more likely to be served by fallback models.
- **Runs spread over several days.** Runs were recorded between 2026-11-29 and [PENDING: last run date]. Providers can change models behind the same name.
- **Environment rebuild mid-suite.** The suite checkout's virtualenv was deleted after the first 7 runs, all recorded on 2026-11-29. Its package set was not recorded. Every later run used a virtualenv rebuilt from the same commit's `requirements.txt` (`900dd1d`), which pins only the 13 top-level packages. Transitive versions may therefore differ. The agent code is identical: each manifest entry records commit `900dd1d`. The rebuilt environment is listed in [`evals/ablation-v1-environment.txt`](evals/ablation-v1-environment.txt).

## Quickstart

Needs Python 3.11 or newer.

```bash
git clone https://github.com/UditSinghChauhan/scout-agent.git && cd scout-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # installs the `scout` command
scout ui                    # open http://localhost:8501; replays need no API key
```

Or with Docker (replay mode, non-root; add `--env-file .env` for live runs):

```bash
docker build -t scout . && docker run --rm -p 8501:8501 scout
```

Or open the **[live demo](https://scout-agent-bcqfwi4o8mgdxqc3ydjrex.streamlit.app/)**. Live runs need a free Groq and/or Gemini key in `.env` (`cp .env.example .env`); then `scout run "Prep me for an SDE intern interview at Zoho."`.

## Architecture

An explicit, hand-written state machine, with no agent framework ([ADR 0001](docs/adr/0001-no-agent-framework.md)). The orchestrator is a Python generator that yields events; the CLI, the Streamlit UI and the trace file all consume the same stream.

[![Scout architecture: system, one run's lifecycle, the trust chain, evals and delivery](docs/architecture/scout.png)](docs/architecture/scout.png)

The whole system on one page: [PNG](docs/architecture/scout.png) · [SVG](docs/architecture/scout.svg) · [`scout.excalidraw`](docs/architecture/scout.excalidraw). Open `scout.excalidraw` at excalidraw.com → Open to edit. The numbered callouts ①–⑫ are explained in the [interview walkthrough](docs/interview-walkthrough.md).

```mermaid
stateDiagram-v2
[*] --> Intake
Intake --> Recall
Recall --> Plan
Plan --> Execute
Execute --> Critique
Critique --> Execute: next step, or retry with new approach
Critique --> Plan: add follow-up step (replan)
Critique --> Synthesize: all steps done or budget reached
Synthesize --> Verify
Verify --> Synthesize: unsupported claims (max 1 revision)
Verify --> Reflect
Reflect --> [*]
```

State machine, event stream, LLM protocol and router, memory and verifier in detail: [docs/architecture.md](docs/architecture.md). Why it is built this way:

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-no-agent-framework.md) | No agent framework |
| [0002](docs/adr/0002-json-actions-over-native-tool-calls.md) | JSON actions over native tool calls |
| [0003](docs/adr/0003-sqlite-for-memory-and-quota.md) | SQLite for memory and quota |
| [0004](docs/adr/0004-deterministic-checks-before-llm-judge.md) | Deterministic provenance and verification before any LLM judge |
| [0005](docs/adr/0005-free-tier-router-quota-ledger-sequential-steps.md) | Free-tier router, quota ledger, and no parallel step execution |
| [0006](docs/adr/0006-record-replay-cassettes.md) | Record/replay cassettes |

## Limitations

- Free-tier quotas (for example 200k tokens/day per Groq model) limit live runs to a handful per day, and rate-limit waits took 29–58% of wall-clock time in the 5 runs that recorded them.
- Provenance proves a snippet came from retrieved text (a fetched page or a search result), not that the claim paraphrases it faithfully; the numeric check is an exact match after normalisation ("1.05 billion" does not match "$1,050 million").
- Only 1 of the 12 committed runs was recorded after the provenance check; the ablation suite will add more.
- Planner quality varies by model: weaker models ignore memory hints or plan vaguer steps (a deterministic memory pass compensates for the first).
- Lessons aren't always fully company-neutral yet (run 3 received a lesson mentioning site:zoho.com).
- DNS rebinding: addresses are validated before httpx resolves the host again; connections are not pinned to the checked IP. Search and page caches can be up to 24 h old.

Future work: scheduled recurring runs (competitor tracking), vector memory for fuzzy fact recall, parallel execution of independent steps once quotas allow, and exposing Scout as an MCP server.

## Docs

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | State machine, event stream, LLM protocol and router, memory, verifier, safety |
| [docs/interview-walkthrough.md](docs/interview-walkthrough.md) | The architecture diagram explained in 60 seconds, 5 minutes or 20 minutes, with likely questions |
| [docs/adr/](docs/adr/README.md) | Architecture decision records |
| [docs/learning.md](docs/learning.md) | How it learns with use, with the three run-pair proofs |
| [docs/evals.md](docs/evals.md) | Recorded-run evals, the ablation suite and how it is scored |
| [docs/reliability.md](docs/reliability.md) | Budgets, verifier, SSRF guard, personal data, router |
| [docs/walkthrough.md](docs/walkthrough.md) | Agentic patterns map, a sample run, UI screenshots |
| [docs/development.md](docs/development.md) | Dev setup, checks, cassettes, repository map, stack |
| [docs/SPEC.md](docs/SPEC.md) · [deck (PDF)](docs/Scout_deck.pdf) | Original specification and 12-slide deck |
| [SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | Threat model, contributing, changes |

MIT [licence](LICENSE). AI coding assistants were used during development, directed and reviewed by the author.
