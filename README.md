# Scout 🔭

**A purpose-aware company intelligence agent: give it a company and a reason, and it plans research around that reason, cites every claim, checks its own work, and gets faster with every run.**

[![CI](https://github.com/UditSinghChauhan/scout-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/UditSinghChauhan/scout-agent/actions/workflows/ci.yml) ![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FUditSinghChauhan%2Fscout-agent%2Fmain%2Fpyproject.toml) ![License](https://img.shields.io/github/license/UditSinghChauhan/scout-agent)

The CI badge covers lint and format, strict mypy, tests on Python 3.11–3.13 with coverage ≥ 90%, the pinned deploy set, pip-audit and a wheel build smoke test ([workflow](.github/workflows/ci.yml)). The other two badges are read from `pyproject.toml` and the repository licence.

**▶️ Live demo:** [scout-agent on Streamlit](https://scout-agent-bcqfwi4o8mgdxqc3ydjrex.streamlit.app/) (replays recorded runs, no sign-in) &nbsp;·&nbsp; **📊 Deck:** [Scout_deck.pdf](docs/Scout_deck.pdf) · [Scout_deck.pptx](docs/Scout_deck.pptx) &nbsp;·&nbsp; **🏗️ Architecture:** [docs/architecture.md](docs/architecture.md) &nbsp;·&nbsp; **🧪 Evals:** [evals/results.md](evals/results.md) &nbsp;·&nbsp; **📁 Real runs:** [examples/](examples/)

![Scout UI](docs/img/ui.png)

## At a glance

| | |
|---|---|
| **Problem** | A sales rep, a competitor analyst and an interview candidate need *different* facts about the same company, but research agents run one generic prompt. |
| **Approach** | Intake → Recall → Plan → [Execute ⇄ Critique]* → Synthesize → Verify → Reflect, as an explicit state machine with budgets on every loop. |
| **Agentic patterns** | Plan-and-Execute, ReAct with tools, critic routing (retry / replan / unknown), deterministic self-verification, Reflexion-style lessons, human feedback, provider failover. |
| **Trust** | Before verification, 96.7% of claims cited collected evidence (146 of 151, pooled over 12 runs; lowest run 78.9%). The verifier flagged 23 claims (missing citations or numbers not in a cited snippet); 8 it could not fix went to *Unknowns* instead of the brief, so every published claim cites evidence. |
| **Learning** | Same question asked twice: **−49% active time (−51% wall clock)**, −33% tool calls, −29% LLM calls, −24% tokens, with 2× the facts reused; one run pair, repeats coming in the eval PR ([proof](#how-it-learns-with-use)). |
| **Try it** | Open the [live demo](https://scout-agent-bcqfwi4o8mgdxqc3ydjrex.streamlit.app/), or clone, install and run `python -m scout ui`; no API key is needed to replay the recorded runs. |

**Contents:** [Quickstart](#quickstart) · [Architecture](#architecture) · [Agentic patterns](#agentic-patterns-map) · [How it learns](#how-it-learns-with-use) · [Sample I/O](#sample-input-and-output) · [Evals](#evals) · [Reliability and safety](#reliability-and-safety) · [Design decisions](#design-decisions-and-trade-offs) · [Limitations](#limitations-and-future-work) · [Development](#development)

## Why Scout

Most research agents run one generic prompt, but *why* you are asking changes *what* you need: a sales rep, a competitor analyst and an interview candidate need different facts about the same company. Scout turns the purpose into a playbook-guided plan, researches it step by step with tools, and has a critic and a deterministic verifier check the work before a cited brief is written. Every run leaves memory behind (verified facts, source reliability scores, strategy lessons), so the next run on a related goal is cheaper and better planned.

## Quickstart

Needs Python 3.11 or newer (`python3 --version`). If your `python3` is older, use `python3.11`/`python3.12`, or `uv venv --seed -p 3.12 .venv` in the second command.

```bash
git clone https://github.com/UditSinghChauhan/scout-agent.git && cd scout-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # installs the `scout` command (`python -m scout` works too)
cp .env.example .env        # optional: add keys for live runs (see the file)
scout ui                    # then open http://localhost:8501
```

Installed outside a clone (`pip install .`), Scout keeps `data/`, `runs/`, `examples/` and `.env` in the current directory. `requirements.txt` is the exact, tested set used by the Streamlit Cloud deploy.

Or with Docker (the UI in replay mode, as a non-root user; add `--env-file .env` for live runs):

```bash
docker build -t scout . && docker run --rm -p 8501:8501 scout
```

**No API key is needed to replay the example runs**: pick any `example · …` run in the sidebar. Live runs need a Groq and/or Gemini key in `.env` (free tiers work). From the terminal: `python -m scout run "Prep me for an SDE intern interview at Zoho."`.

**Spend each free token once.** `python -m scout run --record "…"` also saves every LLM, search and fetch call to `runs/<run_id>/cassette.jsonl`; `python -m scout replay-run runs/<run_id>` re-executes the agent from it with no network or quota and checks the brief is reproduced byte for byte. `python -m scout quota` shows today's requests and tokens per model; live runs skip a model at 90% of its free daily cap and stop with budget reason `quota` when every model is there. Cassettes stay local (gitignored): they contain the fetched page text.

### Repository map

```text
scout/agent/      orchestrator (state machine), intake, planner, executor, critic, synthesizer, verifier, reflector
scout/tools/      web_search, fetch_page (SSRF guard), registry, cache
scout/memory/     SQLite store: runs, facts, sources, lessons, feedback, daily quota ledger
scout/prompts/    one Markdown prompt per stage
scout/ui/ app/    Streamlit UI: live runs, replay, insights
examples/         12 recorded real runs: trace.jsonl, report.md, metrics.json
evals/            task set and results from recorded runs
tests/            offline tests (fake LLM + fake search), one file per area
docs/             deck, architecture, spec, screenshots
.github/          CI: ruff + pytest on Python 3.11 and 3.12
```

## Architecture

An explicit, hand-written state machine (no agent framework). The orchestrator is a Python generator that yields events; the CLI, the Streamlit UI and the trace file all consume the same stream.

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

| Component | File | Role |
|---|---|---|
| Orchestrator | [`scout/agent/orchestrator.py`](scout/agent/orchestrator.py) | State machine, budgets, event stream |
| Intake / Planner | [`intake.py`](scout/agent/intake.py), [`planner.py`](scout/agent/planner.py) | Goal → task → purpose-shaped plan (playbooks in [`playbooks.py`](scout/playbooks.py)) |
| Executor | [`scout/agent/executor.py`](scout/agent/executor.py) | ReAct loop per step, evidence ledger |
| Critic | [`scout/agent/critic.py`](scout/agent/critic.py) | Verdict per step + per-source ratings |
| Synthesizer / Verifier | [`synthesizer.py`](scout/agent/synthesizer.py), [`verifier.py`](scout/agent/verifier.py) | Cited brief; citation + numeric-fidelity checks |
| Reflector | [`scout/agent/reflector.py`](scout/agent/reflector.py) | Strategy lessons and votes |
| Tools | [`scout/tools/`](scout/tools/) | `web_search` (Tavily → DuckDuckGo), `fetch_page` (SSRF-guarded), `recall_memory` |
| Memory | [`scout/memory/store.py`](scout/memory/store.py) | SQLite: runs, facts, sources, lessons, feedback |
| LLM + router | [`scout/llm.py`](scout/llm.py), [`scout/router.py`](scout/router.py) | JSON-validated calls, repair, backoff, provider failover |
| UI | [`scout/ui/`](scout/ui/) (Streamlit Cloud entry: [`app/streamlit_app.py`](app/streamlit_app.py)) | Live runs, replays, insights |

Prompts live in [`scout/prompts/`](scout/prompts/); all settings and budgets in [`scout/config.py`](scout/config.py). More detail: [docs/architecture.md](docs/architecture.md).

## Agentic patterns map

| Pattern | Where |
|---|---|
| Plan-and-Execute | [`planner.py`](scout/agent/planner.py) writes the plan, [`orchestrator.py`](scout/agent/orchestrator.py) runs it |
| ReAct (think → act → observe) | [`executor.py`](scout/agent/executor.py), JSON action protocol in [`prompts/executor.md`](scout/prompts/executor.md) |
| Tool use | [`tools/registry.py`](scout/tools/registry.py) (name, description, JSON argument schema per tool) |
| Critic routing (conditional edges) | [`critic.py`](scout/agent/critic.py) + `Orchestrator._execute`: complete / retry / follow-up / unknown |
| Self-verification | [`verifier.py`](scout/agent/verifier.py): deterministic checks, one LLM revision pass |
| Reflexion-style lessons | [`reflector.py`](scout/agent/reflector.py) + lesson ranking in [`memory/store.py`](scout/memory/store.py) |
| Human feedback | 👍/👎 per section → [`insights.py`](scout/insights.py) `apply_feedback` (source scores + lesson votes) |
| Provider router / failover | [`router.py`](scout/router.py), routing table in [`config.py`](scout/config.py) |

## How it learns with use

1. **Fact memory.** Verified evidence is stored per entity with its source URL, a timestamp and a volatility tag (stable facts live 7 days, news 2 days). The recall stage loads fresh, relevant facts; steps they answer are marked "from memory", skip research, and still cite the original URLs.
2. **Source reliability.** The critic rates every source it saw as useful or useless; each domain's score is `(useful + 1) / (useful + useless + 2)`, and search results are gently re-ranked by it. User 👍/👎 feed the same scores.
3. **Strategy lessons (Reflexion-style).** After each run the reflector writes 1–3 short, general lessons for that purpose and votes on the lessons it was given. The top 3 per purpose are injected into the next plan and shown in the UI.

All three proofs below come from four live runs recorded in the UI after a memory reset (committed in [`examples/`](examples/); numbers as regenerated by `python -m scout eval --from-runs` from each run's trace).

**a. Same question asked twice: run 2 → run 4** (`Prep me for an SDE intern interview at Zoho.`, from [`evals/results.md`](evals/results.md))

| run | memory steps | facts reused | tool calls | LLM calls | tokens | seconds | wait s | active s | pre-verify coverage % | flagged | coverage % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [run 2 · 20260927-163916-c8fa](examples/20260927-163916-c8fa/) | 1 | 6 | 12 | 31 | 40,040 | 203.7 | 66.0 | 137.7 | 88.9 | 2 | 100.0 |
| [run 4 · 20260927-175700-2f13](examples/20260927-175700-2f13/) | 1 | 12 | 8 | 22 | 30,478 | 99.1 | 29.0 | 70.1 | 100.0 | 2 | 100.0 |

The second time, Scout reused twice as many verified facts and needed 33% fewer tool calls, 29% fewer LLM calls, 24% fewer tokens and 49% less active time (51% less wall-clock time; rate-limit waits fell from 66 s to 29 s). Before verification, run 2 cited 8 of its 9 claims and run 4 all 12; the verifier flagged 2 claims in each. It also planned with the 3 lessons run 2 wrote. Honest notes: this is one run pair, and repeats come in the eval PR; run 2 stopped at its 12-tool-call budget, so its cost is, if anything, understated.

**b. Same company, different purpose: run 1 (sales) vs run 2 (interview prep)**

![Compare plans: sales vs interview prep for Zoho](docs/img/compare.png)

Run 1 researched Zoho from a cold start for a sales pitch (size, campus programs, hiring tools, decision-maker roles, buying signals). Run 2 recalled 8 facts from run 1: memory answered Zoho's recruitment basics as step 1, and the interview plan spent its research on new questions (tech stack, recent news, engineering culture, interview formats). Because those questions were new, run 2 cost slightly more than run 1: 40,040 vs 38,866 tokens and 203.7 vs 172.8 s.

**c. New company, lessons applied: run 3** ([20260927-165252-222e](examples/20260927-165252-222e/), Freshworks, sales)

With no stored facts about Freshworks, the plan was shaped by the two lessons run 1 had written for sales prospects:

> - "Combine Google News with press‑release aggregators and the company’s investor‑relations page to capture funding rounds or strategic initiatives that signal buying intent."
> - "Use site-specific searches (e.g., "site:zoho.com careers" and "site:news.google.com Zoho" ) to locate campus hiring programs and recent corporate announcements quickly."

The Insights tab rebuilds all of this (runs, lessons, source scores, run and plan comparisons) **from the recorded runs alone, with no memory database**, so it works right after cloning. Run it yourself with `bash scripts/learning_demo.sh` (cold start, three runs, summary saved to `runs/`).

## Sample input and output

From [`examples/20260927-155410-bc87`](examples/20260927-155410-bc87/) (run 1: sales prospect, cold start):

**Goal:** "We sell a campus hiring-challenge platform. Research Zoho as a prospect and tell us how to pitch."

**Plan excerpt** (Sales prospect):
1. What is Zoho's overall company size, headquarters location, and global office footprint?
2. How many university recruitment programs, campus hiring events, or graduate‑entry roles does Zoho run annually, and which campuses are targeted?
3. What talent acquisition tools, assessment platforms, or hiring‑challenge solutions does Zoho currently use or mention in its tech stack?

**Trace excerpt** (run 2, step 2, from [`trace.jsonl`](examples/20260927-163916-c8fa/trace.jsonl)):
```text
tool_call  web_search(query="Zoho technology stack programming languages frameworks databases engineering blog")
tool_call  fetch_page(url="https://www.zdnet.com/article/zoho-full-stack-operating-system-and-data-protector")
critique   retry: "The executor failed to identify the primary backend language (Java) and specific CI/CD tools, relying on a low-quality aggregator..."
retry      new approach: search 'Zoho engineering blog Java' ... and fetch pages from zoho.com/insights or zoho.com/blog
tool_call  web_search(query="Zoho engineering blog Java backend technology stack Spring")
```

**Brief excerpt** ([`report.md`](examples/20260927-155410-bc87/report.md)):
> **Score:** Fit 70/100
>
> **Key takeaways**
> - Their existing recruitment stack (Zoho Recruit) integrates with HackerEarth assessments, showing openness to third‑party testing tools and a need for scalable campus‑hiring solutions. [1][2]
> - Key risk is that Zoho already has in‑house assessment features and no publicly identified senior owners of campus hiring, which may slow adoption and decision‑making. [3][4]

Full files: [report.md](examples/20260927-155410-bc87/report.md) · [trace.jsonl](examples/20260927-155410-bc87/trace.jsonl) · [metrics.json](examples/20260927-155410-bc87/metrics.json). Other examples: [run 2, interview prep partly from memory](examples/20260927-163916-c8fa/), [run 3, Freshworks with injected lessons](examples/20260927-165252-222e/), [run 4, the interview question asked again](examples/20260927-175700-2f13/), [a competitor run with a retry and honest Unknowns](examples/20260927-091106-7ac2/).

![Trace with a critic retry](docs/img/trace.png)

## Evals

`python -m scout eval --from-runs` scores every recorded run that went through the verifier ([full results](evals/results.md)). These are real development runs, not a curated benchmark:

| purpose | runs | median tokens | median seconds | mean coverage % | budget stops |
|---|---|---|---|---|---|
| competitor | 1 | 33,936 | 148.2 | 100.0 | 0 |
| interview_prep | 6 | 34,334 | 110.5 | 100.0 | 2 |
| sales_prospect | 5 | 40,444 | 155.3 | 100.0 | 1 |
| all | 12 | 38,528 | 135.1 | 100.0 | 3 |

Across these 12 runs the verifier flagged 23 claims (missing citations or numbers not found in the cited snippet); 8 could not be fixed in the revision pass and were moved to Unknowns instead of being published. `python -m scout eval --live evals/tasks.yaml` runs one fresh task per purpose.

11 runs predate the provenance check (`17e8102`): 4 were recorded at `d22837f`, and the 7 earlier ones predate commit recording (not recorded). 1 was recorded after it, at `3616262` ([20261129-031659-d651](examples/20261129-031659-d651/)). 2 dev runs excluded: they cite personal profile pages, recorded before the personal-data guard existed.

### Ablation suite

[`evals/suite.yaml`](evals/suite.yaml) is a 42-run paired design on free-tier quota: the 3 tasks × 3 repeats as cold `purpose_aware` runs on fresh memory, each followed by a warm `purpose_aware` and a warm `no_lessons` run that start from copies of its finished memory database, plus standalone `generic` (general playbook for every stage) and `no_critic` runs. Generation uses only the listed models (Qwen stays free to judge).

```bash
python -m scout eval suite evals/suite.yaml --frozen-cache   # real quota; re-run to resume
python -m scout eval report examples/evals/ablation-v1       # deterministic Markdown, run metrics
```

Finished runs are kept in `examples/evals/<suite>/manifest.json` and skipped on the next invocation. Before each run, a pre-flight check compares the median cost of past runs with today's quota headroom, and stops cleanly with the reset time if the quota can't cover it. `--frozen-cache` shares one search and fetch cache across the whole suite, so every config sees the same web content. Each run's trace, report and metrics are committed under `examples/evals/<suite>/<config>/<task>/<rep>/` unless a privacy gate finds a key-shaped string or a personal-profile URL. Cassettes and memory databases stay local in `runs/evals/`. The ablation switches also work on single runs: `SCOUT_PLAYBOOK=generic`, `SCOUT_CRITIC=off`, `SCOUT_LESSONS=off` (or `scout run --playbook/--critic/--lessons`).

### Scoring the suite

The saved briefs are scored afterwards, without new agent runs:

```bash
python -m scout eval truth --check                          # validate evals/ground_truth/<task>.yaml
python -m scout eval judge examples/evals/ablation-v1       # LLM judge; real quota; re-run to resume
python -m scout eval label examples/evals/ablation-v1 --n 40 --seed 7   # hand labels, blind
python -m scout eval score examples/evals/ablation-v1       # deterministic Markdown, offline
```

- **Key-fact recall** (no LLM): the share of each task's hand-checked key facts that any claim states, by match rules. Section names are ignored, so generic briefs are scored the same way.
  - **Numbers**: a `value` or a list of accepted `values`, within a tolerance. "18,000", "18k" and "18 thousand" are the same; currency and `%` must match.
  - **Text**: every `all_of` keyword and, if given, at least one `any_of` keyword (case and accent insensitive).
- **Claim support**: one judge call per brief returns `supported`, `partial` or `unsupported` for each claim against the snippets it cites.
- **Purpose-aware vs generic**: per task and repeat, the judge compares the two briefs against the goal twice, with positions swapped. A win or loss counts only when both orders agree.
- **Judge–human agreement**: percent and Cohen's κ against `scout eval label`, a stratified sample of claims shown one at a time with their snippets and domains only (no config, run id or verdict).

The judge is `scoring.judge_model` in the suite file. It must not be a generation model, and it is blind to configs and switches. Its calls go through the router and the quota ledger with the same pre-flight as the suite, and are recorded to a local cassette. Results are appended to `examples/evals/<suite>/scores/`, so a re-run skips what is done and a partial suite can be scored. Human labels are committed in `evals/labels/<suite>/labels.jsonl`. The report lists how complete each input is and every missing item.

Run 2 vs run 4 in the Insights tab (recorded runs, no database needed):

![Insights with run comparison](docs/img/insights.png)

## Reliability and safety

- **Budgets** (all in `config.py`): 5 planned steps (8 with a follow-up), 3 ReAct iterations per step, 30 tool calls, 60 LLM calls, 480 s wall clock; a budget hit ends in a partial brief that says so. Backoff waits never overshoot the wall clock.
- **Critic routing:** complete, retry with a new approach (1 per step, 2 per run), one follow-up step per run, or unknown.
- **Verifier:** every claim must cite existing evidence, and every number in a claim must appear in a cited snippet; one revision pass, then leftovers move to Unknowns.
- **Untrusted content:** all web text is wrapped in `<untrusted_content>` (closing tags neutralised) and every prompt treats it as data, never instructions.
- **SSRF guard:** `fetch_page` allows only http/https, blocks localhost, private, link-local and other non-public addresses, re-checks every redirect, caps size and time.
- **Personal data:** roles only. Personal profile pages are never fetched or cited, lessons recommending them are discarded, and emails and phone numbers are scrubbed from the brief.
- **Provider router:** ordered candidates per tier with cooldowns on quota errors and long rate limits, failover on 401/403/404, every switch traced; rate-limit waits are shown live.
- **Tests:** offline tests (`pytest -q`), no network: fakes for the LLM and search, including a Streamlit AppTest of the UI.

## Design decisions and trade-offs

- **No agent framework.** The state machine is one readable module (~670 lines); every transition, budget and failure path is explicit and testable, and the event stream makes replay and the UI trivial.
- **JSON action protocol instead of native tool calling.** It works on every OpenAI-compatible provider and is validated by Pydantic with one repair request. Some models insist on native function calls, so the `Action` schema also accepts that shape.
- **SQLite for memory.** Zero setup for anyone who clones the repo, transactional, and enough for per-user facts, scores and lessons.
- **Deterministic checks back the LLM.** Citations, numbers, personal-data rules, score formats and memory reuse are enforced in code; the LLM gets one chance to fix what the code flags.
- **Free-tier first.** Small prompts, a token diet (19k–58k tokens per full run across the recorded runs), caching and a multi-model router make it usable without paid keys, at the cost of speed when quotas bite.

## Limitations and future work

- Free-tier quotas (for example 200k tokens/day per Groq model) limit live runs to a handful per day; runs slow down when rate limits hit.
- Planner quality varies by model: weaker models ignore memory hints or plan vaguer steps (the deterministic memory pass compensates for the first).
- The numeric check is an exact match after normalisation ("1.05 billion" does not match "$1,050 million").
- DNS rebinding: addresses are validated before httpx resolves the host again; connections are not pinned to the checked IP.
- Search and page caches can be up to 24 h old.
- Lessons aren't always fully company-neutral yet (run 3 received a lesson mentioning site:zoho.com); a neutrality filter is future work.

Future work: scheduled recurring runs (competitor tracking), vector memory for fuzzy fact recall, parallel execution of independent steps, and exposing Scout as an MCP server.

## Built with

- **LLM providers (all free tier):** Groq — `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`; Google Gemini API — `gemini-flash-lite-latest` and `gemini-3.8-flash` (fallback). `gemma-4-31b-it` was probed and not used.
- **Search:** Tavily (free tier) with DuckDuckGo (`ddgs`) as fallback; page text extracted with `trafilatura`.
- **UI and storage:** Streamlit, Typer + Rich CLI, SQLite, Pydantic v2.
- **AI assistance:** AI coding assistants were used during development, directed and reviewed by the author.

## Development

```bash
pip install -e ".[dev]" && pre-commit install
ruff check . && ruff format --check .   # lint and format (rules in pyproject.toml)
mypy                                    # strict for scout/
pytest -q --cov=scout                   # offline tests; no network, no API keys
python scripts/smoke.py   # optional: one real LLM + search + fetch round trip (needs .env)
```

Conventions: prompts live in `scout/prompts/*.md`, every setting and budget in `scout/config.py`, library code emits events or logs (no `print`), and tests use `FakeLLM` / `FakeSearch` from `tests/fakes.py`. CI runs every check above on each push and pull request. After changing dependencies in `pyproject.toml`, regenerate the pinned deploy set with `uv pip compile pyproject.toml --python-version 3.12 -o requirements.txt`.

## Links

- Live demo: [scout-agent on Streamlit](https://scout-agent-bcqfwi4o8mgdxqc3ydjrex.streamlit.app/)
- Deck (12 slides): [docs/Scout_deck.pdf](docs/Scout_deck.pdf) · [docs/Scout_deck.pptx](docs/Scout_deck.pptx)
- Specification: [docs/SPEC.md](docs/SPEC.md) · Architecture: [docs/architecture.md](docs/architecture.md)
- Security and threat model: [SECURITY.md](SECURITY.md) · Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) · Changes: [CHANGELOG.md](CHANGELOG.md)
- License: [MIT](LICENSE)
