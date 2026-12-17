# Development

```bash
pip install -e ".[dev]" && pre-commit install
ruff check . && ruff format --check .   # lint and format (rules in pyproject.toml)
mypy                                    # strict for scout/
pytest -q --cov=scout                   # offline tests; no network, no API keys
python scripts/smoke.py   # optional: one real LLM + search + fetch round trip (needs .env)
```

Conventions: prompts live in `scout/prompts/*.md`, every setting and budget in `scout/config.py`, library code emits events or logs (no `print`), and tests use `FakeLLM` / `FakeSearch` from `tests/fakes.py`. CI runs every check above on each push and pull request. After changing dependencies in `pyproject.toml`, regenerate the pinned deploy set with `uv pip compile pyproject.toml --python-version 3.12 -o requirements.txt`.

**Spend each free token once.** `python -m scout run --record "…"` also saves every LLM, search and fetch call to `runs/<run_id>/cassette.jsonl`; `python -m scout replay-run runs/<run_id>` re-executes the agent from it with no network or quota and checks the brief is reproduced byte for byte. `python -m scout quota` shows today's requests and tokens per model; live runs skip a model at 90% of its free daily cap and stop with budget reason `quota` when every model is there. Cassettes stay local (gitignored): they contain the fetched page text.

Screenshots and the demo GIF: `pip install -e '.[capture]' && python -m playwright install chromium`, then `python scripts/capture_demo.py` (needs ffmpeg).

## Repository map

```text
scout/agent/      orchestrator (state machine), intake, planner, executor, critic, synthesizer, verifier, reflector
scout/tools/      web_search, fetch_page (SSRF guard), registry, cache
scout/memory/     SQLite store: runs, facts, sources, lessons, feedback, daily quota ledger
scout/prompts/    one Markdown prompt per stage
scout/ui/ app/    Streamlit UI: live runs, replay, trust panel, insights (theme.css + chips.py)
examples/         12 recorded real runs: trace.jsonl, report.md, metrics.json
evals/            task set, suite, ground truth and results from recorded runs
tests/            offline tests (fake LLM + fake search), one file per area
docs/             architecture, ADRs, evals, deck, spec, screenshots
.github/          CI: lint, format, strict mypy, tests on 3.11–3.13, pinned set, audit, build; wake-demo keeps the live demo awake
```

## Built with

- **LLM providers (all free tier):** Groq — `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`; Google Gemini API — `gemini-flash-lite-latest` and `gemini-3.8-flash` (fallback). `gemma-4-31b-it` was probed and not used.
- **Search:** Tavily (free tier) with DuckDuckGo (`ddgs`) as fallback; page text extracted with `trafilatura`.
- **UI and storage:** Streamlit, Typer + Rich CLI, SQLite, Pydantic v2.
- **AI assistance:** AI coding assistants were used during development, directed and reviewed by the author.
