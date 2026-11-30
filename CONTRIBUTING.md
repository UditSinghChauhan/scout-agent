# Contributing

## Set up

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Python 3.11–3.13 work
pip install -r requirements.txt -e ".[dev]"
pre-commit install
```

## Before you push

CI runs these checks on every pull request. Run them locally first:

```bash
ruff check . && ruff format --check .
mypy                                   # strict for scout/
pytest -q --cov=scout                  # must stay at 90% or more
```

## Rules

- **No live calls in tests.** Use `FakeLLM` and `FakeSearch` from `tests/fakes.py`. A fixture blocks network access in every test.
- **Fix bugs test-first.** Write a test that fails before the fix and passes after it.
- **Prompts** go in `scout/prompts/*.md`, and **settings and budgets** only in `scout/config.py`. Library code emits events or uses `logging`, never `print`.
- **Dependencies:** add them to `pyproject.toml` with a compatible range, then regenerate the pinned deploy set with `uv pip compile pyproject.toml --python-version 3.12 -o requirements.txt`. A new runtime dependency needs a reason in the PR description.
- **Real numbers only.** Everything in `examples/` and `evals/` comes from real runs. Never edit those files by hand.
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `build:`, `ci:`, `docs:`, `refactor:`, `test:`). Keep one pull request to one topic.
- Report security problems privately. See [SECURITY.md](SECURITY.md).
