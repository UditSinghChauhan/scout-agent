# Changelog

All notable changes, newest first, one entry per merged pull request. Scout has not had a tagged release yet.

## #9: Hardening: packaging, types, CI, CLI polish (`build/hardening`)

- **Packaging:** installs as a package (hatchling) with a `scout` command. Prompts and the Streamlit UI ship in the wheel. An installed Scout keeps `data/`, `runs/` and `examples/` in the working directory. `requirements.txt` is the exact pinned deploy set (`uv pip compile`).
- **Types:** `mypy` is strict for `scout/` and clean.
- **CI:** lint and format, mypy, tests on Python 3.11–3.13 with coverage ≥ 90%, a test job on the pinned set with a drift check, `pip-audit`, a wheel build smoke test. Also Dependabot and pre-commit.
- **Dependencies:** streamlit 1.67 and pillow 13 clear 20 pillow advisories.
- **CLI:** `scout --help` starts in ~0.1 s (was ~2.5 s). The quota table shows full model names. Suite output shows one line per rate-limit wait, a `run N/total` counter and a per-run summary.
- **Refactor:** `execute_step` is split into small helpers (radon E → A), and `render_event` is a dispatch table. No agent behaviour change.
- **Container and docs:** a multi-stage, non-root Dockerfile that serves the UI in replay mode, plus `SECURITY.md`, `CONTRIBUTING.md` and this changelog.

## #8: Score suite briefs with ground truth, a blind judge and hand labels (2026-11-29)

- `evals/ground_truth/<task>.yaml` with a strict schema; `scout eval truth --check` validates it.
- Key-fact recall without an LLM: number matching tolerates units and Indian-English scales (lakh/crore), and text facts use keyword rules.
- `scout eval judge`: a resumable, quota-aware LLM judge for claim support and blind purpose-aware vs generic comparisons.
- `scout eval label`: blind, stratified hand labels. `scout eval score`: a deterministic report with judge–human agreement.

## #7: Resumable, quota-aware ablation eval suite (2026-11-29)

- Ablation switches `--playbook generic`, `--critic off` and `--lessons off` (and their `SCOUT_*` env vars). The defaults are unchanged.
- `scout eval suite evals/suite.yaml`: resumes where it stopped and runs a pre-flight quota check before each run. With `--frozen-cache`, every configuration sees the same web content.
- `scout eval report`: a deterministic Markdown report (medians and ranges per config × task, warm-vs-cold pairs).
- Router model allow-list and daily quota headroom.

## #6: Record/replay cassettes and a daily quota ledger (2026-11-28)

- `scout run --record` writes a cassette of every LLM, search, fetch and clock call. `scout replay-run <dir>` re-executes the run offline and fails unless `report.md` is reproduced byte for byte.
- A quota ledger counts requests and tokens per model and quota day. The router skips a model at 90% of its daily cap, and runs stop with budget reason `quota`.
- `scout quota` shows today's usage per model.

## #5: Regenerable evals with pre-verify coverage and wait time (2026-11-28)

- Derived metrics computed from the trace: pre-verify citation coverage, claims flagged, rate-limit wait time and active time. An unknown wait is reported as `n/a`, never 0.
- `scout eval --from-runs` regenerates `evals/results.md` from the recorded runs.

## #4: Close the provenance follow-ups from #3 (2026-11-28)

- Memory schema migrations are tracked in `PRAGMA user_version`. Facts saved before the provenance check are excluded from recall until saved again.
- A minimum snippet length (`SCOUT_SNIPPET_MIN_CHARS`, default 20): shorter snippets are rejected as `snippet_too_short` unless the source text itself is that short.
- Personal-profile URLs in `tool_call` events are replaced by their domain. The fetch is still refused.

## #3: Check finding snippets against the source the model saw (2026-11-28)

- A finding is accepted only if its snippet is found in the text the model was shown for the cited URL, and the stored snippet becomes that span of the source.
- New `evidence_rejected` event (personal-profile rejections carry only the domain) and a `snippets_rejected` metric.
