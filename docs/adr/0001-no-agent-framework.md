# ADR 0001: No agent framework

**Status:** Accepted. Recorded 2026-11-30; the decision dates from the first version.

## Context

Scout's control flow is Intake → Recall → Plan → [Execute ⇄ Critique]* → Synthesize → Verify → Reflect, with conditional edges: the critic can retry a step with a new approach, add one follow-up step, or mark it unknown. Every loop has a budget (steps, ReAct iterations, tool calls, LLM calls, wall clock). Three consumers need the same view of a run: the CLI, the Streamlit UI (live and replay) and the trace file that evals are computed from. The project is also a portfolio piece, where a reviewer should be able to read one file and see every transition.

## Decision

The orchestrator is a plain Python generator, `Orchestrator.run(goal) -> Iterator[Event]` in [`scout/agent/orchestrator.py`](../../scout/agent/orchestrator.py), about 730 lines. Each stage is a method that yields typed `Event`s; transitions, budgets and failure paths are ordinary `if` statements. `RunRecorder` writes the stream to `trace.jsonl`, and the UI reducer ([`scout/ui/viewmodel.py`](../../scout/ui/viewmodel.py)) folds the same events into a view, for live runs and replays alike.

## Consequences

- Every edge and budget is visible and unit-testable with `FakeLLM` / `FakeSearch`; there is no hidden retry or prompt the framework adds.
- Replay, the UI, `scout eval --from-runs` and the ablation switches all reuse the event stream, so they cannot drift from what the agent did.
- Scout owns what frameworks provide for free: the JSON action protocol ([ADR 0002](0002-json-actions-over-native-tool-calls.md)), retries and backoff, tool registry, memory and tracing. That is more code to maintain (orchestrator, `llm.py`, `router.py`, `tools/registry.py`).
- No built-in parallelism, checkpoint store or visual graph editor ([ADR 0005](0005-free-tier-router-quota-ledger-sequential-steps.md) explains why steps stay sequential).

## Alternatives

- **LangGraph:** the closest fit (explicit graph, conditional edges, checkpoints). Rejected for this project because the graph is small, the event stream would need adapting to LangGraph's state model, and the framework would sit between the reader and the transitions.
- **CrewAI / AutoGen (multi-agent):** role-play conversation between agents makes the control flow emergent and harder to budget or replay deterministically.
- **LangChain agents:** tool calling and memory abstractions tied to provider-specific function calling, which the free-tier models handle unevenly ([ADR 0002](0002-json-actions-over-native-tool-calls.md)).
