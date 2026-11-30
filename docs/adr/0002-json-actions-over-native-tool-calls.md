# ADR 0002: JSON actions over native tool calls

**Status:** Accepted. Recorded 2026-11-30; the decision dates from the first version.

## Context

The executor runs a ReAct loop: think, call a tool (`web_search`, `fetch_page`, `recall_memory`), observe, and finally return cited findings. Scout runs on free tiers behind a router that fails over between Groq models (gpt-oss-120b, qwen3.8-27b, gpt-oss-20b) and Gemini through its OpenAI-compatible endpoint ([ADR 0005](0005-free-tier-router-quota-ledger-sequential-steps.md)). Native tool calling differs across these: some models emit native calls even when asked for text, and Groq answers `400 tool_use_failed` when a model emits a call the request did not declare.

## Decision

Every model reply is one JSON object validated by a Pydantic schema: `Action` in [`scout/schemas.py`](../../scout/schemas.py) is `{"thought", "type": "tool" | "finish", "tool", "args", "findings"}`. The protocol lives in the prompt ([`scout/prompts/executor.md`](../../scout/prompts/executor.md)); tools describe themselves with a name, description and JSON argument schema in [`scout/tools/registry.py`](../../scout/tools/registry.py). [`scout/llm.py`](../../scout/llm.py) extracts the JSON, validates it and, on failure, sends one repair request with the validation error. Two tolerances keep weaker models working: `Action` also accepts the native `{"name", "arguments"}` shape (a `model_validator`), and a rejected native call from the provider is turned into text for the repair pass instead of failing the step.

## Consequences

- One protocol for every provider and model in the router; failover never changes how tools are called.
- Validation errors are explicit and recoverable: the trace shows `invalid action JSON` and the retry, and the UI marks it as recovered.
- Recorded LLM requests are plain chat messages, which keeps cassette keys simple ([ADR 0006](0006-record-replay-cassettes.md)).
- Costs: the schema instruction adds prompt tokens on every call; a malformed reply costs a repair call; there is no provider-side argument validation, so `Action` and the tool registry must validate arguments themselves.

## Alternatives

- **Native function calling everywhere:** cleaner when one provider is used, but behaviour differs across the router's models and failover would change semantics mid-run.
- **Provider "JSON mode" alone:** guarantees syntax, not shape; still needs schema validation, which is what Scout does.
- **Constrained decoding (grammars):** not available on the free hosted endpoints Scout targets.
