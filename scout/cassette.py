"""Record/replay cassettes: every live call of a run, so the run can be re-executed for free.

A cassette is ``<run_dir>/cassette.jsonl``, append-only. Line 1 is a header (run id, goal,
settings, start time); each further line is one of:

- ``llm``: a ChatBackend request and the reply (or error) plus the router's provider switches;
- ``web_search`` / ``fetch_page``: a tool's transport call (cache + network) and its result;
- ``clock``: one reading of the run's monotonic clock, so budget and backoff decisions replay too.

Requests are keyed by the sha256 of their canonical JSON. The LLM key covers the messages and
the request parameters (JSON mode, temperature, tier) but never the provider or model, so a replay
works whichever provider answered; the reply records who did. Identical requests (a retry after a
429, a repeated prompt) are answered in recorded order.

Replay is strict: a request with no recorded answer raises :class:`CassetteMissError` instead of
making a live call, and replay never sleeps.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

from scout.llm import (
    CandidateUnavailableError,
    ChatBackend,
    ChatResult,
    CooldownError,
    DailyCapReachedError,
    DeadlineExceededError,
    LLMError,
    Message,
    QuotaExhaustedError,
    TransientLLMError,
)

CASSETTE_FILE = "cassette.jsonl"
SNAPSHOT_FILE = "memory.db"  # the memory database as the recorded run found it
CASSETTE_VERSION = 1
MODES = ("off", "record", "replay")

ToolThunk = Callable[[], dict[str, Any]]

# LLM errors a backend may raise, rebuilt by name on replay.
_LLM_ERRORS: dict[str, type[LLMError]] = {
    cls.__name__: cls
    for cls in (
        LLMError,
        CandidateUnavailableError,
        CooldownError,
        DailyCapReachedError,
        DeadlineExceededError,
        QuotaExhaustedError,
        TransientLLMError,
    )
}


class CassetteMissError(BaseException):
    """Replay met a request the cassette has no answer for.

    It derives from ``BaseException`` on purpose: every stage of the orchestrator catches
    ``Exception`` and falls back (a fallback plan, a fallback brief), which would turn a miss into
    a silently different run. A miss must instead end the replay, like ``KeyboardInterrupt``.
    """


class CassetteError(Exception):
    """The cassette file is missing, unreadable or of an unknown version."""


def cassette_mode(value: str) -> str:
    """Validate a ``SCOUT_CASSETTE`` value."""
    mode = value.strip().lower() or "off"
    if mode not in MODES:
        raise ValueError(f"SCOUT_CASSETTE must be one of {', '.join(MODES)}, not {value!r}")
    return mode


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 kept as is."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_key(kind: str, payload: Any) -> str:
    """sha256 of ``kind`` and the canonical JSON of the request."""
    return hashlib.sha256(f"{kind}\n{canonical_json(payload)}".encode()).hexdigest()


def llm_request(
    messages: Sequence[Message], json_mode: bool, temperature: float, tier: str
) -> dict[str, Any]:
    """The part of a chat request that decides the answer: never the provider or model."""
    return {
        "messages": [dict(m) for m in messages],
        "json_mode": json_mode,
        "temperature": temperature,
        "tier": tier,
    }


def _describe(kind: str, request: Any) -> str:
    """Short human description of a request, for miss errors."""
    if kind == "llm":
        last = request["messages"][-1].get("content", "") if request["messages"] else ""
        return f"tier {request['tier']}, last message {last[:120]!r}"
    return f"args {canonical_json(request)[:160]}"


def _named_error(type_name: str, message: str) -> Exception:
    """An exception whose class name and text match a recorded one (for identical observations)."""
    named: type[Exception] = type(type_name, (Exception,), {})
    return named(message)


def _error_entry(exc: BaseException) -> dict[str, Any]:
    """Serializable description of an exception."""
    entry: dict[str, Any] = {"type": type(exc).__name__, "message": str(exc)}
    for attr in ("retry_after", "reset_after", "model", "daily"):
        if getattr(exc, attr, None) is not None:
            entry[attr] = getattr(exc, attr)
    return entry


def _rebuild_llm_error(entry: dict[str, Any]) -> Exception:
    """The exception a backend raised when the call was recorded."""
    cls = _LLM_ERRORS.get(entry["type"])
    message = entry["message"]
    if cls is TransientLLMError:
        return TransientLLMError(message, entry.get("retry_after"), entry.get("model"))
    if cls is QuotaExhaustedError:
        return QuotaExhaustedError(message, entry.get("reset_after"))
    if cls is CooldownError:
        return CooldownError(message, entry.get("retry_after", 0.0), bool(entry.get("daily")))
    if cls is not None:
        return cls(message)
    return _named_error(entry["type"], message)


class Cassette:
    """One cassette file, opened for recording (append-only) or replay (fully read)."""

    def __init__(self, path: Path, mode: str, header: dict[str, Any]) -> None:
        self.path = path
        self.mode = mode
        self.header = header
        self._fh: Any = None
        self._answers: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self._clock: deque[float] = deque()
        self.total = 0  # recorded llm and tool entries
        self.used = 0

    # --- opening -------------------------------------------------------------------------

    @classmethod
    def record(cls, path: Path, header: dict[str, Any]) -> Cassette:
        """Create a new cassette (never overwrites one) and write its header."""
        cassette = cls(path, "record", {"kind": "header", "v": CASSETTE_VERSION, **header})
        path.parent.mkdir(parents=True, exist_ok=True)
        cassette._fh = path.open("x", encoding="utf-8")
        cassette._write(cassette.header)
        return cassette

    @classmethod
    def replay(cls, path: Path) -> Cassette:
        """Load a recorded cassette for strict replay."""
        try:
            lines = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
        except (OSError, ValueError) as exc:
            raise CassetteError(f"cannot read cassette {path}: {exc}") from exc
        if not lines or lines[0].get("kind") != "header":
            raise CassetteError(f"{path} has no cassette header")
        header = lines[0]
        if header.get("v") != CASSETTE_VERSION:
            raise CassetteError(f"{path} is cassette v{header.get('v')}, expected v1")
        cassette = cls(path, "replay", header)
        for entry in lines[1:]:
            if entry["kind"] == "clock":
                cassette._clock.append(float(entry["t"]))
                continue
            cassette._answers.setdefault((entry["kind"], entry["key"]), deque()).append(entry)
            cassette.total += 1
        return cassette

    def close(self) -> None:
        """Close the file (record mode); safe to call twice."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> Cassette:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def unused(self) -> int:
        """Recorded answers a replay never asked for (a sign the replay diverged)."""
        return self.total - self.used

    # --- entries -------------------------------------------------------------------------

    def _write(self, entry: dict[str, Any]) -> None:
        """Append one line and flush, so a crashed run keeps what it recorded."""
        if self._fh is None:
            raise CassetteError("cassette is closed")
        self._fh.write(canonical_json(entry) + "\n")
        self._fh.flush()

    def add(self, kind: str, request: Any, outcome: dict[str, Any]) -> None:
        """Record a request with its ``response`` or ``error`` (and any extra fields)."""
        self._write(
            {"kind": kind, "key": request_key(kind, request), "request": request, **outcome}
        )
        self.total += 1

    def take(self, kind: str, request: Any) -> dict[str, Any]:
        """The next recorded answer for this request; raises CassetteMissError if there is none."""
        key = request_key(kind, request)
        queue = self._answers.get((kind, key))
        if not queue:
            seen = "all recorded answers were already used" if queue is not None else "none"
            raise CassetteMissError(
                f"cassette miss: no recorded {kind} answer for this request ({seen}; key "
                f"{key[:12]}, {_describe(kind, request)}). The code, prompts or memory differ "
                "from the recording; refusing to make a live call."
            )
        self.used += 1
        return queue.popleft()

    def tick(self, now: Callable[[], float]) -> float:
        """Record one clock reading, or return the next recorded one."""
        if self.mode == "replay":
            if not self._clock:
                raise CassetteMissError("cassette miss: the replay read the clock more often")
            return self._clock.popleft()
        value = now()
        self._write({"kind": "clock", "t": value})
        return value

    def tool(self, name: str, args: dict[str, Any], thunk: ToolThunk) -> dict[str, Any]:
        """Run (and record) a tool's transport call, or answer it from the cassette."""
        if self.mode == "replay":
            entry = self.take(name, args)
            if "error" in entry:
                raise _named_error(entry["error"]["type"], entry["error"]["message"])
            return dict(entry["response"])
        try:
            result = thunk()
        except Exception as exc:
            self.add(name, args, {"error": _error_entry(exc)})
            raise
        self.add(name, args, {"response": result})
        return result


class CassetteClock:
    """A run's monotonic clock: real readings recorded, or recorded readings replayed."""

    def __init__(self, cassette: Cassette, now: Callable[[], float]) -> None:
        self.cassette = cassette
        self.now = now

    def __call__(self) -> float:
        """The current (recorded) monotonic time."""
        return self.cassette.tick(self.now)


class CassetteBackend:
    """ChatBackend that records the inner backend's answers, or replays them without one."""

    def __init__(
        self, cassette: Cassette, inner: ChatBackend | None = None, routed: bool = False
    ) -> None:
        if inner is None and cassette.mode != "replay":
            raise ValueError("recording needs the live backend to record from")
        self.cassette = cassette
        self.inner = inner
        self._routed = routed
        self._switches: list[dict[str, object]] = []

    @property
    def is_router(self) -> bool:
        """Whether the recorded backend picked models per tier (LLM then needs no model name)."""
        return bool(getattr(self.inner, "is_router", False)) if self.inner else self._routed

    @property
    def quota_policy(self) -> Any:
        """The live router's quota policy; None on replay (no quota is spent)."""
        return getattr(self.inner, "quota_policy", None)

    def pop_switches(self) -> list[dict[str, object]]:
        """Provider switches since the last call (recorded ones on replay)."""
        items, self._switches = self._switches, []
        return items

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Message],
        json_mode: bool,
        temperature: float,
        tier: str = "smart",
    ) -> ChatResult:
        """Answer from the cassette (replay) or from the inner backend, recording it."""
        request = llm_request(messages, json_mode, temperature, tier)
        if self.inner is None:
            return self._replay(request)
        try:
            result = self.inner.chat(
                model=model,
                messages=messages,
                json_mode=json_mode,
                temperature=temperature,
                tier=tier,
            )
        except Exception as exc:
            switches = self._inner_switches()
            self.cassette.add("llm", request, {"error": _error_entry(exc), "switches": switches})
            raise
        switches = self._inner_switches()
        response = {
            "text": result.text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "estimated": result.estimated,
            "provider": result.provider,
            "model": result.model,
        }
        self.cassette.add("llm", request, {"response": response, "switches": switches})
        return result

    def _inner_switches(self) -> list[dict[str, object]]:
        """Drain the live router's switches, keeping them for the LLM's notices."""
        pop = getattr(self.inner, "pop_switches", None)
        switches: list[dict[str, object]] = pop() if callable(pop) else []
        self._switches.extend(switches)
        return switches

    def _replay(self, request: dict[str, Any]) -> ChatResult:
        """The recorded reply, or the recorded error raised again."""
        entry = self.cassette.take("llm", request)
        self._switches.extend(entry.get("switches", []))
        if "error" in entry:
            raise _rebuild_llm_error(entry["error"])
        return ChatResult(**entry["response"])
