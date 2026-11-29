"""Daily quota ledger: requests and tokens per provider, model and quota day.

The router consults the ledger before each call and skips a model once it has used
``QuotaPolicy.ratio`` of its daily cap (``scout.config.DAILY_CAPS``). Each provider's quota day
starts at its own reset time (``scout.config.QUOTA_RESET``). Rows live in the memory database
(table ``quota_usage``, schema migration v2), so they survive across runs and processes.
Ledger write failures are logged and ignored: bookkeeping must never break a run.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from scout.config import DAILY_CAPS, QUOTA_FINAL_RATIO, QUOTA_RESET, QUOTA_SKIP_RATIO
from scout.memory.store import MemoryStore, now_utc

logger = logging.getLogger(__name__)

Caps = tuple[int | None, int | None]


@dataclass
class QuotaPolicy:
    """Share of each daily cap the agent may use; raised for the final stages of a run."""

    ratio: float = QUOTA_SKIP_RATIO

    def use_reserve(self) -> None:
        """Let synthesis, verification and reflection use the remaining share of the cap."""
        self.ratio = QUOTA_FINAL_RATIO


@dataclass(frozen=True)
class Usage:
    """One model's usage in its current quota day, with its caps (None = unknown)."""

    provider: str
    model: str
    quota_day: str
    requests: int
    tokens: int
    request_cap: int | None
    token_cap: int | None

    @property
    def label(self) -> str:
        """``provider/model``."""
        return f"{self.provider}/{self.model}"

    @property
    def fraction(self) -> float | None:
        """Largest used share of a known cap, or None when no cap is known."""
        shares = [
            used / cap
            for used, cap in ((self.requests, self.request_cap), (self.tokens, self.token_cap))
            if cap
        ]
        return max(shares) if shares else None


class QuotaLedger:
    """Reads and updates ``quota_usage`` rows on one SQLite connection."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        now: Callable[[], datetime] = now_utc,
        caps: dict[str, Caps] | None = None,
        resets: dict[str, tuple[str, int]] | None = None,
    ) -> None:
        self.conn = conn
        self.now = now
        self.caps = DAILY_CAPS if caps is None else caps
        self.resets = QUOTA_RESET if resets is None else resets

    @classmethod
    def open(cls, db_path: Path, now: Callable[[], datetime] = now_utc) -> QuotaLedger:
        """Ledger on the memory database at ``db_path`` (migrated to the current schema)."""
        return cls(MemoryStore(db_path).conn, now)

    # --- quota days ----------------------------------------------------------------------

    def _reset(self, provider: str) -> tuple[ZoneInfo, int]:
        """Time zone and hour at which ``provider``'s daily quota resets (UTC midnight if unset)."""
        zone, hour = self.resets.get(provider, ("UTC", 0))
        return ZoneInfo(zone), hour

    def quota_day(self, provider: str, at: datetime | None = None) -> str:
        """The provider's quota day containing ``at`` (default now), as YYYY-MM-DD."""
        zone, hour = self._reset(provider)
        local = (at or self.now()).astimezone(zone)
        return (local - timedelta(hours=hour)).date().isoformat()

    def next_reset(self, provider: str, at: datetime | None = None) -> datetime:
        """When the provider's current quota day ends (aware datetime in its time zone)."""
        zone, hour = self._reset(provider)
        local = (at or self.now()).astimezone(zone)
        start = (local - timedelta(hours=hour)).date() + timedelta(days=1)
        return datetime(start.year, start.month, start.day, hour, tzinfo=zone)

    # --- reads ---------------------------------------------------------------------------

    def usage(self, provider: str, model: str) -> Usage:
        """Usage of ``provider/model`` in its current quota day."""
        day = self.quota_day(provider)
        row = self.conn.execute(
            "SELECT requests, tokens FROM quota_usage WHERE provider=? AND model=? AND quota_day=?",
            (provider, model, day),
        ).fetchone()
        requests, tokens = (int(row[0]), int(row[1])) if row else (0, 0)
        request_cap, token_cap = self.caps.get(f"{provider}/{model}", (None, None))
        return Usage(provider, model, day, requests, tokens, request_cap, token_cap)

    def near_cap(self, provider: str, model: str, ratio: float) -> bool:
        """True once the model has used ``ratio`` of a known daily cap."""
        fraction = self.usage(provider, model).fraction
        return fraction is not None and fraction >= ratio

    def today(self, labels: Iterable[str]) -> list[Usage]:
        """Current usage for each ``provider/model`` label, in the given order."""
        out = []
        for label in labels:
            provider, _, model = label.partition("/")
            out.append(self.usage(provider, model))
        return out

    def headroom(self, labels: Iterable[str], ratio: float = QUOTA_SKIP_RATIO) -> tuple[int, int]:
        """(requests, tokens) the models can still serve today before ``ratio`` of their caps.

        Conservative: a model already at ``ratio`` adds nothing, and an unknown cap adds nothing
        to that dimension (the model may stop answering at any time).
        """
        requests = tokens = 0
        for usage in self.today(labels):
            fraction = usage.fraction
            if fraction is not None and fraction >= ratio:
                continue
            if usage.request_cap:
                requests += max(0, int(usage.request_cap * ratio) - usage.requests)
            if usage.token_cap:
                tokens += max(0, int(usage.token_cap * ratio) - usage.tokens)
        return requests, tokens

    # --- writes --------------------------------------------------------------------------

    def _write(self, sql: str, args: tuple[object, ...]) -> None:
        """Run one write and commit; failures are logged, never raised."""
        try:
            self.conn.execute(sql, args)
            self.conn.commit()
        except sqlite3.Error:
            logger.exception("Quota ledger write failed")

    def record(self, provider: str, model: str, tokens: int) -> None:
        """Count one successful request and its tokens."""
        self._write(
            "INSERT INTO quota_usage (provider, model, quota_day, requests, tokens, updated_at)"
            " VALUES (?, ?, ?, 1, ?, ?) ON CONFLICT (provider, model, quota_day) DO UPDATE SET"
            " requests = requests + 1, tokens = tokens + excluded.tokens,"
            " updated_at = excluded.updated_at",
            (provider, model, self.quota_day(provider), max(0, tokens), self.now().isoformat()),
        )

    def _set_at_least(self, provider: str, model: str, requests: int, tokens: int) -> None:
        """Raise today's counts to at least ``requests`` and ``tokens``."""
        self._write(
            "INSERT INTO quota_usage (provider, model, quota_day, requests, tokens, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (provider, model, quota_day) DO UPDATE SET"
            " requests = MAX(requests, excluded.requests), tokens = MAX(tokens, excluded.tokens),"
            " updated_at = excluded.updated_at",
            (provider, model, self.quota_day(provider), requests, tokens, self.now().isoformat()),
        )

    def mark_exhausted(self, provider: str, model: str) -> None:
        """The provider reported its daily quota used up: count the model as at its caps.

        A model with no known cap cannot be marked; the router's in-run cooldown still applies.
        """
        request_cap, token_cap = self.caps.get(f"{provider}/{model}", (None, None))
        if request_cap or token_cap:
            self._set_at_least(provider, model, request_cap or 0, token_cap or 0)

    def correct(
        self, provider: str, model: str, limit_requests: int | None, remaining: int | None
    ) -> None:
        """Set today's request count from the provider's daily limit and remaining headers.

        The provider's count also covers requests made from elsewhere with the same key.
        """
        if limit_requests is None or remaining is None or not 0 <= remaining <= limit_requests:
            return
        self._write(
            "INSERT INTO quota_usage (provider, model, quota_day, requests, tokens, updated_at)"
            " VALUES (?, ?, ?, ?, 0, ?) ON CONFLICT (provider, model, quota_day) DO UPDATE SET"
            " requests = excluded.requests, updated_at = excluded.updated_at",
            (
                provider,
                model,
                self.quota_day(provider),
                limit_requests - remaining,
                self.now().isoformat(),
            ),
        )
