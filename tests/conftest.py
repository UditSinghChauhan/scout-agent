"""Shared test setup: hard-block real network access, and never wait out replay animations."""

from __future__ import annotations

import socket
from types import SimpleNamespace

import pytest


def _no_network(*args: object, **kwargs: object) -> None:
    raise RuntimeError("Tests must not touch the network")


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to resolve a host or open a socket."""
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)


@pytest.fixture(autouse=True)
def replay_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the UI's replay pauses instead of sleeping (replays default to 0.15 s per event).

    Only the UI module's ``time`` is replaced; the returned list holds each pause in seconds.
    """
    from scout.ui import streamlit_app

    sleeps: list[float] = []
    monkeypatch.setattr(streamlit_app, "time", SimpleNamespace(sleep=sleeps.append))
    return sleeps
