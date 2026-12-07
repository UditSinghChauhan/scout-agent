"""Central settings and budgets for Scout.

Every tunable value lives here (docs/SPEC.md §4 "Budgets", §6 "Settings and budgets come only
from scout/config.py"). Values come from environment variables, optionally seeded from a local
``.env`` file, and any field can be overridden per run with :meth:`Settings.with_overrides`.
"""

from __future__ import annotations

import functools
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any


def project_root(package_dir: Path) -> Path:
    """Where data/, runs/, examples/, evals/ and .env live.

    The source checkout when ``package_dir`` sits next to ``pyproject.toml`` (a clone, or an
    editable install); otherwise, for an installed wheel, the current working directory.
    """
    checkout = package_dir.parent
    return checkout if (checkout / "pyproject.toml").is_file() else Path.cwd()


REPO_ROOT = project_root(Path(__file__).resolve().parent)
DEFAULT_ENV_FILE = REPO_ROOT / ".env"

# Allowed values of each ablation switch; the first one is the default (Scout as shipped).
ABLATION_CHOICES: dict[str, tuple[str, ...]] = {
    "playbook": ("purpose", "generic"),
    "critic": ("on", "off"),
    "lessons": ("on", "off"),
}


@dataclass(frozen=True)
class Settings:
    """Immutable Scout configuration. API keys are excluded from ``repr``."""

    # LLM access (any OpenAI-compatible endpoint).
    llm_base_url: str = ""
    llm_api_key: str = field(default="", repr=False)
    scout_model: str = ""
    scout_fast_model: str = ""
    llm_temperature: float = 0.2
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 4
    llm_backoff_base_s: float = 1.0
    llm_backoff_max_s: float = 30.0
    llm_json_mode: bool = True
    # Router (A1): "auto" routes when a provider key (GROQ_API_KEY / GEMINI_API_KEY) is set,
    # "on" always routes (Groq falls back to LLM_API_KEY when LLM_BASE_URL is Groq), "off" never.
    llm_router: str = "auto"
    groq_api_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    router_max_wait_s: float = 20.0  # a longer 429 wait puts the candidate in cooldown
    synthesis_grace_s: float = 60.0  # synthesis may run this long past the wall clock
    # Cassettes: "record" writes runs/<run_id>/cassette.jsonl; replays use `scout replay-run`.
    cassette: str = "off"

    # Search.
    tavily_api_key: str = field(default="", repr=False)
    search_max_results: int = 5
    search_timeout_s: float = 10.0
    search_snippet_chars: int = 200

    # Fetching.
    fetch_timeout_s: float = 15.0
    fetch_max_bytes: int = 2_000_000
    fetch_max_chars: int = 2_000
    fetch_max_redirects: int = 5
    fetch_user_agent: str = "ScoutResearchBot/0.1 (+https://github.com/scout-agent)"

    # Budgets (docs/SPEC.md §4).
    max_planned_steps: int = 5
    max_total_steps: int = 8
    max_followups: int = 1
    max_retries_per_step: int = 1
    max_retries_per_run: int = 2
    max_react_iterations: int = 3
    max_tool_calls: int = 30
    max_llm_calls: int = 60
    max_wall_clock_s: float = 480.0

    # Context (docs/SPEC.md §4 context management; token diet).
    scratchpad_full_observations: int = 2

    # Evidence provenance: a finding's snippet must be found in the source text the model saw,
    # exactly or as one contiguous block covering at least this share of the snippet.
    snippet_match_ratio: float = 0.85
    # Shorter snippets (normalised characters) prove nothing and are rejected, unless the cited
    # source text is itself shorter; then the whole source text is stored as the snippet.
    snippet_min_chars: int = 20

    # Safety: personal profile pages are never fetched or cited (roles only, SPEC §3 non-goals).
    personal_profile_patterns: tuple[str, ...] = (
        "linkedin.com/in/",
        "linkedin.com/pub/",
        "facebook.com/profile.php",
    )

    # Caching (A3).
    cache_enabled: bool = True
    cache_ttl_s: float = 24 * 3600.0

    # Memory and learning (docs/SPEC.md §3).
    fact_ttl_days: int = 7  # volatility "stable"
    news_ttl_days: int = 2  # volatility "news"
    memory_max_facts: int = 15
    memory_max_chars: int = 6_000  # ~1.5k tokens of recalled facts in the planner prompt
    source_rerank_weight: float = 0.5  # max shift 0.25 vs a 0.2 rank step (n=5): ~one place
    lessons_top_n: int = 3
    lesson_merge_overlap: float = 0.6
    reflector_max_lessons: int = 3
    reflector_max_words: int = 25

    # Ablation switches (eval suite). The defaults are Scout as shipped.
    # playbook "generic": intake still classifies the purpose, but every stage gets the general
    # playbook (planner hints, critic purpose, brief sections, no score).
    playbook: str = "purpose"
    critic: str = "on"  # "off": no critic call; every executed step counts as complete
    lessons: str = "on"  # "off": no lessons recalled into the planner, no reflector call

    # Paths.
    data_dir: Path = REPO_ROOT / "data"
    runs_dir: Path = REPO_ROOT / "runs"
    examples_dir: Path = REPO_ROOT / "examples"  # committed real runs, replayable with no key

    def __post_init__(self) -> None:
        """Normalise and validate the ablation switches (a typo must fail, not mean "off")."""
        for name, allowed in ABLATION_CHOICES.items():
            value = str(getattr(self, name)).strip().lower()
            if value not in allowed:
                raise ValueError(
                    f"Invalid value for {env_name(name)}: {getattr(self, name)!r} "
                    f"(expected one of {', '.join(allowed)})"
                )
            object.__setattr__(self, name, value)

    @property
    def ablations(self) -> dict[str, str]:
        """The ablation switches of this configuration."""
        return {name: getattr(self, name) for name in ABLATION_CHOICES}

    @property
    def fast_model(self) -> str:
        """Model for the executor and critic; falls back to the main model."""
        return self.scout_fast_model or self.scout_model

    @property
    def has_tavily(self) -> bool:
        """Whether a Tavily key is configured."""
        return bool(self.tavily_api_key)

    @property
    def db_path(self) -> Path:
        """SQLite memory database."""
        return self.data_dir / "scout.db"

    @property
    def cache_dir(self) -> Path:
        """Disk cache for search and fetch results."""
        return self.data_dir / "cache"

    @property
    def dev_runs_dir(self) -> Path:
        """Committed development runs: scored by evals and shown in Insights, not replayed."""
        return self.examples_dir / "dev-runs"

    def with_overrides(self, **overrides: Any) -> Settings:
        """Return a copy with the given fields replaced (e.g. per-run budget overrides)."""
        return replace(self, **overrides)


# Environment variable name for each settings field. Fields not listed use SCOUT_<FIELD>.
_ENV_NAMES: dict[str, str] = {
    "llm_base_url": "LLM_BASE_URL",
    "llm_api_key": "LLM_API_KEY",
    "scout_model": "SCOUT_MODEL",
    "scout_fast_model": "SCOUT_FAST_MODEL",
    "tavily_api_key": "TAVILY_API_KEY",
    "groq_api_key": "GROQ_API_KEY",
    "gemini_api_key": "GEMINI_API_KEY",
}


def env_name(field_name: str) -> str:
    """Return the environment variable that sets ``field_name``."""
    return _ENV_NAMES.get(field_name, f"SCOUT_{field_name.upper()}")


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a simple ``KEY=VALUE`` .env file; missing file yields an empty dict."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _coerce(name: str, raw: str, default: Any) -> Any:
    """Convert a raw env string to the type of the field default."""
    try:
        if isinstance(default, bool):
            return raw.strip().lower() in {"1", "true", "yes", "on"}
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
        if isinstance(default, Path):
            return Path(raw).expanduser()
    except ValueError as exc:
        expected = type(default).__name__
        raise ValueError(f"Invalid value for {env_name(name)}: expected {expected}") from exc
    return raw.strip()


def load_settings(
    env: Mapping[str, str] | None = None,
    env_file: Path | None = DEFAULT_ENV_FILE,
) -> Settings:
    """Build settings from ``env`` (default ``os.environ``) layered over ``env_file``.

    Real environment variables win over the .env file. Empty values keep the default.
    Pass ``env_file=None`` to ignore any .env file (tests do this). The ``SCOUT_ENV_FILE``
    environment variable overrides the default path ("none" disables the file).
    """
    override = os.environ.get("SCOUT_ENV_FILE")
    if override is not None and env_file == DEFAULT_ENV_FILE:
        env_file = None if override.strip().lower() in ("", "none") else Path(override)
    merged: dict[str, str] = read_env_file(env_file) if env_file else {}
    merged.update(os.environ if env is None else env)
    defaults = Settings()
    kwargs: dict[str, Any] = {}
    for f in fields(Settings):
        raw = merged.get(env_name(f.name), "")
        if raw.strip():
            kwargs[f.name] = _coerce(f.name, raw, getattr(defaults, f.name))
    return Settings(**kwargs)


@functools.cache
def git_commit() -> str:
    """Short commit hash of the working tree ("+dirty" if modified), or "unknown"."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{head}+dirty" if dirty else head or "unknown"


# --- LLM routing table (A1). No secrets here: keys are read from Settings by provider name. ---


@dataclass(frozen=True)
class Provider:
    """An OpenAI-compatible provider; its key lives in Settings.<name>_api_key (from .env)."""

    name: str
    base_url: str
    key_env: str


@dataclass(frozen=True)
class Candidate:
    """One (provider, model) option in a routing tier, plus extra request parameters."""

    provider: str
    model: str
    params: tuple[tuple[str, str], ...] = ()

    @property
    def label(self) -> str:
        """Human-readable id such as ``groq/openai/gpt-oss-120b``."""
        return f"{self.provider}/{self.model}"


PROVIDERS: dict[str, Provider] = {
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": Provider(
        "gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"
    ),
}

# Verified 2026-09-27 via Groq /models and console.groq.com/docs/rate-limits (free tier: each
# model 30 RPM, 1K RPD, 8K TPM, 200K TPD, quotas independent per model) and the Gemini /models
# list (gemini-3.8-flash measured at 20 RPD; Gemini publishes no free-tier table any more).
_LOW = (("reasoning_effort", "low"),)
ROUTES: dict[str, tuple[Candidate, ...]] = {
    "smart": (
        Candidate("groq", "openai/gpt-oss-120b", _LOW),
        Candidate("groq", "qwen/qwen3.8-27b"),
        Candidate("groq", "openai/gpt-oss-20b", _LOW),
        Candidate("gemini", "gemini-flash-lite-latest"),
        Candidate("gemini", "gemini-3.8-flash"),
    ),
    "fast": (
        Candidate("groq", "qwen/qwen3.8-27b"),
        Candidate("groq", "openai/gpt-oss-120b", _LOW),
        Candidate("groq", "openai/gpt-oss-20b", _LOW),
        Candidate("gemini", "gemini-flash-lite-latest"),
        Candidate("gemini", "gemini-3.8-flash"),
    ),
}


# --- Daily quotas (quota ledger, scout/quota.py). ---

# When each provider's daily quota resets: (IANA time zone, hour of day).
QUOTA_RESET: dict[str, tuple[str, int]] = {
    # ai.google.dev/gemini-api/docs/rate-limits (checked 2026-11-28): "Requests per day (RPD)
    # quotas reset at midnight Pacific time."
    "gemini": ("America/Los_Angeles", 0),
    # console.groq.com/docs/rate-limits (checked 2026-11-28) does not state a reset time.
    # Assumption: midnight UTC. The x-ratelimit-*-requests headers correct the ledger anyway.
    "groq": ("UTC", 0),
}

# Free-tier daily caps per candidate label: (requests per day, tokens per day); None = unknown.
DAILY_CAPS: dict[str, tuple[int | None, int | None]] = {
    # console.groq.com/docs/rate-limits (checked 2026-11-28): 30 RPM, 1K RPD, 8K TPM, 200K TPD.
    "groq/openai/gpt-oss-120b": (1_000, 200_000),
    "groq/openai/gpt-oss-20b": (1_000, 200_000),
    "groq/qwen/qwen3.8-27b": (1_000, 200_000),
    # Gemini publishes no free-tier numbers (limits are shown only in AI Studio). 20 RPD was
    # measured on 2026-09-27; flash-lite was never measured, so it is counted but never skipped.
    "gemini/gemini-3.8-flash": (20, None),
    "gemini/gemini-flash-lite-latest": (None, None),
}

QUOTA_SKIP_RATIO = 0.9  # intake, plan, execute, critic: skip a model at 90% of its daily cap
QUOTA_FINAL_RATIO = 1.0  # synthesis, verify, reflect may use the last 10% to finish the brief


# --- Eval suite (scout/suite.py). ---

# Pre-flight estimate when no past run exists: (LLM requests, tokens) per run, the medians of the
# 11 committed runs in examples/ and examples/dev-runs/ at 3616262 (30 calls, 38,190 tokens).
DEFAULT_RUN_COST = (30, 38_190)


# --- Eval scoring (scout/judge.py, scout/labels.py, scout/score_report.py). ---

GROUND_TRUTH_DIR = REPO_ROOT / "evals" / "ground_truth"  # one <task-id>.yaml per suite task
LABELS_DIR = REPO_ROOT / "evals" / "labels"  # <suite-id>/labels.jsonl: human claim labels
JUDGE_TEMPERATURE = 0.0  # the judge should give the same verdict for the same input
# Groq's free tier allows 8K tokens per minute per model, and a request above that is refused
# outright, so a judge prompt stays well below it: snippets are cut and a bigger prompt is skipped.
JUDGE_SNIPPET_CHARS = 400
JUDGE_MAX_PROMPT_TOKENS = 5_500
JUDGE_OUTPUT_TOKENS = 1_500  # pre-flight allowance for one judge reply
# A judge call that meets a per-minute cooldown (longer than router_max_wait_s) waits it out, up
# to this long and this many times per call, instead of pausing; a daily quota always pauses.
JUDGE_MAX_COOLDOWN_WAIT_S = 60.0
JUDGE_MAX_COOLDOWN_WAITS = 5
# Purpose-aware vs generic: the pair of configs the pairwise judge compares (task x repeat).
PAIRWISE_CONFIGS = ("purpose_aware", "generic")

# Key-shaped strings the privacy gate refuses to commit (kind -> regex). Bare prefixes would
# match ordinary words ("risk-", "task-"), so each pattern needs a key-length run of characters.
SECRET_PATTERNS: dict[str, str] = {
    "Groq API key": r"gsk_[A-Za-z0-9]{20,}",
    "Google API key": r"AIza[0-9A-Za-z_-]{30,}",
    "Google API key (new format)": r"(?<![A-Za-z0-9])AQ\.[A-Za-z0-9_-]{30,}",
    "Tavily API key": r"tvly-[A-Za-z0-9_-]{16,}",
    "secret key": r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}",
}


def route_labels() -> list[str]:
    """Every candidate label in ROUTES, in first-seen order (e.g. ``groq/openai/gpt-oss-120b``)."""
    return list(dict.fromkeys(c.label for tier in ROUTES.values() for c in tier))


def _host(url: str) -> str:
    """Hostname of a URL, lowercase."""
    return url.split("://", 1)[-1].split("/", 1)[0].lower()


def provider_key(settings: Settings, provider: Provider) -> str:
    """API key for ``provider``; LLM_API_KEY counts when LLM_BASE_URL points at the same host."""
    key = getattr(settings, f"{provider.name}_api_key", "")
    same_host = _host(settings.llm_base_url) == _host(provider.base_url)
    if not key and settings.llm_api_key and same_host:
        key = settings.llm_api_key
    return key


def llm_configured(settings: Settings) -> bool:
    """True if any LLM key is available (router provider keys or LLM_API_KEY)."""
    return bool(settings.llm_api_key or settings.groq_api_key or settings.gemini_api_key)


def router_enabled(settings: Settings) -> bool:
    """Whether the multi-provider router should be used."""
    mode = settings.llm_router.strip().lower()
    if mode == "off":
        return False
    if mode == "on":
        return any(provider_key(settings, p) for p in PROVIDERS.values())
    return bool(settings.groq_api_key or settings.gemini_api_key)
