"""Tiny text helpers: keyword sets and overlap similarity (Unknowns and lesson dedupe), folded
words and phrases, and quantities with scale words and units (ground-truth matching)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
STOPWORDS = frozenset(
    "the and for with from that this what who how are was were their its about into over have "
    "has had not but they them you your our any all can will does did which when where there "
    "than then also such use uses used using found find could would should company".split()
)


def keywords(text: str) -> set[str]:
    """Lowercase content words (3+ chars, stopwords removed, naive plural strip)."""
    words = set()
    for w in _WORD_RE.findall(text.lower()):
        if w in STOPWORDS:
            continue
        words.add(w[:-1] if len(w) > 4 and w.endswith("s") else w)
    return words


def overlap(a: str, b: str) -> float:
    """Overlap coefficient of keyword sets: |A∩B| / min(|A|, |B|); 0 when either is empty."""
    ka, kb = keywords(a), keywords(b)
    if not ka or not kb:
        return 0.0
    return len(ka & kb) / min(len(ka), len(kb))


def dedupe(items: list[str], threshold: float = 0.6) -> list[str]:
    """Keep the first of any items whose keyword overlap reaches ``threshold``."""
    kept: list[str] = []
    for item in items:
        if not any(overlap(item, k) >= threshold for k in kept):
            kept.append(item)
    return kept


# --- folded words and phrases --------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Case- and accent-insensitive form of ``text`` ("Café" -> "cafe")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _stem(word: str) -> str:
    """Naive plural strip, the same rule as :func:`keywords`."""
    return word[:-1] if len(word) > 4 and word.endswith("s") else word


def words(text: str) -> list[str]:
    """Folded alphanumeric words of ``text``, plurals stripped, in order."""
    return [_stem(w) for w in _TOKEN_RE.findall(fold(text))]


def has_phrase(text: str, phrase: str) -> bool:
    """Whether ``phrase`` occurs in ``text`` as whole consecutive words (folded, plural-blind)."""
    wanted, have = words(phrase), words(text)
    if not wanted:
        return False
    size = len(wanted)
    return any(have[i : i + size] == wanted for i in range(len(have) - size + 1))


# --- quantities ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    """A number read from text, with its scale applied and its unit ("usd", "inr", "%"...)."""

    value: float
    unit: str | None = None


_SCALES = {
    "k": 1e3,
    "thousand": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "cr": 1e7,
    "crore": 1e7,
    "crores": 1e7,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
}
UNIT_ALIASES = {
    "$": "usd",
    "us$": "usd",
    "usd": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "₹": "inr",
    "inr": "inr",
    "rs": "inr",
    "rs.": "inr",
    "rupee": "inr",
    "rupees": "inr",
    "€": "eur",
    "eur": "eur",
    "euro": "eur",
    "euros": "eur",
    "£": "gbp",
    "gbp": "gbp",
    "%": "%",
    "percent": "%",
    "per cent": "%",
}
_EVIDENCE_ID_RE = re.compile(r"\bE\d+\b")  # cited evidence ids are not quantities
# Digits and separators follow scout.agent.verifier.numbers_in: "," and "." between digit groups,
# commas being thousands separators. A number glued to letters ("Q3", "FY2024") is skipped.
_QUANTITY_RE = re.compile(
    r"(?P<pre>us\$|\$|₹|€|£|\b(?:usd|inr|rs\.?|eur|gbp)\s*)?"
    r"(?<![a-z0-9_])(?<![0-9][.,])"
    r"(?P<num>\d+(?:[.,]\d+)*)"
    r"(?:\s*(?P<scale>thousand|lakhs?|lacs?|crores?|cr|million|mn|billion|bn|k|m|b)(?![a-z0-9]))?"
    r"(?P<post>\s*(?:%|per\s+cent\b|percent\b|usd\b|inr\b|eur\b|gbp\b"
    r"|dollars?\b|rupees?\b|euros?\b))?"
)


def canonical_unit(unit: str | None) -> str | None:
    """A currency code or "%" for a known unit spelling; any other unit folded as is."""
    if unit is None:
        return None
    key = " ".join(fold(unit).split())
    return UNIT_ALIASES.get(key, key or None)


def quantities(text: str) -> list[Quantity]:
    """Every number in ``text`` as a :class:`Quantity`.

    "18,000", "18k", "18 thousand" and "0.18 lakh" all read as 18000; "$1.2bn" as 1.2e9 usd;
    "₹500 crore" as 5e9 inr; "40%" as 40 "%". Evidence ids such as "E12" are ignored.
    """
    found: list[Quantity] = []
    for match in _QUANTITY_RE.finditer(fold(_EVIDENCE_ID_RE.sub(" ", text))):
        value = float(match["num"].replace(",", ""))
        if match["scale"]:
            value *= _SCALES[match["scale"]]
        marker = (match["pre"] or match["post"] or "").strip()
        found.append(Quantity(value, canonical_unit(marker) if marker else None))
    return found
