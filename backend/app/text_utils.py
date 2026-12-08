"""Tokenization, text similarity and token-cost estimates."""
from __future__ import annotations

import re

_ASCII_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")

_STOP = frozenset({
    "LAST", "DAYS", "DAY", "BY", "AND", "THE", "OF", "IN", "FOR", "PER", "TO", "ON", "A", "AN", "WHAT", "IS", "ARE",
    "RECENT", "WITH", "EACH", "QUERY", "HOW", "MANY", "YESTERDAY", "TODAY", "WEEK", "MONTH", "THIS", "SHOW", "ME", "GET",
})


def extract_terms(text: str) -> list[str]:
    """Extract normalized terms in first-occurrence order and omit stop words."""
    out: list[str] = [t.upper() for t in _ASCII_TOKEN.findall(text)]
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
    seen: set[str] = set()
    terms: list[str] = []
    for t in out:
        if t in _STOP or t in seen:
            continue
        seen.add(t)
        terms.append(t)
    return terms


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_coeff(a: set[str], b: set[str]) -> float:
    """Compute overlap relative to the smaller term set."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def dice(a: set[str], b: set[str]) -> float:
    """Compute the Dice coefficient of two term sets."""
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def char_bigrams(text: str) -> set[str]:
    t = re.sub(r"\s+", "", text.lower())
    return {t[i : i + 2] for i in range(len(t) - 1)} or ({t} if t else set())


def text_similarity(a: str, b: str) -> float:
    """Measure redundancy with Jaccard similarity over character bigrams."""
    return jaccard(char_bigrams(a), char_bigrams(b))


def estimate_tokens(text: str) -> int:
    """Estimate token cost from character counts."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    rest = len(text) - cjk
    return cjk + (rest + 3) // 4
