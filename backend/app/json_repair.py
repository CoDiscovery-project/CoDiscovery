"""Recover complete JSON values from truncated model responses."""
from __future__ import annotations

import json
from typing import Any

MAX_TRIES = 50


def close_open_brackets(s: str) -> str | None:
    """Close unmatched containers outside string literals. Return None for invalid nesting or incomplete strings."""
    stack: list[str] = []
    in_str = escape = False
    for ch in s:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack and ((ch == "}" and stack[-1] == "{") or (ch == "]" and stack[-1] == "[")):
                stack.pop()
            else:
                return None
    if in_str:
        return None
    return s + "".join("}" if c == "{" else "]" for c in reversed(stack))


def try_partial_parse(text: str) -> dict[str, Any] | None:
    if not text or not text.lstrip().startswith("{"):
        return None
    tried = 0
    for i in range(len(text) - 1, -1, -1):
        if text[i] not in "]}":
            continue
        tried += 1
        if tried > MAX_TRIES:
            break
        cand = close_open_brackets(text[: i + 1])
        if cand is None:
            continue
        try:
            data = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None
