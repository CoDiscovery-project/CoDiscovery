"""Normalize synthetic asset search terms."""
import re

# Long object identifiers are row filters. They do not describe an asset.
_OBJECT_ID = r"(?<![A-Za-z0-9_])[0-9a-fA-F]{24}(?![A-Za-z0-9_])"
_ID_LIST = re.compile(fr"{_OBJECT_ID}(?:[, ,,\s]+{_OBJECT_ID})*")


def clean_query(query: str) -> str:
    return _ID_LIST.sub("specified ID", query)
