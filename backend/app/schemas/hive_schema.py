"""Visible and excluded column metadata from a Hive catalog lookup."""
from pydantic import BaseModel, Field


class HiveSchema(BaseModel):
    fields: list[str] = Field(default_factory=list)
    field_aliases: dict[str, str] = Field(default_factory=dict)
    primary_keys: list[str] = Field(default_factory=list)
    partition_field: str | None = None
    excluded: set[str] = Field(default_factory=set)
