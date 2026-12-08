"""Catalog evidence used to check a dataset before choosing a primary asset."""
from typing import Literal

from pydantic import BaseModel, Field


class DatasetField(BaseModel):
    name: str
    alias: str
    role: Literal["metric", "dimension", "unknown"] = "unknown"
    data_type: str = ""
    partition: bool = False
    filter_only: bool = False
    filter_required: bool = False
    default_filter: str = ""
    filter_restricted: bool = False


class DatasetCatalog(BaseModel):
    fields: list[DatasetField] = Field(default_factory=list)
    has_schema: bool = False
    date_field: str | None = None
    rules: list[str] = Field(default_factory=list)


class DatasetCheck(BaseModel):
    source: str = "batch_dataset_aggregate_v1"
    status: Literal["available", "partial", "unknown"] = "unknown"
    field_count: int = 0
    evidence_fields: list[DatasetField] = Field(default_factory=list)
    partition_fields: list[str] = Field(default_factory=list)
    date_field: str | None = None
    filter_fields: dict[str, list[str]] = Field(default_factory=dict)
    rules: list[str] = Field(default_factory=list)
