"""Validated public request contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from studio_data.contracts import IDENTIFIER_PATTERN


Scalar = str | int | float | bool | None


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    column_id: str = Field(min_length=1, max_length=256)
    value: Scalar

    @field_validator("value")
    @classmethod
    def bounded_value(cls, value):
        if isinstance(value, str) and len(value) > 2048:
            raise ValueError("Filter values are limited to 2048 characters.")
        return value


class Witness(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: list[Filter] = Field(min_length=1, max_length=8)


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    scenario_id: str = Field(min_length=1, max_length=128, pattern=IDENTIFIER_PATTERN)
    operation: Literal["search", "compare", "predict"]
    recipe_ids: list[str] = Field(default_factory=list, max_length=6)
    query: str = Field(default="", max_length=2048)
    phrase: str | None = Field(default=None, max_length=512)
    level: Literal["table", "column", "cell", "row", "workflow"] = "table"
    table_id: str | None = Field(default=None, max_length=256)
    record_id: str | None = Field(default=None, max_length=256)
    example_id: str | None = Field(default=None, max_length=256)
    evaluation_query_id: str | None = Field(default=None, max_length=256)
    k: int = Field(default=5, ge=1, le=50)
    transformation: Literal["none", "rows", "columns", "shuffle"] = "none"
    column_id: str | None = Field(default=None, max_length=256)
    seed: int = Field(default=19, ge=0, le=4294967295)
    candidate_scope: Literal["all", "cross_source"] = "all"
    serialization: Literal["headers", "values"] = "headers"
    feature_overrides: dict[str, Scalar] = Field(default_factory=dict, max_length=32)
    witness: Witness | None = None
    policy: Literal["fixed", "task_aware"] = "fixed"
    evaluation_mode: Literal["annotated", "exploration"] = "annotated"
    evaluation_split: Literal["development", "evaluation"] | None = None
    budget_ms: float | None = Field(default=None, gt=0, le=600000)

    @field_validator("recipe_ids")
    @classmethod
    def unique_recipes(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("Recipe IDs must be unique.")
        if any(not v or len(v) > 128 for v in values):
            raise ValueError("Invalid recipe ID.")
        return values

    @field_validator("feature_overrides")
    @classmethod
    def bounded_features(cls, values):
        if any(len(k) > 256 or (isinstance(v, str) and len(v) > 2048) for k, v in values.items()):
            raise ValueError("Feature override exceeds the bounded input size.")
        return values
