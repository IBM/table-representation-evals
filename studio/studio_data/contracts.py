"""Versioned declarations shared by catalog, data, execution, and reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


Identifier = str
Operation = Literal["search", "compare", "predict"]
Level = Literal["table", "column", "cell", "row", "workflow"]
Family = Literal["analytics", "record_retrieval", "regression"]
IDENTIFIER_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,127}$"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal["1.0"] = "1.0"


class MetricSpec(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    direction: Literal["higher", "lower"]
    unit: str | None = Field(default=None, max_length=80)
    requirement: str = Field(default="", max_length=1000)


class TaskSpec(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    version: str = Field(default="1", min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    family: Family
    renderer: Family
    handler: Family
    operations: list[Operation] = Field(min_length=1, max_length=3)
    levels: list[Level] = Field(min_length=1, max_length=5)
    operation_levels: dict[Operation, list[Level]] = Field(default_factory=dict)
    query_modality: Literal["text", "record", "features", "text_or_record"]
    default_request: dict[str, Any] = Field(default_factory=dict)
    candidate_rules: str = Field(min_length=1, max_length=4000)
    allowed_transformations: list[Literal["none", "rows", "columns", "shuffle"]] = Field(default_factory=lambda: ["none"])
    metrics: list[MetricSpec] = Field(default_factory=list, max_length=30)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    support: Literal["interactive", "upstream_only", "planned"] = "interactive"

    @model_validator(mode="after")
    def consistent_capabilities(self):
        if self.renderer != self.family or self.handler != self.family:
            raise ValueError("Task renderer and handler must match a supported task family.")
        if len(set(self.operations)) != len(self.operations) or len(set(self.levels)) != len(self.levels):
            raise ValueError("Task operations and levels must be unique.")
        for operation, levels in self.operation_levels.items():
            if operation not in self.operations or not levels or any(level not in self.levels for level in levels):
                raise ValueError("Operation-specific levels must be declared task capabilities.")
        operation = self.default_request.get("operation")
        level = self.default_request.get("level")
        if operation not in self.operations or level not in self.operation_levels.get(operation, self.levels):
            raise ValueError("Task defaults must select a supported operation and level.")
        return self


class GuideStep(Contract):
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)


class ScenarioTemplate(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    version: str = Field(default="1", min_length=1, max_length=80)
    dataset_id: str = Field(pattern=IDENTIFIER_PATTERN)
    task_id: str = Field(pattern=IDENTIFIER_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    subtitle: str = Field(default="", max_length=300)
    question: str = Field(default="", max_length=2000)
    description: str = Field(default="", max_length=4000)
    primer_url: str | None = Field(default=None, max_length=500)
    guide: list[GuideStep] = Field(default_factory=list, max_length=12)
    default_request: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("primer_url")
    @classmethod
    def safe_primer(cls, value):
        if value is not None and (not value.startswith("/docs/") or ".." in value or "\\" in value):
            raise ValueError("Primers must reference local Studio documentation.")
        return value


class DatasetPackage(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    version: str = Field(default="1", min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    task_ids: list[str] = Field(min_length=1, max_length=30)
    origin: Literal["real_acquired", "real_imported", "synthetic_constructed"] = "real_acquired"
    preparation_handler: Literal["analytics", "catalog", "prediction", "imported"]
    specification_path: str | None = Field(default=None, max_length=500)
    specification: dict[str, Any] | None = None

    @model_validator(mode="after")
    def source_location(self):
        if bool(self.specification_path) == (self.specification is not None):
            raise ValueError("A dataset needs exactly one specification path or inline specification.")
        if self.specification_path:
            from pathlib import PurePosixPath
            path = PurePosixPath(self.specification_path)
            if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in self.specification_path or path.parts[0] != "scenarios":
                raise ValueError("Dataset specifications must be relative paths inside scenarios/.")
        if self.specification is not None and self.specification.get("scenario_id") != self.id:
            raise ValueError("Inline specification must identify its dataset.")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("Dataset task bindings must be unique.")
        return self


class ExperimentSpec(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    task_id: str = Field(pattern=IDENTIFIER_PATTERN)
    dataset_id: str = Field(pattern=IDENTIFIER_PATTERN)
    scenario_id: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    task_version: str = Field(min_length=1, max_length=80)
    dataset_version: str = Field(min_length=1, max_length=80)
    recipe_ids: list[str] = Field(min_length=1, max_length=20)
    recipe_parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    split: str = Field(min_length=1, max_length=80)
    protocol: str = Field(min_length=1, max_length=1000)
    candidate_scope: str = Field(min_length=1, max_length=1000)
    constraints: dict[str, Any] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=lambda: [19], max_length=20)
    dependency_identity: dict[str, Any] = Field(default_factory=dict)

    @field_validator("recipe_ids")
    @classmethod
    def unique_recipes(cls, value):
        if len(set(value)) != len(value) or any(not item or len(item) > 128 for item in value):
            raise ValueError("Recipe IDs must be unique and bounded.")
        return value


class EvaluationReport(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    experiment: ExperimentSpec
    status: Literal["queued", "running", "completed", "cancelled", "failed"]
    cases: list[dict[str, Any]] = Field(default_factory=list)
    aggregates: list[dict[str, Any]] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)
    failures: list[dict[str, Any]] = Field(default_factory=list)
    costs: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    decision: dict[str, Any] = Field(default_factory=dict)


class RegistrySpec(Contract):
    tasks: list[TaskSpec] = Field(default_factory=list, max_length=100)
    datasets: list[DatasetPackage] = Field(default_factory=list, max_length=500)
    scenarios: list[ScenarioTemplate] = Field(default_factory=list, max_length=500)
