"""Use-case planning with explicit assumptions and verified annotation availability."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from threading import RLock
from typing import Literal
import uuid
import tempfile

from pydantic import BaseModel, ConfigDict, Field

from api import data
from api.models import RunRequest
from studio_data import registry
from studio_data.contracts import IDENTIFIER_PATTERN
from studio_data.paths import child_path


ROOT = Path(__file__).resolve().parents[1]
USE_CASES_PATH = ROOT / "scenarios" / "use-cases.json"
PLANS_ROOT = Path(os.environ.get("TEMBED_PLANS_ROOT", Path(os.environ.get("TEMBED_ARTIFACT_ROOT", ROOT / "artifacts")) / "plans"))
MAX_DRAFTS = 100
_DRAFT_LOCK = RLock()
Intent = Literal["find-tables", "find-fields-values", "match-records", "preserve-relationships", "predict-number", "enrich-table"]


class PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Goal(PlanModel):
    intent_id: Intent | None = None
    description: str = Field(default="", max_length=4000)
    record_relation: Literal["same_entity", "similar", "substitute", "unsure"] = "unsure"


class Inputs(PlanModel):
    data_source: Literal["example", "own", "synthetic", "none"] = "example"
    dataset_id: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    source_count: int = Field(default=1, ge=1, le=10)
    target_column: str | None = Field(default=None, min_length=1, max_length=256)
    language: str | None = Field(default=None, max_length=100)


class Truth(PlanModel):
    labels: Literal["none", "partial", "complete", "unknown"] = "unknown"
    definition: str = Field(default="", max_length=4000)


class Constraints(PlanModel):
    budget_ms: float | None = Field(default=None, gt=0, le=600000)
    offline: bool = True
    hardware: Literal["cpu", "gpu", "unknown"] = "cpu"
    preparation: Literal["minimal", "available"] = "minimal"


class PlanRequest(PlanModel):
    schema_version: Literal["1.0"] = "1.0"
    goal: Goal = Field(default_factory=Goal)
    inputs: Inputs = Field(default_factory=Inputs)
    truth: Truth = Field(default_factory=Truth)
    constraints: Constraints = Field(default_factory=Constraints)


class DraftRequest(PlanModel):
    id: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    plan: PlanRequest


class Draft(PlanModel):
    schema_version: Literal["1.0"] = "1.0"
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    plan: PlanRequest
    created_at: str = Field(max_length=80)
    updated_at: str = Field(max_length=80)


class ScenarioFromPlan(PlanModel):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)
    plan: PlanRequest


class UseCase(PlanModel):
    id: Intent
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(max_length=4000)
    task_id: str = Field(pattern=IDENTIFIER_PATTERN)
    operation: Literal["search", "compare", "predict"]
    level: Literal["table", "column", "cell", "row", "workflow"]
    support: Literal["interactive", "upstream_only"]
    required_inputs: list[str]
    label_requirement: str
    limitations: list[str]


class UseCaseCatalog(PlanModel):
    schema_version: Literal["1.0"] = "1.0"
    use_cases: list[UseCase] = Field(min_length=1, max_length=30)


def use_cases() -> dict:
    catalog = UseCaseCatalog.model_validate_json(USE_CASES_PATH.read_text())
    if len({item.id for item in catalog.use_cases}) != len(catalog.use_cases):
        raise ValueError("Use-case identifiers must be unique.")
    return catalog.model_dump(mode="json")


def _compatible_datasets(task_id: str, data_source: str) -> list[dict]:
    scenarios = [registry.get_scenario(sid) for sid in registry.scenario_ids()]
    result = []
    for did in registry.dataset_ids():
        dataset = registry.get_dataset(did)
        if task_id not in dataset["task_ids"]:
            continue
        if data_source == "own" and dataset["origin"] != "real_imported":
            continue
        if data_source == "example" and dataset["origin"] != "real_acquired":
            continue
        if data_source == "synthetic" and dataset["origin"] != "synthetic_constructed":
            continue
        bindings = [item for item in scenarios if item["dataset_id"] == did and item["task_id"] == task_id]
        bindings.sort(key=lambda item: item["id"] != did)
        result.append({"id": did, "title": dataset["title"], "origin": dataset["origin"],
                       "scenario_id": bindings[0]["id"] if bindings else None})
    return result


def _annotation_summary(payload: dict, evaluation: dict, use_case: dict) -> dict:
    metadata = evaluation.get("metadata", {})
    result = {"count": 0, "available": False, "label_policy": "No verified task annotations are available.",
              "split_policy": metadata.get("split_policy", metadata.get("heldout_policy", "Declare disjoint development and evaluation cases before selection."))}
    if use_case["operation"] == "compare":
        result.update(available=True, label_policy="Declared transformations and executable relationship witnesses; no external relevance labels are inferred.",
                      split_policy="Freeze the input table before applying each declared transformation.")
        return result
    if evaluation.get("available") is False:
        return result
    rows = {str(row["id"]): row for table in payload.get("tables", []) for row in table.get("rows", [])}
    if use_case["task_id"] == "record-retrieval":
        pairs = [pair for pair in evaluation.get("pairs", []) if pair.get("label") in (0, 1)
                 and str(pair.get("left_id")) in rows and str(pair.get("right_id")) in rows]
        positives = [pair for pair in pairs if pair["label"] == 1]
        result.update(count=len(pairs), available=bool(positives),
                      label_policy=metadata.get("label_policy", "Judged record pairs; unannotated pairs remain unknown. Retrieval quality is scoped to known positives."),
                      labels_complete=metadata.get("labels_complete") is True)
    elif use_case["task_id"] == "regression":
        targets = evaluation.get("targets", {})
        observed = [value for key, value in targets.items() if str(key) in rows and isinstance(value, (int, float))
                    and not isinstance(value, bool) and math.isfinite(value)]
        result.update(count=len(observed), available=bool(observed),
                      label_policy=metadata.get("label_policy", "Observed targets are separate from features. Edited records have unknown truth."),
                      split_policy=evaluation.get("split", {}).get("scope", result["split_policy"]))
    else:
        tables = {str(table["id"]): table for table in payload.get("tables", [])}
        required = {"table": "table_ids", "column": "column_ids", "cell": "value_targets", "workflow": "table_ids"}[use_case["level"]]
        queries = [query for query in evaluation.get("queries", []) if query.get(required)
                   and any(str(tid) in tables for tid in query.get("table_ids", []))]
        result.update(count=len(queries), available=bool(queries),
                      label_policy=metadata.get("label_policy", "Only annotated questions and stages can be scored; annotation coverage must be reported."))
    return result


def _recipe_candidates(recipes: list[dict], task: dict, body: PlanRequest) -> list[dict]:
    result = []
    for recipe in recipes:
        if task["operation"] not in recipe.get("operations", []) or task["level"] not in recipe.get("levels", []):
            continue
        available = recipe.get("available") is True
        reason = recipe.get("reason")
        device = str(recipe.get("metadata", {}).get("device", "")).lower()
        if body.constraints.hardware == "cpu" and any(token in device for token in ("cuda", "gpu")):
            available, reason = False, "This recipe requires a GPU; the plan currently specifies CPU hardware."
        result.append({"id": recipe["id"], "label": recipe.get("label", recipe["id"]), "kind": recipe.get("kind", "unknown"),
                       "available": available, "reason": reason,
                       "role": "baseline" if recipe["id"] in {"tfidf", "exact", "raw-xgb"} else "candidate"})
    result.sort(key=lambda item: (item["role"] != "baseline", not item["available"], item["id"]))
    return result


def preview_plan(body: PlanRequest, recipes: list[dict] | None = None, *, data_loader=None, evaluation_loader=None) -> dict:
    """Review a proposed plan; capability matches are not measured recommendations."""
    body = PlanRequest.model_validate(body)
    request = body.model_dump(mode="json")
    result = {"schema_version": "1.0", "request": request, "status": "needs_clarification",
              "task": None, "compatible_datasets": [], "dataset": None,
              "recommendation": {"tier": "insufficient", "reason": "Choose the desired outcome before selecting recipes.", "recipes": []},
              "evaluation": {"metrics": [], "can_score": False, "label_policy": "Correctness has not been established.",
                             "split_policy": "Declare separate development and evaluation cases.", "evidence_scope": "none", "annotation_count": 0},
              "assumptions": [], "missing_evidence": [], "questions": [], "run_request": None}
    use_case = next((item for item in use_cases()["use_cases"] if item["id"] == body.goal.intent_id), None)
    if use_case is None:
        result["questions"].append("What outcome do you need: find tables, find fields, retrieve records, check relationships, predict a number, or discover enrichment columns?")
        return _finish(result)
    if use_case["support"] != "interactive":
        result["task"] = {"id": use_case["task_id"], "title": use_case["title"], "family": None,
                          "operation": use_case["operation"], "level": use_case["level"], "support": use_case["support"]}
        result.update(status="unsupported")
        result["missing_evidence"].append("This use case has upstream benchmark support but no interactive Studio task contract yet.")
        result["assumptions"].extend(use_case["limitations"])
        return _finish(result)
    descriptor = registry.get_task(use_case["task_id"])
    task = {"id": descriptor["id"], "title": descriptor["title"], "family": descriptor["family"],
            "operation": use_case["operation"], "level": use_case["level"], "support": descriptor["support"]}
    result["task"] = task
    if task["family"] == "record_retrieval":
        result["assumptions"].append("The initial record retrieval uses only candidates from the other source. You can explicitly change the candidate scope in the workspace.")
    result["compatible_datasets"] = _compatible_datasets(task["id"], body.inputs.data_source)
    result["assumptions"].extend(use_case["limitations"])
    if body.constraints.budget_ms is not None:
        result["assumptions"].append("The latency budget is a requested constraint; no candidate is claimed to meet it without compatible local measurements.")
    if body.constraints.offline:
        result["assumptions"].append("Offline execution requires locally prepared data, model files, and fitted artifacts; this plan downloads nothing.")
    if body.inputs.language:
        result["assumptions"].append(f"Declared language/domain context: {body.inputs.language}. Capability matching does not validate model quality in that setting.")
    if body.goal.intent_id == "match-records" and body.goal.record_relation == "unsure":
        result["questions"].append("Do corresponding records mean the same entity, generally similar items, or substitutes?")
    relation_mismatch = body.goal.intent_id == "match-records" and body.goal.record_relation in {"similar", "substitute"}
    if relation_mismatch:
        result["missing_evidence"].append("Identity annotations do not judge this similarity or substitution goal. Define and collect appropriate relevance judgments before claiming benchmark quality.")
    selected = next((item for item in result["compatible_datasets"] if item["id"] == body.inputs.dataset_id), None)
    if body.inputs.dataset_id and selected is None:
        result["questions"].append("The selected dataset is not compatible with this task and data-source choice. Select a compatible dataset.")
    if selected is None and body.inputs.dataset_id is None and body.inputs.data_source == "example":
        selected = next(iter(result["compatible_datasets"]), None)
        if selected:
            result["assumptions"].append(f"Using the prepared example '{selected['title']}'. Its evidence does not establish suitability for your own data.")
    candidates = _recipe_candidates((recipes(selected["id"] if selected else None) if callable(recipes) else recipes) or [], task, body)
    result["recommendation"] = {
        "tier": "starter" if candidates else "insufficient",
        "reason": "These recipes match the task's capabilities. They are starting comparisons, not a measured winner for this use case.",
        "recipes": candidates,
    }
    payload, evaluation = None, {}
    if selected and body.inputs.data_source != "none":
        result["dataset"] = dict(selected, data_status="unavailable", counts={"tables": 0, "records": 0})
        sid = selected["scenario_id"] or selected["id"]
        loader = data_loader or data.load_scenario
        try:
            if selected["scenario_id"] is None and data_loader is None:
                from studio_data.store import load_scenario
                loader = load_scenario
            payload = loader(sid)
            result["dataset"].update(data_status="ready", counts={"tables": len(payload["tables"]),
                "records": sum(len(table["rows"]) for table in payload["tables"])})
            if selected["origin"] == "synthetic_constructed":
                result["dataset"].update(label_origin=payload.get("metadata", {}).get("label_origin"),
                                          generation=payload.get("metadata", {}).get("generation"))
                result["assumptions"].append("This is a constructed synthetic setting. Its identity oracle and measured quality do not establish suitability for real data or a different relevance definition.")
            evaluation = (evaluation_loader or data.load_evaluation)(sid) or {}
        except (data.DataUnavailable, OSError, KeyError, ValueError):
            if payload is None:
                result["missing_evidence"].append("The selected dataset is not prepared or could not be verified.")
            else:
                result["missing_evidence"].append("Evaluation annotations are unavailable or could not be verified.")
    else:
        result["missing_evidence"].append("Bind compatible prepared data, import your data, or select an example before running this task.")
    if body.inputs.data_source == "none":
        result["assumptions"].append("This is a task proposal only. No data or benchmark evidence is inferred from the description.")
    if task["family"] == "record_retrieval" and body.inputs.data_source == "own" and payload is None and body.inputs.source_count < 2:
        result["questions"].append("The current import task needs two record sources. Confirm the second source or choose a different task.")
    if task["family"] == "regression":
        metadata = (payload or {}).get("metadata", {})
        target = metadata.get("target_column", metadata.get("target"))
        if isinstance(target, dict):
            target = target.get("name")
        if body.inputs.target_column and target and body.inputs.target_column != target:
            result["questions"].append(f"This dataset's prepared target is '{target}'. Select that target or prepare a different dataset package.")
        elif not target and not body.inputs.target_column:
            result["missing_evidence"].append("Declare the numeric target and exclude it from all input features.")
    annotations = _annotation_summary(payload, evaluation, use_case) if payload else {"available": False, "count": 0,
        "label_policy": use_case["label_requirement"], "split_policy": "Create disjoint training/development/evaluation partitions appropriate to the task."}
    oracle = task["operation"] == "compare"
    user_unlabeled = body.truth.labels in {"none", "unknown"} and not oracle
    can_score = bool(payload and annotations["available"] and not user_unlabeled and not relation_mismatch and not result["questions"])
    metrics = descriptor["metrics"]
    if oracle:
        metrics = [
            {"id": "relation-equality", "title": "Exact relationship equality", "direction": "higher", "unit": None,
             "requirement": "Typed row-multiset comparison under the declared transformation."},
            {"id": "triplet-margin", "title": "Representation triplet margin", "direction": "higher", "unit": None,
             "requirement": "Within-recipe comparison of a declared benign reorder and relationship-changing shuffle."},
        ]
    result["evaluation"] = {"metrics": metrics, "can_score": can_score,
        "label_policy": annotations["label_policy"], "split_policy": annotations["split_policy"],
        "evidence_scope": "synthetic_constructed" if selected and selected["origin"] == "synthetic_constructed" else "example" if selected and selected["origin"] == "real_acquired" else "bound_dataset" if selected else "none",
        "annotation_count": annotations["count"]}
    if user_unlabeled:
        result["missing_evidence"].append("This plan has no reviewed task labels. Explore results or collect judgments; quality scoring and measured recipe selection are withheld.")
    elif payload and not annotations["available"] and not oracle:
        result["missing_evidence"].append("The declared labels are not backed by usable annotations for this task in the bound dataset.")
    if body.truth.labels == "complete" and annotations.get("labels_complete") is False:
        result["missing_evidence"].append("The dataset's record judgments are partial. Unannotated pairs remain unknown despite the plan's complete-label declaration.")
    if not any(item["available"] for item in candidates):
        result["missing_evidence"].append("No compatible recipe is currently ready. Prepare a supported baseline or model before execution.")
        result["recommendation"]["tier"] = "insufficient"
    result["status"] = "needs_clarification" if result["questions"] else "needs_data" if payload is None else "ready" if can_score else "exploration"
    if not can_score:
        result["recommendation"]["tier"] = "insufficient"
        result["recommendation"]["reason"] = "Task-compatible recipes can support exploration; there is insufficient evidence to choose a measured winner."
    if payload and selected["scenario_id"] and not result["questions"] and any(item["available"] for item in candidates):
        defaults = data.detail(selected["scenario_id"], payload)["default_request"]
        chosen = [item["id"] for item in candidates if item["available"]]
        # Keep the first comparison small while retaining a baseline when available.
        defaults.update(operation=task["operation"], level=task["level"], recipe_ids=chosen[:3], policy="fixed",
                        evaluation_mode="annotated" if can_score else "exploration")
        if body.constraints.budget_ms is not None:
            defaults["budget_ms"] = body.constraints.budget_ms
        if task["family"] == "record_retrieval":
            defaults["candidate_scope"] = "cross_source"
        if task["level"] == "workflow":
            defaults["table_id"] = None
        result["run_request"] = RunRequest(**defaults).model_dump(mode="json")
    return _finish(result)


def _finish(result: dict) -> dict:
    material = {key: value for key, value in result.items() if key != "id"}
    result["id"] = "plan-" + hashlib.sha256(json.dumps(material, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()).hexdigest()[:24]
    return result


def _draft_path(draft_id: str) -> Path:
    if re.fullmatch(IDENTIFIER_PATTERN, draft_id) is None:
        raise ValueError("Invalid draft identifier.")
    return child_path(PLANS_ROOT, f"{draft_id}.json")


def get_draft(draft_id: str) -> dict:
    path = _draft_path(draft_id)
    if not path.is_file():
        raise KeyError(draft_id)
    if path.stat().st_size > 128_000:
        raise ValueError("Saved draft exceeds the supported size.")
    return Draft.model_validate_json(path.read_text()).model_dump(mode="json")


def list_drafts() -> dict:
    with _DRAFT_LOCK:
        items = [get_draft(path.stem) for path in PLANS_ROOT.glob("*.json")]
    items.sort(key=lambda item: item["updated_at"], reverse=True)
    return {"schema_version": "1.0", "drafts": items}


def save_draft(body: DraftRequest) -> dict:
    body = DraftRequest.model_validate(body)
    draft_id = body.id or "draft-" + uuid.uuid4().hex
    with _DRAFT_LOCK:
        path = _draft_path(draft_id)
        now = datetime.now(timezone.utc).isoformat()
        created_at = get_draft(draft_id)["created_at"] if path.exists() else now
        if not path.exists() and len(list(PLANS_ROOT.glob("*.json"))) >= MAX_DRAFTS:
            raise ValueError("The local draft limit has been reached. Remove an unused draft first.")
        draft = Draft(id=draft_id, title=body.title, plan=body.plan, created_at=created_at, updated_at=now)
        content = draft.model_dump_json(indent=2) + "\n"
        if len(content.encode()) > 128_000:
            raise ValueError("Draft exceeds the supported size.")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".draft-", suffix=".pending", dir=path.parent)
        pending = Path(temporary)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(content)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return draft.model_dump(mode="json")


def delete_draft(draft_id: str) -> dict:
    with _DRAFT_LOCK:
        path = _draft_path(draft_id)
        if not path.is_file():
            raise KeyError(draft_id)
        path.unlink()
    return {"deleted": True, "id": draft_id}


def create_scenario(body: ScenarioFromPlan, recipes: list[dict] | None = None, *, data_loader=None, evaluation_loader=None) -> dict:
    body = ScenarioFromPlan.model_validate(body)
    plan = preview_plan(body.plan, recipes, data_loader=data_loader, evaluation_loader=evaluation_loader)
    if plan["task"] is None or plan["task"]["support"] != "interactive" or plan["dataset"] is None or plan["questions"]:
        raise ValueError("Review a resolved, compatible existing task and dataset before creating a scenario.")
    task, dataset = plan["task"], plan["dataset"]
    defaults = {"operation": task["operation"], "level": task["level"],
                "evaluation_mode": "annotated" if plan["evaluation"]["can_score"] else "exploration"}
    if task["family"] == "record_retrieval" and body.plan.goal.record_relation == "same_entity":
        defaults["candidate_scope"] = "cross_source"
    if body.plan.constraints.budget_ms is not None:
        defaults["budget_ms"] = body.plan.constraints.budget_ms
    source = registry.get_scenario(dataset["scenario_id"]) if dataset["scenario_id"] else None
    scenario = {"id": body.id, "title": body.title, "subtitle": "Custom use case",
                "description": body.description or body.plan.goal.description,
                "question": body.plan.truth.definition or body.plan.goal.description,
                "dataset_id": dataset["id"], "task_id": task["id"],
                "primer_url": source["primer_url"] if source else None,
                "default_request": defaults,
                "guide": [{"title": "Review", "body": plan["evaluation"]["label_policy"]},
                          {"title": "Compare", "body": plan["recommendation"]["reason"]},
                          {"title": "Inspect", "body": "Inspect inputs, coverage, failures, and cost before choosing a recipe."}]}
    registry.register_scenario(scenario)
    return {"scenario": registry.get_scenario(body.id), "plan": plan}
