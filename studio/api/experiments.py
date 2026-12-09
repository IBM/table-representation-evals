"""Bounded comparison jobs with fixed cases and explicit incomplete evidence."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import logging
import os
import re
import statistics
import threading
import time
from typing import Literal
import uuid

from pydantic import Field, model_validator

from api import data, retrieval
from api.engine import Engine, capabilities, evaluation_for_request, now
from api.evaluate import required_levels, select_queries
from api.models import RunRequest
from studio_data.contracts import Contract, ExperimentSpec, EvaluationReport, IDENTIFIER_PATTERN
from studio_data import registry


LOGGER = logging.getLogger(__name__)
TERMINAL = {"completed", "failed", "unavailable", "unsupported", "cancelled", "timeout"}


class Variant(Contract):
    id: str = Field(default="baseline", pattern=IDENTIFIER_PATTERN)
    scenario_id: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    serialization: Literal["headers", "values"] = "headers"
    candidate_scope: Literal["all", "cross_source"] = "all"
    k: int = Field(default=5, ge=1, le=50)
    transformation: Literal["none", "rows", "columns", "shuffle"] = "none"
    column_id: str | None = Field(default=None, max_length=256)


class BatchRequest(Contract):
    scenario_id: str = Field(pattern=IDENTIFIER_PATTERN)
    operation: Literal["search", "compare", "predict"] = "search"
    level: Literal["table", "column", "cell", "row", "workflow"] = "row"
    recipe_ids: list[str] = Field(min_length=1, max_length=6)
    split: Literal["development", "evaluation", "exploration"] = "evaluation"
    evaluation_mode: Literal["annotated", "exploration"] = "annotated"
    limit: int = Field(default=8, ge=1, le=32)
    variants: list[Variant] = Field(default_factory=lambda: [Variant()], min_length=1, max_length=4)
    seed: int = Field(default=19, ge=0, le=4294967295)
    objective: str = Field(default="Compare quality and observed cost on this fixed suite.", max_length=2000)
    cell_timeout_seconds: int = Field(default=120, ge=1, le=600)
    robustness: bool = False
    fixed_case_ids: list[str] | None = Field(default=None, min_length=1, max_length=32)

    @model_validator(mode="after")
    def bounded_matrix(self):
        if self.evaluation_mode == "exploration" and self.split != "exploration" and self.operation != "compare":
            raise ValueError("An exploration plan cannot use a scored split. Review the goal and applicable labels before requesting annotated comparisons.")
        if len(set(self.recipe_ids)) != len(self.recipe_ids) or any(not re.fullmatch(IDENTIFIER_PATTERN, rid) for rid in self.recipe_ids):
            raise ValueError("Choose unique, valid recipe identifiers.")
        if len({v.id for v in self.variants}) != len(self.variants):
            raise ValueError("Variant identifiers must be unique.")
        if self.limit * len(self.recipe_ids) * len(self.variants) > 128:
            raise ValueError("A comparison is limited to 128 planned cells. Reduce cases, recipes, or variants.")
        if self.operation == "predict" and self.split == "development":
            raise ValueError("Prediction suites expose held-out evaluation rows. Development inference is not supported.")
        if self.operation != "compare" and any(v.transformation != "none" or v.column_id for v in self.variants):
            raise ValueError("Structural transformations require the compare operation.")
        if self.fixed_case_ids is not None and (len(set(self.fixed_case_ids)) != len(self.fixed_case_ids)
                or len(self.fixed_case_ids) > self.limit or any(not key or len(key) > 256 for key in self.fixed_case_ids)):
            raise ValueError("Fixed case IDs must be unique, bounded, and fit the reviewed case limit.")
        if not self.robustness and (self.fixed_case_ids is not None or any(v.scenario_id for v in self.variants)):
            raise ValueError("Dataset variants and fixed case IDs require a controlled robustness comparison.")
        if self.robustness and (self.operation != "search" or self.level != "row" or self.split == "exploration"):
            raise ValueError("Controlled robustness uses record retrieval on a declared development or evaluation split.")
        return self


def _slices(query: dict, payload: dict) -> list[str]:
    row = next((r for t in payload["tables"] for r in t["rows"] if str(r["id"]) == query.get("record_id")), None)
    values = list(row.get("values", {}).values()) if row else [query.get("query", "")]
    missing = any(v is None or str(v).strip() == "" for v in values)
    length = sum(len(str(v)) for v in values if v is not None)
    source = row.get("source") if row else None
    if isinstance(source, dict):
        source = source.get("side")
    return ["missing_fields" if missing else "complete_fields", "long_input" if length > 256 else "short_input"] + ([f"source:{source}"] if source else [])


def _request(body: BatchRequest, case: dict, variant: Variant, recipe: str, protocol: dict | None = None) -> RunRequest:
    split = protocol["effective_split"] if protocol else body.split
    return RunRequest(scenario_id=variant.scenario_id or body.scenario_id, operation=body.operation, level=body.level,
                      recipe_ids=[recipe], query=case.get("query", ""), record_id=case.get("record_id"),
                      table_id=None if body.robustness else case.get("table_id"), evaluation_query_id=case.get("evaluation_query_id"),
                      evaluation_mode="exploration" if split == "exploration" else "annotated",
                      evaluation_split=None if split == "exploration" else split,
                      seed=body.seed, **variant.model_dump(exclude={"schema_version", "id", "scenario_id"}))


def _controlled_protocols(body: BatchRequest, engine: Engine, base_payload: dict) -> dict:
    """Bind one-factor generated variants to the same latent cases and protocol."""
    if registry.get_scenario(body.scenario_id)["default_request"].get("evaluation_mode") == "exploration":
        raise ValueError("Controlled robustness requires an identity-compatible scenario; this scenario is configured for exploration.")
    base = base_payload.get("metadata", {}).get("generation", {})
    descriptor = registry.get_dataset(registry.dataset_id(body.scenario_id))
    if (descriptor["origin"] != "synthetic_constructed" or not base.get("family_id")
            or base.get("label_policy") != "preserves" or base.get("candidate_policy") != "same_partition_cross_source"):
        raise ValueError("Choose a validated constructed example with preserved oracle labels as the baseline.")
    if body.variants[0].id != "baseline" or body.variants[0].scenario_id not in (None, body.scenario_id):
        raise ValueError("The first robustness variant must be the selected baseline dataset.")
    reference = body.variants[0]
    protocols = {}
    for variant in body.variants:
        if (variant.candidate_scope != "cross_source" or variant.k != reference.k
                or variant.serialization != reference.serialization or variant.transformation != "none"):
            raise ValueError("Robustness holds candidate scope, cutoff and serialization fixed across variants.")
        sid = variant.scenario_id or body.scenario_id
        dataset = registry.get_dataset(registry.dataset_id(sid))
        payload = engine.data_loader(sid)
        generated = payload.get("metadata", {}).get("generation", {})
        if (dataset["origin"] != "synthetic_constructed" or generated.get("family_id") != base["family_id"]
                or generated.get("candidate_policy") != base["candidate_policy"]
                or generated.get("oracle_id") != base.get("oracle_id")
                or generated.get("base_case_ids") != base.get("base_case_ids")
                or generated.get("unmatched_case_ids") != base.get("unmatched_case_ids")):
            raise ValueError("Every robustness variant must retain the baseline's generated family, cases, splits and oracle contract.")
        changed = {key: {"before": value, "after": generated.get("spec", {}).get(key)}
                   for key, value in base["spec"].items()
                   if key != "title" and generated.get("spec", {}).get(key) != value}
        if set(generated.get("spec", {})) != set(base["spec"]):
            raise ValueError("Generated variant specifications must use the same schema.")
        controls = {"missing_brand_rate", "format_variation", "typo_rate", "label_policy"}
        if variant.id == "baseline" and changed or variant.id != "baseline" and (len(changed) != 1 or not set(changed) <= controls):
            raise ValueError("Each controlled variant must change exactly one supported generation control.")
        policy = generated.get("label_policy")
        if policy not in {"preserves", "invalidates"}:
            raise ValueError("Generated variants require an explicit supported label policy.")
        if policy == "preserves" and registry.get_scenario(sid)["default_request"].get("evaluation_mode") == "exploration":
            raise ValueError("A label-preserving robustness variant cannot score a scenario configured for exploration.")
        split = "exploration" if policy == "invalidates" else body.split
        evaluation = {} if split == "exploration" else engine.evaluation_loader(sid)
        available = {r["id"]: r for r in capabilities(dataset["id"])}
        recipes = []
        for rid in body.recipe_ids:
            spec = available.get(rid, {})
            eligible = body.operation in spec.get("operations", []) and body.level in spec.get("levels", [])
            recipes.append({"id": rid, "status": "unsupported" if not eligible else "available" if spec.get("available") else "unavailable", "reason": spec.get("reason")})
        identity = {"execution": registry.execution_identity(sid),
                    "data_hash": retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})}),
                    "evaluation_hash": retrieval.digest(evaluation), "source": engine._code, "benchmark": engine._benchmark,
                    "recipe_identity": engine._identities([r["id"] for r in recipes if r["status"] == "available"], body.operation, dataset["id"])}
        protocols[variant.id] = {"scenario_id": sid, "dataset_id": dataset["id"], "origin": dataset["origin"],
                                 "effective_split": split, "label_policy": policy, "intervention": changed,
                                 "family_id": base["family_id"], "identity": identity, "recipes": recipes}
    return protocols


def preview(body: BatchRequest, engine: Engine) -> dict:
    engine._assert_runtime_unchanged()
    task, dataset = registry.task_for_scenario(body.scenario_id), registry.get_dataset(registry.dataset_id(body.scenario_id))
    registry.validate_request({"scenario_id": body.scenario_id, "operation": body.operation, "level": body.level, "transformation": "none"})
    if (body.operation != "compare" and body.split != "exploration"
            and registry.get_scenario(body.scenario_id)["default_request"].get("evaluation_mode") == "exploration"):
        raise ValueError("This scenario is configured for exploration. Review its goal and applicable labels in the planner before creating a scored comparison.")
    payload = engine.data_loader(body.scenario_id)
    evaluation = {} if body.split == "exploration" else engine.evaluation_loader(body.scenario_id)
    protocols = _controlled_protocols(body, engine, payload) if body.robustness else {}
    if body.robustness:
        part = "valid" if body.split == "development" else "test"
        generated = payload["metadata"]["generation"]
        eligible = generated["base_case_ids"][part]
        selected = body.fixed_case_ids or sorted(eligible)[:body.limit]
        if any(key not in eligible for key in selected):
            raise ValueError("Every fixed robustness case must belong to the selected baseline partition.")
        for protocol in protocols.values():
            variant_payload = engine.data_loader(protocol["scenario_id"])
            visible = {row["id"] for table in variant_payload["tables"] for row in table["rows"]}
            if any(key not in visible for key in selected):
                raise ValueError("A controlled variant is missing a selected baseline record.")
        unmatched = set(generated["unmatched_case_ids"][part])
        queries = [{"id": key, "record_id": key, "query": "", "oracle_match_available": key not in unmatched} for key in selected]
    elif body.operation == "compare":
        queries = [{"id": str(t["id"]), "table_id": str(t["id"])} for t in sorted(payload["tables"], key=lambda t: str(t["id"]))[:body.limit]]
    elif body.operation == "predict" or body.split == "exploration" and task["family"] == "record_retrieval":
        rows = [(t, r) for t in payload["tables"] for r in t["rows"]]
        if task["family"] == "record_retrieval":
            rows = [(t, r) for t, r in rows if (r.get("source", {}).get("side") if isinstance(r.get("source"), dict) else r.get("source")) == "A"]
        queries = [{"id": str(r["id"]), "record_id": str(r["id"]), "table_id": t["id"]} for t, r in sorted(rows, key=lambda pair: str(pair[1]["id"]))[:body.limit]]
    elif body.split == "exploration":
        queries = [{"id": str(q["id"]), "query": q.get("query", "")} for q in payload.get("examples", []) if q.get("query")][:body.limit]
    else:
        queries, _ = select_queries(body.scenario_id, evaluation, body.split, body.level, body.limit)
        if task["family"] == "analytics":
            queries = [dict(q, evaluation_query_id=str(q["id"])) for q in queries]
    if not queries:
        raise ValueError("No eligible cases are available for this split. Import judgments or choose exploration with prepared examples.")
    cases = [dict(q, slices=_slices(q, payload)) for q in queries]
    available = {r["id"]: r for r in capabilities(dataset["id"])}
    recipes = []
    for rid in body.recipe_ids:
        spec = available.get(rid, {})
        eligible = body.operation in spec.get("operations", []) and body.level in spec.get("levels", [])
        status = "unsupported" if not eligible else "available" if spec.get("available") else "unavailable"
        recipes.append({"id": rid, "status": status, "reason": spec.get("reason")})
    for variant in body.variants:
        variant_payload = engine.data_loader(protocols[variant.id]["scenario_id"]) if protocols else payload
        engine._normalize(_request(body, cases[0], variant, body.recipe_ids[0], protocols.get(variant.id)), variant_payload)
    identity = {"execution": registry.execution_identity(body.scenario_id),
                "data_hash": retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})}),
                "evaluation_hash": retrieval.digest(evaluation), "source": engine._code, "benchmark": engine._benchmark,
                "recipe_identity": engine._identities([r["id"] for r in recipes if r["status"] == "available"], body.operation, dataset["id"])}
    if protocols:
        identity["variants"] = {key: value["identity"] for key, value in protocols.items()}
    matrix = len(cases) * len(body.variants) * len(body.recipe_ids)
    experiment = ExperimentSpec(id="preview", task_id=task["id"], dataset_id=dataset["id"], scenario_id=body.scenario_id,
                                task_version=task["version"], dataset_version=dataset["version"], recipe_ids=body.recipe_ids,
                                split=body.split, protocol="Fixed cases shared across every recipe and variant; source split retained.",
                                candidate_scope="Declared separately for each variant.", constraints={"max_cells": 128, "timeout_seconds": body.cell_timeout_seconds},
                                seeds=[body.seed], dependency_identity=identity)
    result = {"schema_version": "1.0", "request": body.model_dump(), "experiment": experiment.model_dump(), "cases": cases,
              "origin": dataset.get("origin"), "label_origin": payload.get("metadata", {}).get("label_origin"),
              "generation": payload.get("metadata", {}).get("generation"),
              "recipes": recipes, "matrix_size": matrix, "requested_cases": body.limit, "selected_cases": len(cases),
              "estimated_seconds": None, "cost_note": "Runtime is unknown until measured. The first query may build an index or load a model. One cell runs at a time.",
              "deadline_semantics": "The cell deadline requests cooperative cancellation. An in-flight bounded worker call must finish before the next cell starts; this is not a hard wall-time bound.",
              "label_protocol": evaluation.get("metadata", {}),
              "selection_rule": "Stable IDs in the declared split, excluding guided record queries for scored retrieval. No model outcomes select cases.",
              "limitations": ["A bounded workload is not a full benchmark rerun.", "Sparse judgments leave unannotated pairs unknown.",
                              "Independent sampling units are not established; no confidence interval is inferred.",
                              "Variants with changed candidate scope or representation are separate protocols."]}
    if protocols:
        result.update(variant_protocols=protocols, origin="synthetic_constructed",
                      independent_unit="Pairing unit: latent entity. Statistical independence is not established: near-match groups share attributes and variants reuse entities within one seed/template.")
        result["selection_rule"] = "Fixed baseline source-A IDs in the declared latent partition, including unmatched cases; no model outcomes select cases."
        result["limitations"] = ["Constructed synthetic results apply only to this declared generator and intervention.",
                                  "Matched-case quality excludes deliberate unmatched queries; nearest-neighbor output is not a no-match decision.",
                                  "Label-invalidating variants are exploratory and have no quality score or quality delta.",
                                  "Repeated variants share latent entities; no confidence interval or real-data recommendation is inferred."]
    result["preview_id"] = retrieval.digest(result)
    return result


def _measurement(run: dict, case: dict, body: BatchRequest) -> dict:
    results = [r for r in run.get("results", []) if r.get("status") == "completed"]
    if not results:
        return {"status": "failed", "reason": "No recipe result completed.", "quality": None}
    quality, metric, direction = None, None, "higher"
    if body.operation == "compare":
        passed = results[0].get("triplet_pass")
        quality, metric = float(passed) if passed is not None else None, "strict_triplet_pass"
    elif body.split != "exploration" and body.operation == "predict":
        quality, metric, direction = results[0].get("absolute_error"), "absolute_error", "lower"
    elif body.split != "exploration":
        required = required_levels(case, body.level)
        judged = {r["level"]: r["metrics"] for r in results if r.get("metrics")}
        workflow_complete = body.level != "workflow" or {r.get("level") for r in results} == {"table", "column", "cell"}
        if required.issubset(judged) and workflow_complete:
            if body.level == "workflow":
                quality = float(all(judged[level]["recall_at_k"].get(str(run["request"]["k"]), judged[level]["recall_at_k"].get(run["request"]["k"], 0)) == 1 for level in required))
                metric = "annotated_subset_recovery"
            else:
                quality, metric = judged[body.level].get("map"), f"MAP@{run['request']['k']}"
    phases = [r.get("metadata", {}).get("phases_ms", {}) for r in results]
    query_ms = sum(p.get("query_encode", 0) + p.get("search", 0) for p in phases) if any(phases) else None
    return {"status": "completed", "quality": quality, "metric": metric, "direction": direction,
            "unit": results[0].get("unit") if body.operation == "predict" else None,
            "query_ms": query_ms, "index_lookup_or_build_ms": sum(p.get("index_lookup_or_build", 0) for p in phases) if any(phases) else None,
            "total_ms": run.get("timings", {}).get("total_ms"), "execution": run.get("execution"),
            "ranked_ids": [r["id"] for r in results[0].get("ranked_items", [])],
            "stage_coverage": {"required": sorted(required_levels(case, body.level)), "judged": [r.get("level") for r in results if r.get("metrics")]}
            if body.operation == "search" else None}


def summarize(job: dict) -> dict:
    cells, aggregates, paired, slices = job["cases"], [], [], []
    groups = {}
    for cell in cells:
        groups.setdefault((cell["variant_id"], cell["recipe_id"]), []).append(cell)
    for (variant, recipe), group in groups.items():
        scored = [c for c in group if c.get("quality") is not None and c["status"] == "completed"]
        costs = [c["query_ms"] for c in group if c["status"] == "completed" and c.get("query_ms") is not None]
        metrics = {c["metric"] for c in scored}
        aggregate = {"variant_id": variant, "recipe_id": recipe, "planned": len(group), "status_counts": dict(Counter(c["status"] for c in group)),
                     "scored": len(scored), "quality_completed": statistics.mean(c["quality"] for c in scored) if scored else None,
                     "metric": next(iter(metrics)) if len(metrics) == 1 else None, "direction": scored[0].get("direction") if scored else None,
                     "unit": scored[0].get("unit") if scored else None,
                     "comparable_complete": len(scored) == len(group) and len(metrics) == 1,
                     "first_query_ms": costs[0] if costs else None,
                     "subsequent_query_median_ms": statistics.median(costs[1:]) if len(costs) > 1 else None,
                     "index_lookup_or_build_ms": sum(c.get("index_lookup_or_build_ms") or 0 for c in group),
                     "total_ms": sum(c.get("total_ms") or 0 for c in group),
                     "denominator": "Quality mean uses scored completed cases; every planned status is retained. No failed error is imputed as zero."}
        aggregates.append(aggregate)
        for name in sorted({s for c in group for s in c["slices"]}):
            members = [c for c in group if name in c["slices"]]
            judged = [c["quality"] for c in members if c.get("quality") is not None and c["status"] == "completed"]
            slices.append({"variant_id": variant, "recipe_id": recipe, "slice": name, "planned": len(members), "scored": len(judged),
                           "quality_completed": statistics.mean(judged) if judged else None})
    for variant in {key[0] for key in groups}:
        for a, b in itertools.combinations([key[1] for key in groups if key[0] == variant], 2):
            left, right = ({c["case_id"]: c for c in groups[(variant, rid)]} for rid in (a, b))
            common = [key for key in left.keys() & right.keys() if left[key].get("quality") is not None and right[key].get("quality") is not None
                      and left[key]["status"] == right[key]["status"] == "completed" and left[key]["metric"] == right[key]["metric"]]
            deltas = [(left[k]["quality"] - right[k]["quality"]) * (-1 if left[k].get("direction") == "lower" else 1) for k in common]
            paired.append({"variant_id": variant, "left_recipe": a, "right_recipe": b, "planned": len(left), "paired": len(common),
                           "excluded": len(left) - len(common), "left_wins": sum(v > 1e-12 for v in deltas), "right_wins": sum(v < -1e-12 for v in deltas),
                           "ties": sum(abs(v) <= 1e-12 for v in deltas), "mean_advantage": statistics.mean(deltas) if deltas else None,
                           "case_ids": sorted(common), "ranking_disagreements": [k for k in common if left[k].get("ranked_ids") != right[k].get("ranked_ids")],
                           "confidence_interval": None, "uncertainty_reason": "Independent sampling units have not been established; paired counts are descriptive."})
    decisions = []
    for variant in sorted({a["variant_id"] for a in aggregates}):
        candidates = [a for a in aggregates if a["variant_id"] == variant]
        complete = all(a["comparable_complete"] for a in candidates) and job["status"] == "completed"
        best = []
        if complete:
            optimum = (min if candidates[0]["direction"] == "lower" else max)(a["quality_completed"] for a in candidates)
            best = [a["recipe_id"] for a in candidates if abs(a["quality_completed"] - optimum) < 1e-12]
        decisions.append({"variant_id": variant, "status": "observed_tradeoff" if complete else "unresolved", "best_observed_recipe_ids": best,
                          "reason": "Best observed quality on this fixed suite; inspect cost and ties. No transfer to other workloads is established." if complete
                          else "Incomplete or unscored cells prevent a complete comparison. Inspect failures, add judgments, or finish the suite."})
    robustness_pairs = []
    if job["request"].get("robustness"):
        protocols = job["plan"]["variant_protocols"]
        for (variant, recipe), group in groups.items():
            if variant == "baseline":
                continue
            left = {c["case_id"]: c for c in groups.get(("baseline", recipe), [])}
            right = {c["case_id"]: c for c in group}
            invalidated = protocols[variant]["label_policy"] == "invalidates"
            common = [] if invalidated else sorted(key for key in left.keys() & right.keys()
                if left[key]["status"] == right[key]["status"] == "completed"
                and left[key].get("quality") is not None and right[key].get("quality") is not None
                and left[key].get("metric") == right[key].get("metric"))
            deltas = [right[key]["quality"] - left[key]["quality"] for key in common]
            robustness_pairs.append({"baseline_variant": "baseline", "variant_id": variant, "recipe_id": recipe,
                                     "intervention": protocols[variant]["intervention"], "label_policy": protocols[variant]["label_policy"],
                                     "planned": len(left), "paired": len(common), "excluded": len(left) - len(common),
                                     "unmatched": sum(not c.get("oracle_match_available", True) for c in group),
                                     "mean_quality_delta": statistics.mean(deltas) if deltas else None,
                                     "improved": sum(v > 1e-12 for v in deltas), "worsened": sum(v < -1e-12 for v in deltas),
                                     "ties": sum(abs(v) <= 1e-12 for v in deltas), "case_ids": common,
                                     "baseline_status_counts": dict(Counter(c["status"] for c in left.values())),
                                     "variant_status_counts": dict(Counter(c["status"] for c in group)),
                                     "independent_unit": job["plan"]["independent_unit"], "confidence_interval": None,
                                     "reason": "Labels invalidated: quality and paired deltas are withheld." if invalidated else
                                               "Variant minus baseline on shared scored cases only; unmatched and non-success cells are excluded explicitly."})
    return {"aggregates": aggregates, "paired": paired, "slices": slices, "robustness_pairs": robustness_pairs,
            "coverage": {"planned": len(cells), "scored": sum(c.get("quality") is not None and c["status"] == "completed" for c in cells),
                         "statuses": dict(Counter(c["status"] for c in cells))},
            "failures": [dict(case_id=c["case_id"], recipe_id=c["recipe_id"], variant_id=c["variant_id"], status=c["status"], reason=c.get("reason"))
                         for c in cells if c["status"] in TERMINAL - {"completed"}],
            "costs": {"protocol": "Actual run wall time and, for retrieval, query encoding/search and index lookup/build. First and subsequent query times are separate; cache state is in each run trace.",
                      "training_ms": None, "peak_memory_bytes": None, "limitations": "Training cost and peak memory are not measured by this runner."},
            "decision": {"objective": job["request"]["objective"], "variants": decisions, "next_experiment": "Validate the promising tradeoff on additional independent cases or the intended deployment data."}}


class ExperimentManager:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.root = engine.artifact_root / "experiments"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.events = {}
        self.active_runs = {}
        self.closed = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="comparisons")
        for path in self.root.glob("*.json"):
            job = json.loads(path.read_text())
            if job["status"] not in {"queued", "running"}:
                continue
            try:
                os.kill(job.get("executor_pid", os.getpid()), 0)
                continue
            except PermissionError:
                continue
            except ProcessLookupError:
                pass
            job["status"] = "failed"
            for cell in job["cases"]:
                if cell["status"] not in TERMINAL:
                    cell.update(status="failed", reason="The process stopped before this cell completed.")
            self._save(job)

    def _save(self, job):
        with self.lock:
            job.update(summarize(job))
            job["updated_at"] = now()
            target = self.root / f"{job['id']}.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(job, ensure_ascii=False, allow_nan=False))
            temporary.replace(target)

    def get(self, identifier):
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise KeyError(identifier)
        with self.lock:
            path = self.root / f"{identifier}.json"
            if not path.is_file():
                raise KeyError(identifier)
            return json.loads(path.read_text())

    def recent(self, limit=20):
        with self.lock:
            jobs = [json.loads(p.read_text()) for p in self.root.glob("*.json")]
        return [{**{k: j[k] for k in ("id", "created_at", "status", "request", "coverage")},
                 "origin": j.get("plan", {}).get("origin"), "label_origin": j.get("plan", {}).get("label_origin"),
                 "generation": j.get("plan", {}).get("generation")}
                for j in sorted(jobs, key=lambda j: j["created_at"], reverse=True)[:limit]]

    def submit(self, body: BatchRequest, expected_preview_id: str | None = None):
        plan = preview(body, self.engine)
        if expected_preview_id and expected_preview_id != plan["preview_id"]:
            raise ValueError("The reviewed comparison changed. Preview the current data and settings again.")
        identifier = uuid.uuid4().hex
        plan["experiment"]["id"] = identifier
        cells = [dict(id=f"{v.id}:{rid}:{index}", case_id=case["id"], recipe_id=rid, variant_id=v.id,
                      status="queued", quality=None, slices=case["slices"], run_id=None,
                      **({"oracle_match_available": case["oracle_match_available"],
                          "label_policy": plan["variant_protocols"][v.id]["label_policy"],
                          "scenario_id": plan["variant_protocols"][v.id]["scenario_id"]} if body.robustness else {}))
                 for v in body.variants for rid in body.recipe_ids for index, case in enumerate(plan["cases"])]
        report = EvaluationReport(id=identifier, experiment=ExperimentSpec(**plan["experiment"]), status="queued", cases=cells,
                                  provenance=plan["experiment"]["dependency_identity"], limitations=plan["limitations"]).model_dump()
        job = dict(report, request=body.model_dump(), plan=plan, created_at=now(), executor_pid=os.getpid())
        with self.lock:
            if self.closed or len(self.events) >= 3:
                raise data.DataUnavailable("The comparison queue is full or shutting down. Finish or cancel a queued comparison.")
            event = self.events[identifier] = threading.Event()
            self._save(job)
            self.executor.submit(self._compute, job, body, event)
        return self.get(identifier)

    def _compute(self, job, body, event):
        try:
            job["status"] = "running"
            self._save(job)
            recipes = {r["id"]: r for r in job["plan"]["recipes"]}
            cases = {c["id"]: c for c in job["plan"]["cases"]}
            variants = {v.id: v for v in body.variants}
            for cell in job["cases"]:
                if event.is_set():
                    cell.update(status="cancelled", reason="Comparison cancelled before this cell completed.")
                    continue
                protocol = job["plan"].get("variant_protocols", {}).get(cell["variant_id"])
                sid = protocol["scenario_id"] if protocol else body.scenario_id
                split = protocol["effective_split"] if protocol else body.split
                identity = protocol["identity"] if protocol else job["provenance"]
                spec = next(r for r in protocol["recipes"] if r["id"] == cell["recipe_id"]) if protocol else recipes[cell["recipe_id"]]
                if spec["status"] != "available":
                    cell.update(status=spec["status"], reason=spec.get("reason") or "Recipe does not support this protocol.")
                    self._save(job)
                    continue
                try:
                    payload = self.engine.data_loader(sid)
                    current_data = retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})})
                    current_evaluation = {} if split == "exploration" else self.engine.evaluation_loader(sid)
                    if current_data != identity["data_hash"] or retrieval.digest(current_evaluation) != identity["evaluation_hash"]:
                        raise ValueError("Prepared data or labels changed after the comparison was reviewed.")
                    if registry.execution_identity(sid) != identity["execution"]:
                        raise ValueError("The task or dataset contract changed after review.")
                    if self.engine._identities([cell["recipe_id"]], body.operation, registry.dataset_id(sid)) != {
                            cell["recipe_id"]: identity["recipe_identity"][cell["recipe_id"]]}:
                        raise ValueError("A selected recipe changed after review.")
                    cell["status"] = "running"
                    self._save(job)
                    request = _request(body, cases[cell["case_id"]], variants[cell["variant_id"]], cell["recipe_id"], protocol)
                    run = self.engine.submit(request, force=True)
                    cell["run_id"] = run["id"]
                    with self.lock:
                        self.active_runs[job["id"]] = run["id"]
                    deadline = time.monotonic() + body.cell_timeout_seconds
                    timed_out = False
                    while run["status"] in {"queued", "running"}:
                        if event.is_set() or time.monotonic() > deadline:
                            timed_out = not event.is_set()
                            self.engine.cancel(run["id"])
                            if cell["status"] != "cancelling":
                                cell.update(status="cancelling", reason="Cancellation requested; waiting for the current bounded worker call to finish.")
                                self._save(job)
                        time.sleep(.05)
                        run = self.engine.store.get(run["id"])
                    cell.update(_measurement(run, cases[cell["case_id"]], body.model_copy(update={"split": split})))
                    if body.robustness and not cell["oracle_match_available"]:
                        cell.update(quality=None, metric=None, unscored_reason="No candidate shares this query's latent identity; no-match classification is not implemented.")
                    effective = ({"available": False, "reason": "Exploration withholds task annotations and quality metrics."}
                                 if split == "exploration" else current_evaluation)
                    expected_evaluation = retrieval.digest(evaluation_for_request(request, effective))
                    observed = run["provenance"]
                    if (observed["data_hash"] != identity["data_hash"] or observed["evaluation_hash"] != expected_evaluation
                            or observed["execution_identity"] != identity["execution"]
                            or observed["recipe_identity"] != {cell["recipe_id"]: identity["recipe_identity"][cell["recipe_id"]]}):
                        cell.update(status="failed", quality=None, reason="This run's inputs or recipe differ from the reviewed comparison.")
                    if timed_out or event.is_set() or run["status"] != "completed":
                        cell.update(status="timeout" if timed_out else "cancelled" if event.is_set() else "failed", quality=None,
                                    reason="The cell exceeded its deadline." if timed_out else "The run did not complete; inspect its trace.")
                    cell["provenance"] = run["provenance"]
                    with self.lock:
                        self.active_runs.pop(job["id"], None)
                except Exception:
                    LOGGER.exception("Comparison cell failed")
                    cell.update(status="failed", quality=None, reason="The cell could not execute. Inspect the server log and verify data, models, and source readiness.")
                self._save(job)
            job["status"] = "cancelled" if event.is_set() else "completed"
        except Exception:
            LOGGER.exception("Comparison failed")
            job["status"] = "failed"
        finally:
            for cell in job["cases"]:
                if cell["status"] not in TERMINAL:
                    cell.update(status="failed", quality=None, reason="The comparison stopped before this cell completed.")
            self._save(job)
            with self.lock:
                self.events.pop(job["id"], None)
                self.active_runs.pop(job["id"], None)

    def cancel(self, identifier):
        with self.lock:
            job = self.get(identifier)
            if identifier in self.events:
                self.events[identifier].set()
                run_id = self.active_runs.get(identifier)
                if run_id:
                    self.engine.cancel(run_id)
            return job

    def close(self, wait=True):
        with self.lock:
            self.closed = True
            for identifier, event in self.events.items():
                event.set()
                if identifier in self.active_runs:
                    self.engine.cancel(self.active_runs[identifier])
        self.executor.shutdown(wait=wait, cancel_futures=False)
