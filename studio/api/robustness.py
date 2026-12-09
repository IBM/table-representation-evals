"""Reviewed one-factor generation sweeps using the normal comparison runner."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import Field, model_validator

from api import retrieval
from api.generation import _call
from api.experiments import BatchRequest, Variant, preview as preview_experiment
from studio_data import registry
from studio_data.contracts import Contract, IDENTIFIER_PATTERN

router = APIRouter(prefix="/api/generation/robustness", tags=["controlled examples"])


class Intervention(Contract):
    control: Literal["missing_brand_rate", "format_variation", "typo_rate", "label_policy"]
    value: float | Literal["invalidates"]

    @model_validator(mode="after")
    def valid_value(self):
        if self.control == "label_policy":
            if self.value != "invalidates":
                raise ValueError("The identity-breaking control must invalidate its labels.")
        elif not isinstance(self.value, (float, int)) or not 0 <= self.value <= (.5 if self.control == "typo_rate" else 1):
            raise ValueError("The controlled perturbation is outside its supported range.")
        return self


class RobustnessRequest(Contract):
    scenario_id: str = Field(pattern=IDENTIFIER_PATTERN)
    recipe_ids: list[str] = Field(min_length=1, max_length=6)
    split: Literal["development", "evaluation"] = "evaluation"
    evaluation_mode: Literal["annotated", "exploration"] = "annotated"
    limit: int = Field(default=8, ge=1, le=32)
    k: int = Field(default=5, ge=1, le=50)
    serialization: Literal["headers", "values"] = "headers"
    variants: list[Intervention] = Field(min_length=1, max_length=3)
    cell_timeout_seconds: int = Field(default=120, ge=1, le=600)

    @model_validator(mode="after")
    def bounds(self):
        if self.evaluation_mode == "exploration":
            raise ValueError("Controlled robustness requires a reviewed identity goal with applicable labels; exploration cannot be scored.")
        if len(set(self.recipe_ids)) != len(self.recipe_ids):
            raise ValueError("Choose unique recipes.")
        if len({item.control for item in self.variants}) != len(self.variants):
            raise ValueError("Choose each one-factor control at most once.")
        if self.limit * len(self.recipe_ids) * (len(self.variants) + 1) > 128:
            raise ValueError("A controlled comparison is limited to 128 planned cells.")
        return self


class StartRobustness(Contract):
    spec: RobustnessRequest
    expected_preview_id: str = Field(min_length=64, max_length=64)


def _batch(body, variants, cases=None):
    return BatchRequest(scenario_id=body.scenario_id, operation="search", level="row",
                        recipe_ids=body.recipe_ids, split=body.split, limit=body.limit,
                        variants=variants, robustness=True, fixed_case_ids=cases,
                        cell_timeout_seconds=body.cell_timeout_seconds,
                        objective="Measure paired sensitivity to a declared one-factor change in constructed data.")


def _variant(identifier, body, scenario_id=None):
    return Variant(id=identifier, scenario_id=scenario_id, candidate_scope="cross_source",
                   serialization=body.serialization, k=body.k)


def preview_robustness(body: RobustnessRequest, engine):
    from studio_data.generation import GenerationSpec, preview_generation

    base = preview_experiment(_batch(body, [_variant("baseline", body)]), engine)
    payload = engine.data_loader(body.scenario_id)
    lineage = payload["metadata"]["generation"]
    spec = GenerationSpec.model_validate(lineage["spec"])
    variants = [{"id": "baseline", "scenario_id": body.scenario_id, "label_policy": "preserves",
                 "intervention": {}, "fingerprint": registry.get_dataset(registry.dataset_id(body.scenario_id))["version"],
                 "counts": payload["metadata"].get("counts", {})}]
    for intervention in body.variants:
        if getattr(spec, intervention.control) == intervention.value:
            raise ValueError("A robustness control must differ from its baseline value.")
        changed = GenerationSpec.model_validate({**spec.model_dump(mode="json"), intervention.control: intervention.value})
        generated = preview_generation(changed)
        variants.append({"id": intervention.control.replace("_", "-"), "scenario_id": generated["dataset_id"],
                         "label_policy": changed.label_policy,
                         "intervention": {intervention.control: {"before": getattr(spec, intervention.control), "after": intervention.value}},
                         "fingerprint": generated["fingerprint"], "counts": generated["counts"],
                         "generation_spec": changed.model_dump(mode="json")})
    result = {"schema_version": "1.0", "request": body.model_dump(mode="json"),
              "cases": base["cases"], "variants": variants,
              "selected_cases": len(base["cases"]), "matrix_size": len(base["cases"]) * len(variants) * len(body.recipe_ids),
              "baseline_preview_id": base["preview_id"], "origin": "synthetic_constructed",
              "independent_unit": base["independent_unit"], "limitations": base["limitations"],
              "cost_note": base["cost_note"], "recipes": base["recipes"]}
    result["preview_id"] = retrieval.digest(result)
    return result


def start_robustness(body: StartRobustness, engine, manager):
    from studio_data.generation import publish_generation

    plan = preview_robustness(body.spec, engine)
    if plan["preview_id"] != body.expected_preview_id:
        raise ValueError("The controlled comparison changed. Review its current preview again.")
    variants = [_variant("baseline", body.spec)]
    for variant in plan["variants"][1:]:
        published = publish_generation(variant["generation_spec"], variant["fingerprint"])
        if published["scenario_id"] != variant["scenario_id"]:
            raise ValueError("Published generation differs from the reviewed identity.")
        variants.append(_variant(variant["id"], body.spec, published["scenario_id"]))
    current = preview_experiment(_batch(body.spec, [_variant("baseline", body.spec)]), engine)
    if current["preview_id"] != plan["baseline_preview_id"]:
        raise ValueError("The baseline changed during publication; preview the comparison again.")
    request = _batch(body.spec, variants, [case["id"] for case in plan["cases"]])
    reviewed = preview_experiment(request, engine)
    return manager.submit(request, reviewed["preview_id"])


@router.post("/preview")
async def preview_endpoint(request: Request, body: RobustnessRequest):
    return await _call(preview_robustness, body, request.app.state.engine)


@router.post("/start")
async def start_endpoint(request: Request, body: StartRobustness):
    return await _call(start_robustness, body, request.app.state.engine, request.app.state.experiments)
