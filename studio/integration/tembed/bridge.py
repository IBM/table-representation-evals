"""Read-only bridge to TEmBed catalogs, run configurations, and aggregate results.

Imported configurations are evidence, never executable instructions. Export uses
reviewed mappings only; it does not change the enclosing benchmark's protocols.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator
import yaml

from api.retrieval import digest
from studio_data import registry
from studio_data.contracts import IDENTIFIER_PATTERN
from integration.tembed.source import resolve_source


ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"catalog-matching": "Amazon-Google", "dblp-acm": "DBLP-ACM"}
ENCODERS = ("minilm", "e5", "granite")


class BenchmarkExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    scenario_id: str = Field(pattern=IDENTIFIER_PATTERN)
    recipe_ids: list[str] = Field(min_length=1, max_length=3)
    top_k: int = Field(default=50, ge=1, le=50)

    @field_validator("recipe_ids")
    @classmethod
    def supported_recipes(cls, values):
        if len(set(values)) != len(values) or any(value not in ENCODERS for value in values):
            raise ValueError("Upstream row export supports unique minilm, e5, and granite selections only.")
        return values


class BenchmarkImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    results: dict[str, Any]
    resolved_config: dict[str, Any] | str | None = None
    source: dict[str, Any] | None = None


def _source():
    source = resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1")
    return Path(source.root), asdict(source)


def _read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in benchmark configuration: {path.name}")
    return value


def benchmark_catalog() -> dict:
    root, source = _source()
    datasets = _read_yaml(root / "configs/global_datasets.yaml")
    tasks = []
    for path in sorted((root / "configs/task").glob("*.yaml")):
        spec = _read_yaml(path)
        tasks.append({"id": path.stem, "configuration": spec,
                      "datasets": datasets.get(f"{path.stem}_datasets", [])})
    approaches = []
    for path in sorted((root / "configs/approaches").glob("*.yaml")):
        spec = _read_yaml(path)
        approaches.append({"id": path.stem, "name": spec.get("approach_name", path.stem),
                           "environment": spec.get("conda_env"),
                           "supported_tasks": sorted(spec.get("supported_tasks", {})),
                           "configuration": spec})
    return {"schema_version": "1.0", "source": source, "tasks": tasks, "approaches": approaches,
            "datasets": [{"task_id": key.removesuffix("_datasets"), "ids": values}
                         for key, values in datasets.items() if key.endswith("_datasets")],
            "export_support": {"task_id": "row_similarity_search", "datasets": DATASETS,
                               "recipe_ids": list(ENCODERS)},
            "execution": "Catalog inspection and configuration export do not launch the benchmark."}


def export_benchmark(body: BenchmarkExportRequest) -> dict:
    root, source = _source()
    sid = body.scenario_id
    if registry.task_for_scenario(sid)["family"] != "record_retrieval":
        raise ValueError("The initial benchmark export supports record retrieval only.")
    dataset_id = registry.dataset_id(sid)
    if dataset_id not in DATASETS:
        raise ValueError("This dataset has no reviewed upstream dataset mapping.")
    dataset = DATASETS[dataset_id]
    task = "row_similarity_search"
    if dataset not in _read_yaml(root / "configs/global_datasets.yaml").get(task + "_datasets", []):
        raise ValueError("The reviewed dataset is absent from the current upstream catalog.")
    approach = _read_yaml(root / "configs/approaches/sentence_transformer.yaml")
    if task not in approach.get("supported_tasks", {}):
        raise ValueError("The current upstream sentence-transformer approach does not declare this task.")
    models = json.loads((ROOT / "manifests/models.json").read_text())["models"]
    config = {"tasks": [task], "task_params": {task: {"top_k": body.top_k}},
              "approaches": [{"name": "sentence_transformer",
                              "params": {"embedding_model": models[rid]["repository"], "table_row_limit": -1},
                              "tasks": [task], "task_datasets": {task: [dataset]}}
                             for rid in body.recipe_ids]}
    identity = digest({"configuration": config, "benchmark_source_hash": source["source_hash"],
                       "studio_execution": registry.execution_identity(sid),
                       "studio_model_pins": {rid: models[rid] for rid in body.recipe_ids}})
    # The upstream runner skips an existing results.json even if options change.
    # Content identifies the experiment; a random attempt suffix gives every
    # export a fresh destination without writing into the benchmark repository.
    directory = f"studio-{identity[:20]}-{uuid.uuid4().hex}"
    if (root / "results" / directory).exists():
        raise ValueError("The generated output destination already exists; export again.")
    config = {"benchmark_output_dir": directory, **config}
    limitations = [
        "This is a new upstream experiment, not a replay or a protocol-equivalent Studio score.",
        "The upstream runner evaluates its full prepared dataset and available test cases. Its run-config schema cannot bound row queries; max_queries is not supported for this task.",
        "Upstream candidates include all rows except the query. Studio may use a sampled slice and cross-source candidates; annotation and split coverage can differ.",
        "The upstream SentenceTransformer loader accepts a repository name without a revision pin. Studio checkpoint hashes are recorded here as desired provenance, not enforced by the exported YAML.",
        "Upstream encoding does not reproduce Studio's explicit query/document prefixes, truncation records, or all normalization and tie handling. E5 is especially sensitive to prefix differences.",
        "Reusing this exported YAML reuses its output directory and may skip existing results. Export again for a fresh attempt.",
        "Studio TF-IDF is not exported: the upstream TF-IDF approach does not declare row similarity search support.",
    ]
    return {"schema_version": "1.0", "config": config, "yaml": yaml.safe_dump(config, sort_keys=False),
            "experiment_identity": identity, "output_directory": f"results/{directory}", "source": source,
            "studio_selection": {"scenario_id": sid, "dataset_id": dataset_id, "recipe_ids": body.recipe_ids},
            "studio_model_pins": {rid: models[rid] for rid in body.recipe_ids},
            "protocol_equivalence": "unverified", "limitations": limitations,
            "save_configuration_as": f"configs/runs/{directory}.yaml",
            "command": f"python run_experiments.py {directory}",
            "prerequisites": ["Prepare the upstream row_similarity_data_full dataset cache.",
                              "Install the upstream approach environment and model dependencies.",
                              "Review full-dataset compute cost and model revision before running."]}


def import_benchmark(body: BenchmarkImportRequest) -> dict:
    # Safe YAML parsing never resolves OmegaConf interpolations, imports modules,
    # reads source paths, or treats a source hash supplied by a user as verified.
    raw = body.model_dump(mode="json")
    if len(json.dumps(raw, allow_nan=False).encode()) > 2_000_000:
        raise ValueError("Aggregate imports are limited to 2 MB.")
    if isinstance(body.resolved_config, str):
        try:
            depth = 0
            for index, event in enumerate(yaml.parse(body.resolved_config)):
                if isinstance(event, yaml.AliasEvent) or index > 100000:
                    raise ValueError("Resolved configuration aliases and oversized structures are unsupported.")
                if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
                    depth += 1
                if isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                    depth -= 1
                if depth > 40:
                    raise ValueError("Resolved configuration nesting exceeds the supported bound.")
            config = yaml.safe_load(body.resolved_config)
        except yaml.YAMLError as exc:
            raise ValueError("The resolved configuration is not safe, valid YAML.") from exc
    else:
        config = body.resolved_config
    if config is not None and not isinstance(config, dict):
        raise ValueError("The resolved configuration must be a YAML or JSON mapping.")
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("The resolved configuration must contain finite JSON-compatible values.") from exc
    results = body.results
    declared = {key: results.get(key) for key in ("task", "dataset", "approach")}
    resolved = {"task": (config or {}).get("task", {}).get("task_name") if isinstance((config or {}).get("task"), dict) else None,
                "dataset": (config or {}).get("dataset_name"),
                "approach": (config or {}).get("approach", {}).get("approach_name") if isinstance((config or {}).get("approach"), dict) else None}
    for key in declared:
        if declared[key] is not None and not isinstance(declared[key], str):
            raise ValueError(f"Result {key} identity must be a string when present.")
        if declared[key] and resolved[key] and declared[key] != resolved[key]:
            raise ValueError(f"Result {key} identity conflicts with the supplied resolved configuration.")
    identity = {key: declared[key] or resolved[key] for key in declared}
    missing = [key for key, value in identity.items() if not value]
    missing += ["dataset_content_hash", "model_checkpoint_hash", "case_predictions", "case_labels", "split_membership"]
    if config is None:
        missing.append("resolved_config")
    if body.source is None:
        missing.append("benchmark_source")
    aggregates = {key: value for key, value in results.items()
                  if key not in declared and isinstance(value, (int, float)) and not isinstance(value, bool)}
    return {"schema_version": "1.0", "id": digest(raw), "kind": "upstream_aggregate", "identity": identity,
            "aggregates": aggregates,
            "unmapped_fields": {key: value for key, value in results.items() if key not in declared and key not in aggregates},
            "raw_results": results, "resolved_config": config, "cases": [],
            "provenance": {"source": body.source, "source_verification": "supplied_unverified" if body.source else "unknown",
                           "configuration_verification": "supplied_unverified" if config is not None else "unknown"},
            "missing_provenance": missing, "protocol_equivalence": "unverified",
            "limitations": ["Aggregate results do not establish case-level outcomes, error slices, split membership, or protocol equivalence.",
                            "Supplied configuration, metrics, and source identifiers are retained as unverified evidence; no benchmark code is executed."]}
