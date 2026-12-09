"""Run bounded, split-aware real-data evaluations and save replayable evidence.

Example: python -m api.evaluate --scenario catalog-matching --split development --recipes tfidf,minilm --limit 16
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

import numpy as np

from api import data, retrieval
from api.engine import Engine, ROOT, calibration_identity
from studio_data import registry as task_registry
from api.models import RunRequest


def artifact_reference(path: Path) -> str:
    """Keep local references concise and external artifact locations usable."""
    path = path.resolve()
    root = ROOT.resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def select_queries(scenario_id: str, evaluation: dict, split: str, level: str, limit: int) -> tuple[list[dict], dict]:
    subset = copy.deepcopy(evaluation)
    if task_registry.task_for_scenario(scenario_id)["family"] == "record_retrieval":
        source_split = "valid" if split == "development" else "test"
        subset["pairs"] = [pair for pair in evaluation.get("pairs", []) if pair.get("split") == source_split]
        positive_ids = {str(pair["left_id"]) for pair in subset["pairs"] if pair.get("label") == 1}
        guided = set(evaluation.get("metadata", {}).get("guided_record_ids", []))
        query_ids = sorted(positive_ids - guided)
        queries = [{"id": q, "record_id": q, "query": ""} for q in query_ids[:limit]]
        subset.setdefault("metadata", {})["active_evaluation_split"] = source_split
    elif task_registry.task_for_scenario(scenario_id)["family"] == "analytics":
        subset["queries"] = [q for q in evaluation.get("queries", []) if q.get("split") == split]
        required_key = {"table": "table_ids", "column": "column_ids", "cell": "value_targets", "workflow": "table_ids"}[level]
        eligible = [q for q in subset["queries"] if q.get(required_key)]
        queries = sorted(eligible, key=lambda q: q["id"])[:limit]
        subset.setdefault("metadata", {})["active_evaluation_split"] = split
    else:
        raise ValueError("Prediction evaluation is produced by its fitted artifact preparation, not this retrieval runner.")
    if not queries:
        raise ValueError("No eligible annotated queries exist for this declared split and level.")
    return queries, subset


def zero_metrics(k: int) -> dict:
    return {"map": 0.0, "mrr": 0.0, "recall_at_k": {str(value): 0.0 for value in sorted(set([n for n in (1, 3, 5, 10, 50) if n <= k] + [k]))}}


def required_levels(query: dict, level: str) -> set[str]:
    if level != "workflow":
        return {level}
    return {stage for stage, key in (("table", "table_ids"), ("column", "column_ids"), ("cell", "value_targets")) if query.get(key)}


def evaluate(scenario_id: str, recipe_ids: list[str], split: str = "development", level: str | None = None,
             limit: int = 16, k: int = 10, artifact_root: Path | None = None) -> dict:
    level = level or ("row" if task_registry.task_for_scenario(scenario_id)["family"] == "record_retrieval" else "table")
    full_evaluation = data.load_evaluation(scenario_id)
    queries, subset = select_queries(scenario_id, full_evaluation, split, level, limit)
    engine = Engine(artifact_root, evaluation_loader=lambda sid: subset)
    cases = []
    measurements = {rid: {"cases": [], "latencies": [], "failures": [], "recipe_identity": None} for rid in recipe_ids}
    started = time.perf_counter()
    try:
        for index, query in enumerate(queries):
            request = RunRequest(scenario_id=scenario_id, operation="search", recipe_ids=recipe_ids,
                                 query=query.get("query", ""), record_id=query.get("record_id"), level=level, k=k,
                                 evaluation_query_id=query["id"] if task_registry.task_for_scenario(scenario_id)["family"] == "analytics" else None)
            run = engine.submit(request, wait=True, force=True)
            cases.append({"query_id": query["id"], "run_id": run["id"], "status": run["status"], "request": run["request"],
                          "content_hash": run["provenance"]["content_hash"], "results": run["results"], "errors": run["errors"]})
            for rid in recipe_ids:
                measurements[rid]["recipe_identity"] = run["provenance"]["recipe_identity"].get(rid)
                results = [r for r in run["results"] if r["recipe_id"] == rid and r.get("status") == "completed"]
                annotated = [r for r in results if r.get("metrics")]
                required = required_levels(query, level)
                completed_levels = {r["level"] for r in results}
                annotated_levels = {r["level"] for r in annotated}
                if not required.issubset(annotated_levels) or (level == "workflow" and completed_levels != {"table", "column", "cell"}):
                    measurements[rid]["failures"].append({"query_id": query["id"], "errors": run["errors"],
                                                          "required_annotated_levels": sorted(required), "completed_annotated_levels": sorted(annotated_levels),
                                                          "reason": "A required annotated stage or workflow execution stage did not complete; counted as zero recovery."})
                    continue
                metrics = [r["metrics"] for r in annotated if r["level"] in required]
                # The compound workflow reports recovery of its annotated subset;
                # source labels remain explicitly incomplete for full questions.
                quality = float(all(m["recall_at_k"].get(k, m["recall_at_k"].get(str(k), 0)) == 1 for m in metrics)) if level == "workflow" else metrics[0]["map"]
                latency = sum(r["metadata"]["phases_ms"]["query_encode"] + r["metadata"]["phases_ms"]["search"] for r in results)
                measurements[rid]["cases"].append({"query_id": query["id"], "quality": quality, "metrics": metrics,
                                                    "stage_levels": [r["level"] for r in annotated],
                                                    "required_annotated_levels": sorted(required), "all_stage_labels_present": required == {"table", "column", "cell"}})
                measurements[rid]["latencies"].append(latency)
            print(f"{scenario_id} {split} {index + 1}/{len(queries)}: {run['status']} {run['id']}", flush=True)
        summary = {}
        for rid, collected in measurements.items():
            complete = collected["cases"]
            # Omit each encoder's first query from warm-latency estimation when
            # subsequent measurements exist. Cold/index costs remain in traces.
            warm = collected["latencies"][1:] or collected["latencies"]
            per_query = [case["metrics"][0] for case in complete]
            padded = per_query + [zero_metrics(k) for _ in range(len(queries) - len(complete))]
            aggregate = retrieval._benchmark_metrics().aggregate_testcase_metrics(padded) if level != "workflow" else None
            summary[rid] = {
                "quality": sum(case["quality"] for case in complete) / len(queries),
                "quality_completed": statistics.mean(case["quality"] for case in complete) if complete else None, "direction": "higher",
                "metric": "annotated_subset_recovery_rate" if level == "workflow" else f"MAP@{k}",
                "denominator": "All attempted queries; missing/failed required stages contribute zero. Completed-only mean is reported separately.",
                "aggregate": aggregate, "latency_p50_ms": float(np.percentile(warm, 50)) if warm else None, "latency_p95_ms": float(np.percentile(warm, 95)) if warm else None,
                "latency_protocol": "Query encoding plus exact search; corpus index construction excluded; first query excluded from warm distribution if later measurements exist.",
                "attempted": len(queries), "completed": len(complete), "failed": len(queries) - len(complete),
                "failures": collected["failures"], "recipe_identity": collected["recipe_identity"],
            }
            if level == "workflow":
                full_count = sum(required_levels(q, level) == {"table", "column", "cell"} for q in queries)
                summary[rid]["annotation_coverage"] = {"all_three_stages_labeled": full_count, "partially_labeled_queries": len(queries) - full_count,
                                                       "full_three_stage_recovery_rate": sum(case["quality"] for case in complete if case["all_stage_labels_present"]) / full_count if full_count else None,
                                                       "limitation": "Partial labels do not establish full-question or SQL correctness."}
        payload = data.load_scenario(scenario_id)
        evidence = {
            "schema_version": "1.0", "scenario_id": scenario_id, "level": level, "split": split, "k": k,
            "created_at": datetime.now(timezone.utc).isoformat(), "query_ids": [q["id"] for q in queries],
            "selection_rule": "Lexicographic stable query IDs within the predeclared split; catalog guided query IDs excluded; no model outcomes used for case selection.",
            "candidate_scope": payload.get("metadata", {}).get("candidate_scope"), "recipes": summary,
            "data_hash": retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})}),
            "data": payload.get("metadata", {}), "label_protocol": subset.get("metadata", {}),
            "evaluation_hash": retrieval.digest(subset),
            "calibration_identity": calibration_identity(request, retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})})),
            "source": engine._code, "benchmark": engine._benchmark,
            "elapsed_seconds": time.perf_counter() - started,
            "limitations": ["Bounded demo slice; not a rerun of the full paper benchmark.",
                            "Unannotated pairs are unknown; BIRD labels cover annotated subsets, not complete SQL correctness.",
                            "Catalog splits are original pair-level splits, not a guarantee of entity-disjoint generalization; the selected default development/evaluation query sets are checked separately.",
                            "Warm latency statistics from a small declared workload are descriptive, not real-time guarantees."],
        }
        destination = engine.artifact_root / "evaluations" / f"{scenario_id}-{level}-{split}-{int(time.time())}"
        destination.mkdir(parents=True, exist_ok=False)
        (destination / "evaluation.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        (destination / "cases.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, allow_nan=False) + "\n" for c in cases))
        (destination / "replay.md").write_text(f"# Evaluation replay\n\nRun from TEmBed's studio/ directory with the recorded source content and verified model/data artifacts:\n\n```sh\npython -m api.evaluate --scenario {scenario_id} --split {split} --level {level} --recipes {','.join(recipe_ids)} --limit {limit} --k {k}\n```\n\nThe JSON manifest contains actual code, data, model, split, and query identities. Each case references its persisted run trace.\n")
        if split == "development":
            existing = json.loads(engine.calibration_path.read_text()) if engine.calibration_path.exists() else {}
            existing[f"{scenario_id}:{level}"] = dict(evidence, artifact=artifact_reference(destination))
            temporary = engine.calibration_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(existing, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            temporary.replace(engine.calibration_path)
        print(json.dumps({"artifact": str(destination), "recipes": summary}, indent=2), flush=True)
        return evidence
    finally:
        engine.close()


def evaluate_policy(scenario_id: str, recipe_ids: list[str], budgets: list[float], level: str | None = None,
                    limit: int = 24, k: int = 10) -> dict:
    """Execute measured static policies on untouched evaluation labels."""
    level = level or ("row" if task_registry.task_for_scenario(scenario_id)["family"] == "record_retrieval" else "table")
    queries, subset = select_queries(scenario_id, data.load_evaluation(scenario_id), "evaluation", level, limit)
    engine = Engine(evaluation_loader=lambda sid: subset)
    cases, policies = [], {}
    try:
        for budget in budgets:
            qualities, metrics, latencies, selected, failures = [], [], [], {}, []
            for index, query in enumerate(queries):
                request = RunRequest(scenario_id=scenario_id, operation="search", recipe_ids=recipe_ids,
                                     query=query.get("query", ""), record_id=query.get("record_id"), level=level, k=k,
                                     evaluation_query_id=query["id"] if task_registry.task_for_scenario(scenario_id)["family"] == "analytics" else None,
                                     policy="task_aware", budget_ms=budget)
                try:
                    run = engine.submit(request, wait=True, force=True)
                except (ValueError, data.DataUnavailable) as exc:
                    failures.append({"query_id": query["id"], "reason": str(exc)})
                    continue
                cases.append({"budget_ms": budget, "query_id": query["id"], "run_id": run["id"], "status": run["status"],
                              "selection": run["selection"], "results": run["results"], "errors": run["errors"]})
                result = next((r for r in run["results"] if r.get("status") == "completed" and r.get("metrics")), None)
                if result is None:
                    failures.append({"query_id": query["id"], "reason": "No completed annotated metric.", "errors": run["errors"]})
                    continue
                selected[result["recipe_id"]] = selected.get(result["recipe_id"], 0) + 1
                qualities.append(result["metrics"]["map"])
                metrics.append(result["metrics"])
                phases = result["metadata"]["phases_ms"]
                latencies.append(phases["query_encode"] + phases["search"])
                print(f"{scenario_id} policy {budget:g}ms {index + 1}/{len(queries)}: {result['recipe_id']}", flush=True)
            warm = latencies[1:] or latencies
            policies[str(budget)] = {"budget_ms": budget, "selected_counts": selected, "attempted": len(queries), "completed": len(metrics),
                                    "failed": len(failures), "failures": failures, "MAP": sum(qualities) / len(queries),
                                    "MAP_completed": statistics.mean(qualities) if qualities else None,
                                    "denominator": "All attempted queries; selection/execution failure contributes zero.",
                                    "aggregate": retrieval._benchmark_metrics().aggregate_testcase_metrics(metrics + [zero_metrics(k) for _ in failures]),
                                    "observed_warm_p95_ms": float(np.percentile(warm, 95)) if warm else None,
                                    "observed_budget_overruns": sum(v > budget for v in latencies),
                                    "latency_scope": "Query encoding plus exact search; first sample omitted from warm percentile, but all samples counted for observed overruns."}
        fixed = None
        fixed_path = None
        payload = data.load_scenario(scenario_id)
        data_hash = retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})})
        evaluation_hash = retrieval.digest(subset)
        current_identities = {rid: retrieval.recipe_metadata(rid) for rid in recipe_ids}
        for path in sorted((engine.artifact_root / "evaluations").glob(f"{scenario_id}-{level}-evaluation-*/evaluation.json"), reverse=True):
            candidate = json.loads(path.read_text())
            compatible = all(candidate.get("recipes", {}).get(rid, {}).get("recipe_identity") == identity for rid, identity in current_identities.items())
            if candidate.get("query_ids") == [q["id"] for q in queries] and candidate.get("k") == k and candidate.get("data_hash") == data_hash and candidate.get("evaluation_hash") == evaluation_hash and compatible:
                fixed = candidate["recipes"]
                fixed_path = artifact_reference(path)
                break
        report = {"schema_version": "1.0", "scenario_id": scenario_id, "level": level, "split": "evaluation", "k": k,
                  "created_at": datetime.now(timezone.utc).isoformat(), "query_ids": [q["id"] for q in queries],
                  "policies": policies, "fixed_recipe_comparison": fixed, "fixed_evidence_path": fixed_path,
                  "data_hash": data_hash, "evaluation_hash": evaluation_hash,
                  "source": engine._code, "benchmark": engine._benchmark,
                  "interpretation": "A transparent static per-task policy selected only on development quality/cost. Within one task it is equivalent to its development-selected fixed recipe; no adaptive per-query gain is claimed.",
                  "limitations": ["Task outcomes are reported separately; no universal cross-task score is averaged.",
                                  "Budgets constrain measured development warm latency, not every future request or cold start.",
                                  "Case selection and candidate scope match the fixed held-out comparison when fixed_evidence_path is present."]}
        directory = engine.artifact_root / "evaluations" / f"{scenario_id}-{level}-policy-{int(time.time())}"
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        (directory / "cases.jsonl").write_text("".join(json.dumps(case, ensure_ascii=False, allow_nan=False) + "\n" for case in cases))
        print(json.dumps({"artifact": str(directory), "policies": policies}, indent=2), flush=True)
        return report
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[sid for sid in data.SCENARIOS if "search" in data.SCENARIOS[sid]["operations"]], required=True)
    parser.add_argument("--split", choices=["development", "evaluation"], default="development")
    parser.add_argument("--level", choices=["table", "column", "cell", "row", "workflow"])
    parser.add_argument("--recipes", default="tfidf,minilm")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--policy", action="store_true", help="Evaluate static development-selected policies on the held-out split.")
    parser.add_argument("--budgets", default="10,100", help="Comma-separated warm latency budgets in milliseconds for --policy.")
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or not 1 <= args.k <= 50:
        parser.error("Use a query limit from 1 to 100 and k from 1 to 50.")
    if args.policy:
        if args.split != "evaluation":
            parser.error("Policy assessment must explicitly use --split evaluation.")
        if args.level not in (None, "table", "column", "cell", "row"):
            parser.error("Policy assessment currently reports a single task level; composed workflow requires separate stagewise analysis.")
        budgets = [float(value) for value in args.budgets.split(",")]
        if any(not 0 < value <= 600000 for value in budgets):
            parser.error("Budgets must be positive and at most600000ms.")
        evaluate_policy(args.scenario, args.recipes.split(","), budgets, args.level, args.limit, args.k)
    else:
        evaluate(args.scenario, args.recipes.split(","), args.split, args.level, args.limit, args.k)


if __name__ == "__main__":
    main()
