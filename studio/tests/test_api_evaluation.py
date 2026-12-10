"""Regression checks for scientific denominators and annotation coverage."""

from contextlib import redirect_stdout
import io
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from api import evaluate as evaluation_api, retrieval
from api.evaluate import evaluate
from scripts import evaluate_workflow


class WorkflowEvaluationTests(unittest.TestCase):
    def execute_fixture(self, value_labels: bool, fail_value: bool):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        query = {"id": "q", "query": "test question", "split": "evaluation", "table_ids": ["t"], "column_ids": ["t::c"],
                 "value_targets": [{"table_id": "t", "column_id": "c", "value": "x"}] if value_labels else []}
        metric = {"map": 1.0, "mrr": 1.0, "recall_at_k": {"1": 1.0, "3": 1.0, "5": 1.0, "10": 1.0}}
        results = [{"recipe_id": "tfidf", "level": stage, "status": "completed", "metrics": metric if stage != "cell" or value_labels else None,
                    "metadata": {"phases_ms": {"query_encode": 1, "search": 1}}} for stage in ("table", "column", "cell")]
        if fail_value:
            results[2] = {"recipe_id": "tfidf", "level": "cell", "status": "failed", "error": "test failure"}
        class FakeEngine:
            def __init__(self, *args, **kwargs):
                self.artifact_root = root
                self.calibration_path = root / "calibration.json"
                self._code = {"source_hash": "test-fixture"}
                self._benchmark = {"revision": "test-fixture"}
            def submit(self, request, **kwargs):
                return {"id": "test-run", "status": "completed", "request": request.model_dump(), "results": results,
                        "errors": [{"message": "test failure"}] if fail_value else [],
                        "provenance": {"recipe_identity": {"tfidf": {"test": True}}, "content_hash": "test-content"}}
            def close(self):
                pass
        with patch("api.evaluate.Engine", FakeEngine), patch("api.evaluate.data.load_evaluation", return_value={"queries": [query]}), \
             patch("api.evaluate.data.load_scenario", return_value={"tables": [], "metadata": {"test": True}}), redirect_stdout(io.StringIO()):
            return evaluate("grounded-analytics", ["tfidf"], split="evaluation", level="workflow", limit=1)["recipes"]["tfidf"]

    def test_missing_annotated_stage_is_zero_not_silent_success(self):
        result = self.execute_fixture(value_labels=True, fail_value=True)
        self.assertEqual(result["quality"], 0)
        self.assertEqual(result["attempted"], 1)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["annotation_coverage"]["full_three_stage_recovery_rate"], 0)

    def test_partial_labels_do_not_become_full_workflow_correctness(self):
        result = self.execute_fixture(value_labels=False, fail_value=False)
        self.assertEqual(result["quality"], 1)
        self.assertEqual(result["annotation_coverage"]["partially_labeled_queries"], 1)
        self.assertIsNone(result["annotation_coverage"]["full_three_stage_recovery_rate"])


class ArtifactRootEvaluationTests(unittest.TestCase):
    def fixture(self, directory, external):
        source_root = Path(directory).resolve() / "checkout/studio"
        source_root.mkdir(parents=True)
        artifact_root = Path(directory).resolve() / "external-output" if external else source_root / "artifacts"
        run_root = artifact_root / "studio"
        run_root.mkdir(parents=True)
        payload = {"tables": [], "metadata": {"fixture": True}}
        queries = [{"id": split, "query": f"{split} fixture", "split": split, "table_ids": ["t"],
                    "column_ids": ["t::c"], "value_targets": [{"table_id": "t", "column_id": "c", "value": "x"}]}
                   for split in ("development", "evaluation")]
        labels = {"queries": queries}
        metric = {"map": 1.0, "mrr": 1.0, "recall_at_k": {"10": 1.0}}
        instances = []

        class FakeEngine:
            def __init__(self, *args, **kwargs):
                self.artifact_root = run_root
                self.calibration_path = run_root / "calibration.json"
                self._code = {"source_hash": "test-runtime"}
                self._benchmark = {"source_hash": "test-core"}
                self.closed = False
                instances.append(self)

            def submit(self, request, **kwargs):
                recipes = ["tfidf"] if request.policy == "task_aware" else request.recipe_ids
                stages = evaluate_workflow.STAGES if request.level == "workflow" else (request.level,)
                results = [{"recipe_id": rid, "level": stage, "status": "completed", "metrics": metric,
                            "metadata": {"phases_ms": {"query_encode": 1, "search": 1}}}
                           for rid in recipes for stage in stages]
                return {"id": f"fixture-{request.evaluation_query_id}", "status": "completed",
                        "request": request.model_dump(), "results": results, "errors": [],
                        "selection": {"operator_plan": [{"level": stage, "recipe_ids": ["tfidf"]} for stage in stages]},
                        "timings": {"total_ms": 6},
                        "provenance": {"recipe_identity": {rid: {"fixture_recipe": rid} for rid in recipes}, "content_hash": "test-run"}}

            def close(self):
                self.closed = True

        return source_root, artifact_root, payload, labels, FakeEngine, instances

    def test_fixed_policy_comparison_and_calibration_paths_support_default_and_external_roots(self):
        for external in (False, True):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as directory:
                root, artifact_root, payload, labels, engine, instances = self.fixture(directory, external)
                with patch.object(evaluation_api, "ROOT", root), patch.object(evaluation_api, "Engine", engine), \
                     patch.object(evaluation_api.data, "load_evaluation", return_value=labels), \
                     patch.object(evaluation_api.data, "load_scenario", return_value=payload), \
                     patch.object(retrieval, "recipe_metadata", side_effect=lambda rid: {"fixture_recipe": rid}), \
                     patch.object(retrieval, "_benchmark_metrics", return_value=SimpleNamespace(aggregate_testcase_metrics=lambda values: {})), \
                     redirect_stdout(io.StringIO()):
                    evaluate("grounded-analytics", ["tfidf"], split="development", level="table", limit=1)
                    evaluate("grounded-analytics", ["tfidf"], split="evaluation", level="table", limit=1)
                    policy = evaluation_api.evaluate_policy("grounded-analytics", ["tfidf"], [100], level="table", limit=1)
                self.assertIsNotNone(policy["fixed_recipe_comparison"])
                reference = Path(policy["fixed_evidence_path"])
                self.assertEqual(reference.is_absolute(), external)
                self.assertTrue((reference if external else root / reference).is_file())
                calibration = json.loads((artifact_root / "studio/calibration.json").read_text())
                calibration_path = Path(calibration["grounded-analytics:table"]["artifact"])
                self.assertEqual(calibration_path.is_absolute(), external)
                self.assertTrue((calibration_path if external else root / calibration_path).is_dir())
                self.assertTrue(all(instance.closed for instance in instances))

    def test_workflow_reads_and_writes_the_engine_artifact_root(self):
        for external in (False, True):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as directory:
                root, artifact_root, payload, labels, engine, instances = self.fixture(directory, external)
                data_hash = retrieval.digest({"tables": payload["tables"], "metadata": payload["metadata"]})
                calibration = {f"grounded-analytics:{stage}": {"split": "development", "data_hash": data_hash,
                               "recipes": {rid: {"recipe_identity": {"fixture_recipe": rid}, "completed": 1,
                                                  "latency_p95_ms": 1, "quality": 1 if rid == "tfidf" else .5} for rid in evaluate_workflow.RECIPES}}
                               for stage in evaluate_workflow.STAGES}
                (artifact_root / "studio/calibration.json").write_text(json.dumps(calibration))
                reference = artifact_root / "studio/evaluations/grounded-analytics-table-evaluation-1/evaluation.json"
                reference.parent.mkdir(parents=True)
                reference.write_text(json.dumps({"query_ids": ["evaluation"], "data_hash": data_hash, "k": 10}))
                with patch.dict(os.environ), patch.object(sys, "argv", ["evaluate_workflow.py"]), \
                     patch("api.engine.ROOT", root), patch("api.engine.Engine", engine), \
                     patch.object(evaluation_api, "ROOT", root), \
                     patch.object(evaluation_api.data, "load_evaluation", return_value=labels), \
                     patch.object(evaluation_api.data, "load_scenario", return_value=payload), \
                     patch.object(retrieval, "recipe_metadata", side_effect=lambda rid: {"fixture_recipe": rid}), \
                     redirect_stdout(io.StringIO()):
                    if external:
                        os.environ["TEMBED_ARTIFACT_ROOT"] = str(artifact_root)
                    else:
                        os.environ.pop("TEMBED_ARTIFACT_ROOT", None)
                    evaluate_workflow.main()
                reports = list((artifact_root / "evidence").glob("workflow-*/evaluation.json"))
                self.assertEqual(len(reports), 1)
                report = json.loads(reports[0].read_text())
                saved_reference = Path(report["heldout_table_evaluation"])
                self.assertEqual(saved_reference.is_absolute(), external)
                self.assertEqual(saved_reference if external else root / saved_reference, reference)
                self.assertEqual(report["heldout_summary"]["uniform"]["attempted"], 1)
                self.assertEqual(report["heldout_summary"]["heterogeneous"]["attempted"], 1)
                self.assertTrue(all(instance.closed for instance in instances))


if __name__ == "__main__":
    unittest.main()
