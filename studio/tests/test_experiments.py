"""Comparison coverage, split isolation, cancellation and report semantics."""

import copy
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.engine import Engine, evaluation_for_request
from api.experiments import BatchRequest, ExperimentManager, _measurement, preview, summarize
from api.main import create_app
from api.models import RunRequest
from api.portability import export_run_bundle
from api import retrieval
from studio_data import registry
from test_api import fixture, test_capabilities


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.calls = []
        self.payload = fixture("catalog-matching")
        self.evaluation = {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"},
                                     {"left_id": "A2", "right_id": "B2", "label": 1, "split": "valid"}]}
        outer = self
        class FakeEngine:
            artifact_root = Path(outer.temp.name)
            _code = {"source_hash": "fixture"}
            _benchmark = {"source_hash": "fixture"}
            data_loader = staticmethod(lambda sid: copy.deepcopy(outer.payload))
            evaluation_loader = staticmethod(lambda sid: copy.deepcopy(outer.evaluation))
            _assert_runtime_unchanged = staticmethod(lambda: None)
            _normalize = staticmethod(lambda request, payload: request)
            _identities = staticmethod(lambda recipes, operation, dataset_id: {rid: {"id": rid} for rid in recipes})
            cancel = staticmethod(lambda identifier: None)
            def submit(self, request, force=False):
                outer.calls.append(request)
                effective = ({"available": False, "reason": "Exploration withholds task annotations and quality metrics."}
                             if request.evaluation_mode == "exploration" else outer.evaluation)
                provenance = {"data_hash": retrieval.digest({"tables": outer.payload["tables"], "metadata": outer.payload["metadata"]}),
                              "evaluation_hash": retrieval.digest(evaluation_for_request(request, effective)),
                              "execution_identity": registry.execution_identity(request.scenario_id),
                              "recipe_identity": self._identities(request.recipe_ids, request.operation, request.scenario_id)}
                return {"id": f"run-{len(outer.calls)}", "status": "completed", "execution": "computed", "request": request.model_dump(),
                        "provenance": provenance, "timings": {"total_ms": 7}, "results": [{"status": "completed", "level": "row",
                        "metrics": {"map": 1.0}, "ranked_items": [{"id": "B1"}],
                        "metadata": {"phases_ms": {"query_encode": 1, "search": 2, "index_lookup_or_build": 4}}}]}
        self.engine = FakeEngine()
        self.manager = ExperimentManager(self.engine)
        self.addCleanup(self.manager.close)
        self.patcher = patch("api.experiments.capabilities", side_effect=lambda dataset_id=None: test_capabilities() + [
            {"id": "offline", "operations": ["search"], "levels": ["row"], "available": False}])
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def body(self, **kwargs):
        return BatchRequest(**dict({"scenario_id": "catalog-matching", "recipe_ids": ["tfidf"], "limit": 2}, **kwargs))

    def finish(self, identifier):
        for _ in range(100):
            job = self.manager.get(identifier)
            if job["status"] not in {"queued", "running"}:
                return job
            time.sleep(.01)
        self.fail("Comparison did not finish.")

    def test_fixed_split_and_unavailable_cells_are_retained(self):
        body = self.body(recipe_ids=["tfidf", "offline", "unknown"])
        plan = preview(body, self.engine)
        self.assertEqual([c["id"] for c in plan["cases"]], ["A1"])
        self.assertEqual(plan["matrix_size"], 3)
        job = self.finish(self.manager.submit(body, plan["preview_id"])["id"])
        self.assertEqual(job["coverage"]["planned"], 3)
        self.assertEqual(job["coverage"]["statuses"], {"completed": 1, "unavailable": 1, "unsupported": 1})
        self.assertEqual(job["decision"]["variants"][0]["status"], "unresolved")
        self.assertEqual(self.calls[0].evaluation_split, "evaluation")
        self.assertEqual(self.calls[0].record_id, "A1")
        self.assertTrue(job["cases"][0]["run_id"])

    def test_changed_review_rejected_before_execution(self):
        body = self.body()
        plan = preview(body, self.engine)
        self.payload["metadata"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            self.manager.submit(body, plan["preview_id"])
        self.assertFalse(self.calls)

    def test_exploration_never_uses_fake_metric_as_quality(self):
        job = self.finish(self.manager.submit(self.body(split="exploration"))["id"])
        self.assertEqual(job["coverage"]["scored"], 0)
        self.assertTrue(all(c["quality"] is None for c in job["cases"]))
        self.assertTrue(all(c.evaluation_mode == "exploration" for c in self.calls))

    def test_saved_exploration_scenario_cannot_switch_to_scored_splits(self):
        with patch.object(registry, "LOCAL_REGISTRY_PATH", Path(self.temp.name) / "registry.json"):
            registry.register_scenario({"id": "exploration-review", "title": "Find suitable substitutes",
                                       "dataset_id": "catalog-matching", "task_id": "record-retrieval",
                                       "default_request": {"evaluation_mode": "exploration"}})
            for split in ("development", "evaluation"):
                with self.subTest(split=split), patch.object(self.engine, "evaluation_loader", side_effect=AssertionError("Withheld labels must not be read")):
                    with self.assertRaisesRegex(ValueError, "exploration"):
                        preview(self.body(scenario_id="exploration-review", split=split), self.engine)
            job = self.finish(self.manager.submit(self.body(scenario_id="exploration-review", split="exploration"))["id"])
            self.assertEqual(job["coverage"]["scored"], 0)
            self.assertTrue(all(call.evaluation_mode == "exploration" for call in self.calls))

    def test_cancellation_retains_every_planned_cell(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine.submit
        def blocking(request, force=False):
            entered.set()
            release.wait(2)
            return original(request, force)
        self.engine.submit = blocking
        job = self.manager.submit(self.body(recipe_ids=["tfidf", "offline"], variants=[{"id": "headers"}, {"id": "values", "serialization": "values"}]))
        self.assertTrue(entered.wait(2))
        self.manager.cancel(job["id"])
        release.set()
        result = self.finish(job["id"])
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["coverage"]["planned"], 4)
        self.assertEqual(result["coverage"]["statuses"], {"cancelled": 4})

    def test_split_filter_is_idempotent_and_does_not_mutate_source(self):
        request = RunRequest(scenario_id="catalog-matching", operation="search", level="row", evaluation_split="evaluation")
        filtered = evaluation_for_request(request, self.evaluation)
        self.assertEqual(len(filtered["pairs"]), 1)
        self.assertEqual(len(self.evaluation["pairs"]), 2)
        self.assertEqual(evaluation_for_request(request, filtered), filtered)

    def test_matrix_bounds_and_prediction_development_rejection(self):
        with self.assertRaises(ValueError):
            self.body(recipe_ids=["tfidf", "minilm", "e5", "granite", "exact"], limit=32)
        with self.assertRaisesRegex(ValueError, "Development"):
            self.body(operation="predict", split="development")

    def test_failed_lower_error_cannot_win_or_disappear(self):
        def cell(case_id, recipe, quality, status="completed"):
            return {"case_id": case_id, "recipe_id": recipe, "variant_id": "baseline", "quality": quality, "status": status,
                    "direction": "lower", "metric": "absolute_error", "slices": ["complete_fields"]}
        report = summarize({"status": "completed", "request": {"objective": "Lower error"}, "cases": [
            cell("a", "one", 1), cell("b", "one", 8), cell("a", "two", 2), cell("b", "two", None, "failed")]})
        self.assertEqual(report["paired"][0]["paired"], 1)
        self.assertEqual(report["paired"][0]["excluded"], 1)
        self.assertEqual(report["paired"][0]["left_wins"], 1)
        self.assertEqual(report["aggregates"][1]["quality_completed"], 2)
        self.assertFalse(report["aggregates"][1]["comparable_complete"])
        self.assertEqual(report["decision"]["variants"][0]["best_observed_recipe_ids"], [])
        self.assertIsNone(report["paired"][0]["confidence_interval"])

    def test_recipe_identity_changes_invalidate_review_without_changing_availability(self):
        identity = {"revision": "first"}
        self.engine._identities = lambda recipes, operation, dataset_id: {rid: dict(identity, id=rid) for rid in recipes}
        body = self.body()
        first = preview(body, self.engine)
        identity["revision"] = "second"
        second = preview(body, self.engine)
        self.assertEqual(first["recipes"], second["recipes"])
        self.assertNotEqual(first["preview_id"], second["preview_id"])
        with self.assertRaisesRegex(ValueError, "changed"):
            self.manager.submit(body, first["preview_id"])
        self.assertFalse(self.calls)

    def test_queued_recipe_drift_is_rejected_before_any_case_runs(self):
        held, release = threading.Event(), threading.Event()
        identity = {"revision": "first"}
        self.engine._identities = lambda recipes, operation, dataset_id: {rid: dict(identity, id=rid) for rid in recipes}
        def hold_queue():
            held.set()
            release.wait(3)
        self.manager.executor.submit(hold_queue)
        self.assertTrue(held.wait(1))
        job = self.manager.submit(self.body())
        identity["revision"] = "changed-after-queue"
        with self.assertLogs("api.experiments", level="ERROR"):
            release.set()
            result = self.finish(job["id"])
        self.assertFalse(self.calls)
        self.assertEqual(result["coverage"]["statuses"], {"failed": 1})
        self.assertEqual(result["coverage"]["scored"], 0)

    def test_queued_task_contract_drift_is_rejected_before_any_case_runs(self):
        held, release = threading.Event(), threading.Event()
        identity = registry.execution_identity("catalog-matching")
        def hold_queue():
            held.set()
            release.wait(3)
        self.manager.executor.submit(hold_queue)
        self.assertTrue(held.wait(1))
        with patch("api.experiments.registry.execution_identity", side_effect=lambda sid: copy.deepcopy(identity)):
            job = self.manager.submit(self.body())
            identity["task_sha256"] = "changed-after-queue"
            with self.assertLogs("api.experiments", level="ERROR"):
                release.set()
                result = self.finish(job["id"])
        self.assertFalse(self.calls)
        self.assertEqual(result["coverage"]["statuses"], {"failed": 1})
        self.assertEqual(result["decision"]["variants"][0]["status"], "unresolved")

    def test_inputs_changed_between_preflight_and_submit_cannot_be_scored(self):
        original = self.engine.submit
        def changed_at_submit(request, force=False):
            self.payload["tables"][0]["rows"][0]["values"]["name"] = "Changed after preflight"
            return original(request, force)
        self.engine.submit = changed_at_submit
        result = self.finish(self.manager.submit(self.body())["id"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result["coverage"]["scored"], 0)
        self.assertEqual(result["cases"][0]["status"], "failed")
        self.assertIn("reviewed comparison", result["cases"][0]["reason"])
        self.assertNotEqual(result["cases"][0]["provenance"]["data_hash"], result["provenance"]["data_hash"])

    def test_annotations_changed_between_preflight_and_submit_cannot_be_scored(self):
        original = self.engine.submit
        def changed_at_submit(request, force=False):
            self.evaluation["pairs"][0]["label"] = 0
            return original(request, force)
        self.engine.submit = changed_at_submit
        result = self.finish(self.manager.submit(self.body())["id"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result["coverage"]["scored"], 0)
        self.assertEqual(result["cases"][0]["status"], "failed")
        self.assertIn("reviewed comparison", result["cases"][0]["reason"])

    def test_partial_workflow_cannot_pass_only_because_failed_stages_lack_labels(self):
        body = self.body(scenario_id="grounded-analytics", level="workflow")
        case = {"id": "q1", "table_ids": ["orders"]}
        run = {"request": {"k": 5}, "results": [
            {"status": "completed", "level": "table", "metrics": {"map": 1.0, "recall_at_k": {"5": 1.0}}},
            {"status": "failed", "level": "column", "metrics": None},
            {"status": "completed", "level": "cell", "metrics": None}]}
        self.assertIsNone(_measurement(run, case, body)["quality"])
        run["results"][1]["status"] = "completed"
        measured = _measurement(run, case, body)
        self.assertEqual(measured["quality"], 1.0)
        self.assertEqual(measured["metric"], "annotated_subset_recovery")
        self.assertEqual(measured["stage_coverage"]["judged"], ["table"])

    def test_structural_case_order_matches_stable_id_selection_rule(self):
        self.payload = fixture("grounded-analytics")
        body = self.body(scenario_id="grounded-analytics", operation="compare", level="table", recipe_ids=["exact"])
        plan = preview(body, self.engine)
        self.assertEqual([case["id"] for case in plan["cases"]], ["inventory", "orders"])

    def test_soft_deadline_persists_cancelling_and_waits_before_next_cell(self):
        release = threading.Event()
        original = self.engine.submit
        active = {}
        cancellations = []
        def running(request, force=False):
            run = original(request, force)
            active[run["id"]] = run
            return dict(run, status="running")
        self.engine.submit = running
        self.engine.cancel = lambda identifier: cancellations.append(identifier)
        self.engine.store = types.SimpleNamespace(get=lambda identifier: dict(active[identifier], status="completed" if release.is_set() else "running"))
        body = self.body(cell_timeout_seconds=1, variants=[{"id": "headers"}, {"id": "values", "serialization": "values"}])
        plan = preview(body, self.engine)
        self.assertIn("not a hard", plan["deadline_semantics"])
        job = self.manager.submit(body)
        try:
            for _ in range(60):
                current = self.manager.get(job["id"])
                if current["cases"][0]["status"] == "cancelling":
                    break
                time.sleep(.03)
            self.assertEqual(current["cases"][0]["status"], "cancelling")
            self.assertEqual(current["cases"][1]["status"], "queued")
            self.assertEqual(len(self.calls), 1)
            self.assertTrue(cancellations)
        finally:
            release.set()
        result = self.finish(job["id"])
        self.assertEqual(result["cases"][0]["status"], "timeout")
        self.assertIsNone(result["cases"][0]["quality"])
        self.assertEqual(result["cases"][1]["status"], "completed")

    def test_repeated_http_reproduction_uses_distinct_fresh_attempt_directories(self):
        engine = Engine(Path(self.temp.name) / "http", data_loader=lambda _: copy.deepcopy(self.payload),
                        evaluation_loader=lambda _: copy.deepcopy(self.evaluation))
        self.addCleanup(engine.close)
        with patch("api.engine.capabilities", side_effect=lambda dataset_id=None: test_capabilities()):
            run = engine.submit(RunRequest(scenario_id="catalog-matching", operation="search", level="row",
                                           record_id="A1", recipe_ids=["tfidf"]), wait=True)
        self.assertEqual(run["status"], "completed", run["errors"])
        bundle = export_run_bundle(run, include_data=True, data_loader=engine.data_loader, evaluation_loader=engine.evaluation_loader)
        destinations = []
        def reproduce(value, *, artifact_root):
            destinations.append(artifact_root)
            return {"matched": True, "bundle_id": value.bundle_id}
        with patch("api.main.reproduce_bundle", side_effect=reproduce):
            with TestClient(create_app(engine)) as client:
                for _ in range(2):
                    response = client.post("/api/experiments/reproduce", json=bundle)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertTrue(response.json()["matched"])
        self.assertEqual(len(destinations), 2)
        self.assertNotEqual(destinations[0], destinations[1])
        self.assertTrue(all(path.parent == engine.artifact_root / "reproductions" for path in destinations))


if __name__ == "__main__":
    unittest.main()
