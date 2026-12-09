"""Paired-case, label-policy and identity guards for constructed comparisons."""
import copy
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from api.engine import evaluation_for_request
from api.experiments import BatchRequest, ExperimentManager, preview
from api import retrieval
from studio_data import registry


class ControlledComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.calls = []
        self.payloads = {}
        spec = {"title": "Test-only constructed records", "missing_brand_rate": 0., "format_variation": 0.,
                "typo_rate": 0., "label_policy": "preserves", "seed": 19, "entity_count": 20}
        for sid, changes in (("base", {}), ("noise", {"missing_brand_rate": .5}), ("invalid", {"label_policy": "invalidates"})):
            generation = {"family_id": "same-latent-family", "oracle_id": "test-oracle", "spec": dict(spec, **changes),
                          "label_policy": changes.get("label_policy", "preserves"), "candidate_policy": "same_partition_cross_source",
                          "base_case_ids": {"train": [], "valid": ["A3"], "test": ["A1", "A2"]},
                          "unmatched_case_ids": {"train": [], "valid": [], "test": ["A2"]}}
            self.payloads[sid] = {"metadata": {"generation": generation}, "tables": [{"id": sid + ".records",
                "columns": [{"id": "title", "name": "Title"}], "rows": [
                    {"id": key, "values": {"title": key}, "source": {"side": key[0]}}
                    for key in ("A1", "A2", "A3", "B1", "B2")]}]}
        self.evaluations = {sid: {"pairs": [] if sid == "invalid" else [{"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"}]} for sid in self.payloads}
        task = registry.get_task("record-retrieval")
        self.origin = "synthetic_constructed"
        self.modes = {sid: "exploration" if sid == "invalid" else "annotated" for sid in self.payloads}
        for target, options in (
            ("api.experiments.registry.task_for_scenario", {"return_value": task}),
            ("api.experiments.registry.get_scenario", {"side_effect": lambda sid: {"default_request": {"evaluation_mode": self.modes[sid]}}}),
            ("api.experiments.registry.dataset_id", {"side_effect": lambda sid: sid}),
            ("api.experiments.registry.get_dataset", {"side_effect": lambda sid: {"id": sid, "version": "1", "origin": self.origin}}),
            ("api.experiments.registry.execution_identity", {"side_effect": lambda sid: {"task_id": "record-retrieval", "dataset_id": sid}}),
            ("api.experiments.registry.validate_request", {"return_value": None}),
            ("api.experiments.capabilities", {"return_value": [{"id": "tfidf", "operations": ["search"], "levels": ["row"], "available": True}]}),
        ):
            context = patch(target, **options); context.start(); self.addCleanup(context.stop)
        outer = self
        class Engine:
            artifact_root = Path(outer.temp.name)
            _code = {"source_hash": "test"}
            _benchmark = {"source_hash": "test"}
            data_loader = staticmethod(lambda sid: copy.deepcopy(outer.payloads[sid]))
            evaluation_loader = staticmethod(lambda sid: copy.deepcopy(outer.evaluations[sid]))
            _assert_runtime_unchanged = staticmethod(lambda: None)
            _normalize = staticmethod(lambda request, payload: request)
            _identities = staticmethod(lambda recipes, operation, dataset_id: {rid: {"id": rid} for rid in recipes})
            cancel = staticmethod(lambda identifier: None)
            def submit(self, request, force=False):
                outer.calls.append(request)
                payload = self.data_loader(request.scenario_id)
                effective = ({"available": False, "reason": "Exploration withholds task annotations and quality metrics."}
                             if request.evaluation_mode == "exploration" else self.evaluation_loader(request.scenario_id))
                return {"id": f"run-{len(outer.calls)}", "status": "completed", "execution": "computed", "request": request.model_dump(),
                        "provenance": {"data_hash": retrieval.digest({"tables": payload["tables"], "metadata": payload["metadata"]}),
                            "evaluation_hash": retrieval.digest(evaluation_for_request(request, effective)),
                            "execution_identity": registry.execution_identity(request.scenario_id),
                            "recipe_identity": self._identities(request.recipe_ids, request.operation, request.scenario_id)},
                        "results": [{"status": "completed", "level": "row", "metrics": {"map": .5 if request.scenario_id == "noise" else 1},
                                     "ranked_items": [{"id": "B1"}]}]}
        self.engine = Engine()
        self.manager = ExperimentManager(self.engine)
        self.addCleanup(self.manager.close)

    def body(self, **changes):
        value = {"scenario_id": "base", "recipe_ids": ["tfidf"], "robustness": True, "limit": 2,
                 "variants": [{"id": "baseline", "candidate_scope": "cross_source"},
                              {"id": "missing", "scenario_id": "noise", "candidate_scope": "cross_source"},
                              {"id": "broken", "scenario_id": "invalid", "candidate_scope": "cross_source"}]}
        return BatchRequest(**dict(value, **changes))

    def finish(self, identifier):
        for _ in range(100):
            value = self.manager.get(identifier)
            if value["status"] not in {"queued", "running"}:
                return value
            time.sleep(.01)
        self.fail("Comparison did not complete")

    def test_paired_quality_excludes_unmatched_and_invalidated_truth(self):
        plan = preview(self.body(), self.engine)
        result = self.finish(self.manager.submit(self.body(), plan["preview_id"])["id"])
        self.assertEqual(result["coverage"], {"planned": 6, "scored": 2, "statuses": {"completed": 6}})
        noisy, invalid = result["robustness_pairs"]
        self.assertEqual((noisy["paired"], noisy["excluded"], noisy["unmatched"], noisy["mean_quality_delta"]), (1, 1, 1, -.5))
        self.assertEqual((invalid["paired"], invalid["excluded"], invalid["mean_quality_delta"]), (0, 2, None))
        self.assertIsNone(invalid["confidence_interval"])
        self.assertTrue(all(call.evaluation_mode == "exploration" for call in self.calls if call.scenario_id == "invalid"))
        self.assertTrue(all(call.table_id is None for call in self.calls))
        self.assertEqual([call.record_id for call in self.calls], ["A1", "A2"] * 3)
        self.assertTrue(all(cell["quality"] is None for cell in result["cases"] if cell["case_id"] == "A2" or cell["variant_id"] == "broken"))

    def test_rejects_incompatible_families_case_sets_real_data_and_confounded_changes(self):
        base = copy.deepcopy(self.payloads)
        for key, value in (("family_id", "different"), ("oracle_id", "different"), ("base_case_ids", {"test": ["A1"]})):
            self.payloads = copy.deepcopy(base)
            self.payloads["noise"]["metadata"]["generation"][key] = value
            with self.assertRaisesRegex(ValueError, "family"):
                preview(self.body(), self.engine)
        self.payloads = copy.deepcopy(base)
        self.payloads["noise"]["metadata"]["generation"]["spec"]["typo_rate"] = .2
        with self.assertRaisesRegex(ValueError, "exactly one"):
            preview(self.body(), self.engine)
        self.payloads = base
        with self.assertRaisesRegex(ValueError, "partition"):
            preview(self.body(fixed_case_ids=["A3"]), self.engine)
        self.origin = "real_imported"
        with self.assertRaisesRegex(ValueError, "constructed"):
            preview(self.body(), self.engine)

    def test_changed_variant_after_queue_fails_only_its_cells_and_retains_denominators(self):
        entered, release = threading.Event(), threading.Event()
        def hold():
            entered.set(); release.wait(3)
        self.manager.executor.submit(hold)
        self.assertTrue(entered.wait(1))
        job = self.manager.submit(self.body())
        self.payloads["noise"]["tables"][0]["rows"][0]["values"]["title"] = "Changed after review"
        with self.assertLogs("api.experiments", level="ERROR"):
            release.set()
            result = self.finish(job["id"])
        self.assertEqual(result["coverage"]["planned"], 6)
        self.assertEqual(result["coverage"]["statuses"], {"completed": 4, "failed": 2})
        self.assertEqual(result["robustness_pairs"][0]["paired"], 0)
        self.assertEqual(result["robustness_pairs"][0]["excluded"], 2)
        self.assertFalse(any(call.scenario_id == "noise" for call in self.calls))

    def test_robustness_bounds_reject_implicit_dataset_changes(self):
        with self.assertRaisesRegex(ValueError, "controlled robustness"):
            self.body(robustness=False)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.body(fixed_case_ids=["A1", "A1"])
        with self.assertRaisesRegex(ValueError, "128"):
            self.body(limit=32, recipe_ids=["tfidf", "minilm"])
        value = self.body().model_dump()
        value["variants"][1]["k"] = 10
        with self.assertRaisesRegex(ValueError, "fixed"):
            preview(BatchRequest(**value), self.engine)

    def test_exploration_scenarios_cannot_gain_identity_quality_through_robustness(self):
        for sid in ("base", "noise"):
            with self.subTest(scenario=sid):
                self.modes[sid] = "exploration"
                with self.assertRaisesRegex(ValueError, "exploration"):
                    preview(self.body(), self.engine)
                self.modes[sid] = "annotated"
        self.assertFalse(self.calls)


class RobustnessHTTPTests(unittest.TestCase):
    def test_unsaved_exploration_plan_is_rejected_before_generation(self):
        from fastapi import FastAPI
        from api.robustness import router
        application = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False})
        application.include_router(router)
        body = {"scenario_id": "catalog-matching", "recipe_ids": ["tfidf"],
                "evaluation_mode": "exploration", "variants": [{"control": "missing_brand_rate", "value": .5}]}
        with TestClient(application) as client, patch("api.robustness.preview_robustness") as generate:
            response = client.post("/api/generation/robustness/preview", json=body)
        self.assertEqual(response.status_code, 422)
        self.assertIn("identity", response.text)
        generate.assert_not_called()

    def test_generator_availability_and_review_errors_are_actionable_http_responses(self):
        from api.engine import Engine
        from api.main import create_app
        with tempfile.TemporaryDirectory() as directory:
            engine = Engine(Path(directory))
            with TestClient(create_app(engine)) as client:
                body = {"scenario_id": "catalog-matching", "recipe_ids": ["tfidf"],
                        "variants": [{"control": "missing_brand_rate", "value": .5}]}
                with patch("api.robustness.preview_robustness", side_effect=RuntimeError("The local generator is busy; retry.")):
                    result = client.post("/api/generation/robustness/preview", json=body)
                    self.assertEqual(result.status_code, 409)
                    self.assertIn("busy", result.json()["detail"])
                with patch("api.robustness.start_robustness", side_effect=ValueError("Review changed; preview again.")):
                    result = client.post("/api/generation/robustness/start", json={"spec": body, "expected_preview_id": "0" * 64})
                    self.assertEqual(result.status_code, 422)
                    self.assertIn("preview", result.json()["detail"])


if __name__ == "__main__":
    unittest.main()
