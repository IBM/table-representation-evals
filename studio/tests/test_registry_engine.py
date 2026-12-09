"""Registry integration checks use small, explicitly synthetic task fixtures."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from api.engine import Engine, ReplayConflict
from api.models import RunRequest
from studio_data import registry
from test_api import fixture, test_capabilities


class RegistryEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.authored = json.loads(registry.REGISTRY_PATH.read_text())
        self.registry_path = self.root / "registry.json"
        self.write_registry()
        for name, value in (("REGISTRY_PATH", self.registry_path),
                            ("LOCAL_REGISTRY_PATH", self.root / "local-registry.json")):
            patcher = patch.object(registry, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("api.engine.capabilities", test_capabilities)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.loads = []
        self.payloads = {sid: fixture(sid) for sid in
                         ("grounded-analytics", "catalog-matching", "prediction-readiness")}
        self.evaluations = {
            "grounded-analytics": {"relevance": {"q1": {"table": ["orders"]}}},
            "catalog-matching": {"pairs": [
                {"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"},
                {"left_id": "A1", "right_id": "B2", "label": 0, "split": "test"},
            ]},
            "prediction-readiness": {},
        }
        self.engine = Engine(
            self.root / "runs", data_loader=self.load_data,
            evaluation_loader=lambda sid: self.evaluations[registry.dataset_id(sid)],
        )
        self.addCleanup(self.engine.close)

    def write_registry(self):
        self.registry_path.write_text(json.dumps(self.authored))

    def load_data(self, scenario_id):
        self.loads.append(scenario_id)
        return self.payloads[registry.dataset_id(scenario_id)]

    def add_alias(self, source_id, alias_id):
        source = next(item for item in self.authored["scenarios"] if item["id"] == source_id)
        alias = copy.deepcopy(source)
        alias.update(id=alias_id, title="Independent scenario title")
        self.authored["scenarios"].append(alias)
        self.write_registry()
        return alias

    def request(self, **overrides):
        return RunRequest(**{
            "scenario_id": "catalog-matching", "operation": "search", "level": "row",
            "record_id": "A1", "recipe_ids": ["tfidf"], **overrides,
        })

    def assert_same_rankings_and_judgments(self, first, second):
        self.assertEqual(first["status"], "completed")
        self.assertEqual(second["status"], "completed")
        left, right = first["results"][0], second["results"][0]
        self.assertEqual(
            [(row["id"], row["score"], row.get("annotation")) for row in left["ranked_items"]],
            [(row["id"], row["score"], row.get("annotation")) for row in right["ranked_items"]],
        )
        self.assertIsNotNone(left["metrics"], "The alias must preserve annotation binding.")
        self.assertEqual(left["metrics"], right["metrics"])
        self.assertEqual(
            first["evidence"]["tfidf"]["inputs"][0]["corpus_text_hash"],
            second["evidence"]["tfidf"]["inputs"][0]["corpus_text_hash"],
        )

    def test_record_alias_preserves_candidate_ranking_and_pair_annotations(self):
        self.add_alias("catalog-matching", "records-for-review")
        original = self.engine.submit(self.request(), wait=True)
        alias = self.engine.submit(self.request(scenario_id="records-for-review"), wait=True)
        self.assert_same_rankings_and_judgments(original, alias)
        self.assertEqual(
            original["provenance"]["execution_identity"],
            alias["provenance"]["execution_identity"],
        )
        self.assertEqual(alias["scenario_id"], "records-for-review")

    def test_analytics_alias_preserves_example_label_binding(self):
        self.add_alias("grounded-analytics", "find-order-data")
        request = self.request(
            scenario_id="grounded-analytics", level="table", record_id=None,
            example_id="q1", query="customer orders lamp",
        )
        original = self.engine.submit(request, wait=True)
        alias = self.engine.submit(request.model_copy(update={"scenario_id": "find-order-data"}), wait=True)
        self.assert_same_rankings_and_judgments(original, alias)

    def test_unknown_scenario_is_rejected_before_data_loading(self):
        with self.assertRaisesRegex(ValueError, "Unknown scenario"):
            self.engine.submit(self.request(scenario_id="not-registered"), wait=True)
        self.assertEqual(self.loads, [])

    def test_task_rejects_unsupported_operation_and_level(self):
        for change in ({"operation": "compare", "level": "table"}, {"level": "column"}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "not supported"):
                    self.engine.submit(self.request(**change), wait=True)

    def test_omitted_record_level_uses_task_default(self):
        request = RunRequest(scenario_id="catalog-matching", operation="search",
                             record_id="A1", recipe_ids=["tfidf"])
        self.assertNotIn("level", request.model_fields_set)
        run = self.engine.submit(request, wait=True)
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["request"]["level"], "row")
        self.assertIsNotNone(run["results"][0]["metrics"])

    def test_selected_task_protocol_change_rejects_replay_but_keeps_original_trace(self):
        original = self.engine.submit(self.request(), wait=True)
        task_id = registry.get_scenario("catalog-matching")["task_id"]
        task = next(item for item in self.authored["tasks"] if item["id"] == task_id)
        task["version"] = "changed-protocol"
        self.write_registry()
        with self.assertRaisesRegex(ReplayConflict, "task or dataset protocol"):
            self.engine.replay(original["id"], wait=True)
        self.assertEqual(self.engine.store.get(original["id"]), original)

    def test_titles_and_unrelated_scenario_preserve_cache_and_replay(self):
        original = self.engine.submit(self.request(), wait=True)
        scenario = next(item for item in self.authored["scenarios"] if item["id"] == "catalog-matching")
        scenario["title"] = "Revised catalog explanation"
        selected_task = next(item for item in self.authored["tasks"] if item["id"] == scenario["task_id"])
        selected_task["title"] = "Revised task heading"
        self.add_alias("grounded-analytics", "unrelated-discovery-card")
        cached = self.engine.submit(self.request(), wait=True)
        self.assertEqual(cached["execution"], "cached")
        self.assertEqual(cached["cached_from"], original["id"])
        self.assertEqual(cached["provenance"]["content_hash"], original["provenance"]["content_hash"])
        replayed = self.engine.replay(original["id"], wait=True)
        self.assertTrue(replayed["evidence"]["replay"]["task_outputs_equal"])

    def write_calibration(self, request, *, bound=True):
        profile = {"recipes": {
            "tfidf": {"quality": .4, "latency_p95_ms": 2, "direction": "higher"},
            "minilm": {"quality": .8, "latency_p95_ms": 3, "direction": "higher"},
        }}
        if bound:
            profile["calibration_identity"] = self.engine.calibration_identity(request, "fixture-data")
        self.engine.calibration_path.write_text(json.dumps({f"{request.scenario_id}:{request.level}": profile}))

    def calibrated_request(self):
        return self.request(policy="task_aware", recipe_ids=["tfidf", "minilm"])

    def test_calibration_requires_matching_scope_serialization_cutoff_and_binding(self):
        request = self.calibrated_request()
        self.write_calibration(request)
        capabilities = test_capabilities() + [{
            "id": "minilm", "kind": "embedding", "available": True,
            "operations": ["search"], "levels": ["row"],
        }]
        with patch("api.engine.capabilities", return_value=capabilities):
            selected, measured = self.engine._select(request, {}, "fixture-data")
            self.assertEqual(selected, ["minilm"])
            self.assertFalse(measured.get("fallback", False))
            for change in ({"candidate_scope": "cross_source"}, {"serialization": "values"},
                           {"k": 10}, {"table_id": "products"}):
                with self.subTest(change=change):
                    selected, decision = self.engine._select(request.model_copy(update=change), {}, "fixture-data")
                    self.assertEqual(selected, ["tfidf"])
                    self.assertTrue(decision["fallback"])
                    self.assertIsNone(decision["evidence"])
                    self.assertIn("not a measured recommendation", decision["reason"])

    def test_calibration_rejects_task_drift_and_unbound_legacy_profiles(self):
        request = self.calibrated_request()
        self.write_calibration(request)
        capabilities = test_capabilities() + [{
            "id": "minilm", "kind": "embedding", "available": True,
            "operations": ["search"], "levels": ["row"],
        }]
        task_id = registry.get_scenario(request.scenario_id)["task_id"]
        task = next(item for item in self.authored["tasks"] if item["id"] == task_id)
        task["version"] = "changed-protocol"
        self.write_registry()
        with patch("api.engine.capabilities", return_value=capabilities):
            selected, decision = self.engine._select(request, {}, "fixture-data")
            self.assertEqual(selected, ["tfidf"])
            self.assertTrue(decision["fallback"])
            self.write_calibration(request, bound=False)
            _, legacy = self.engine._select(request, {}, "fixture-data")
            self.assertTrue(legacy["fallback"])


if __name__ == "__main__":
    unittest.main()
