"""Meaningful backend controls using explicitly synthetic test fixtures."""

import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

from fastapi.testclient import TestClient

from api import data, retrieval, transforms
from api.engine import Engine, ReplayConflict
from api.main import create_app
from api.models import RunRequest


def fixture(scenario="grounded-analytics"):
    orders = {"id": "orders", "name": "Customer orders", "columns": [{"id": "customer", "name": "Customer", "type": "text"},
              {"id": "item", "name": "Item", "type": "text"}, {"id": "quantity", "name": "Quantity", "type": "integer"}],
              "rows": [{"id": "o1", "values": {"customer": "Asha", "item": "lamp", "quantity": 1}},
                       {"id": "o2", "values": {"customer": "Ben", "item": "chair", "quantity": 2}},
                       {"id": "o3", "values": {"customer": "Asha", "item": "chair", "quantity": 1}},
                       {"id": "o4", "values": {"customer": "Cora", "item": "lamp", "quantity": 3}}]}
    inventory = {"id": "inventory", "name": "Warehouse inventory", "columns": [{"id": "sku"}, {"id": "stock"}],
                 "rows": [{"id": "s1", "values": {"sku": "lamp", "stock": 12}}, {"id": "s2", "values": {"sku": "chair", "stock": 7}}]}
    payload = {"metadata": {"name": "Synthetic test fixture", "dataset": "test-only", "sha256": "fixture"},
               "tables": [orders, inventory], "examples": [{"id": "q1", "title": "Order items", "query": "customer orders lamp", "table_id": "orders"}]}
    if scenario == "catalog-matching":
        payload["tables"] = [{"id": "products", "name": "Test products", "columns": [{"id": "name"}, {"id": "capacity"}], "rows": [
            {"id": "A1", "source": "A", "values": {"name": "Arc player mini", "capacity": "32 GB"}},
            {"id": "B1", "source": "B", "values": {"name": "Arc mini player", "capacity": "32 GB"}},
            {"id": "B2", "source": "B", "values": {"name": "Arc player mini", "capacity": "64 GB"}},
            {"id": "A2", "source": "A", "values": {"name": "Other headphones", "capacity": "not applicable"}},
        ]}]
        payload["examples"] = [{"id": "pair1", "title": "Test product", "record_id": "A1", "table_id": "products"}]
    if scenario == "prediction-readiness":
        payload["metadata"].update(target="price", unit="USD")
        payload["tables"] = [{"id": "features", "name": "Test features", "columns": [{"id": "size", "type": "number"}],
                              "rows": [{"id": "test-1", "values": {"size": 2.0}}]}]
        payload["examples"] = []
    return payload


def test_capabilities(dataset_id=None):
    return [
        {"id": "tfidf", "label": "TF-IDF", "kind": "lexical", "operations": ["search", "compare"], "levels": ["table", "column", "cell", "row", "workflow"], "available": True},
        {"id": "exact", "label": "Exact", "kind": "exact", "operations": ["compare"], "levels": ["table"], "available": True},
        {"id": "test-predictor", "label": "Test predictor", "kind": "predictor", "operations": ["predict"], "levels": ["row"], "available": True},
    ]


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.payloads = {sid: fixture(sid) for sid in ("grounded-analytics", "catalog-matching", "prediction-readiness")}
        self.evaluations = {
            "grounded-analytics": {"relevance": {"q1": {"table": ["orders"], "column": ["orders::item"]}}},
            "catalog-matching": {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"},
                                           {"left_id": "A1", "right_id": "B2", "label": 0, "split": "test"}]},
            "prediction-readiness": {},
        }
        patcher = patch("api.engine.capabilities", test_capabilities)
        patcher.start()
        self.addCleanup(patcher.stop)
        def load_fixture(sid):
            if sid not in self.payloads:
                raise data.DataUnavailable("No prepared fixture for this registered dataset.")
            return self.payloads[sid]
        self.engine = Engine(Path(self.temp.name), data_loader=load_fixture, evaluation_loader=lambda sid: self.evaluations.get(sid, {"available": False}))
        self.addCleanup(self.engine.close)

    def request(self, **kwargs):
        return RunRequest(**dict({"scenario_id": "grounded-analytics", "operation": "search", "recipe_ids": ["tfidf"], "query": "customer lamp orders", "level": "table"}, **kwargs))

    def test_cache_uses_input_and_data_identity(self):
        original = self.engine.submit(self.request(), wait=True)
        cached = self.engine.submit(self.request(), wait=True)
        self.assertEqual(original["status"], "completed")
        self.assertEqual(cached["execution"], "cached")
        self.assertNotEqual(cached["id"], original["id"])
        self.assertEqual(cached["cached_from"], original["id"])
        edited = self.engine.submit(self.request(query="warehouse stock"), wait=True)
        self.assertEqual(edited["execution"], "computed")
        self.payloads["grounded-analytics"]["tables"][0]["rows"][0]["values"]["item"] = "desk"
        changed_data = self.engine.submit(self.request(), wait=True)
        self.assertEqual(changed_data["execution"], "computed")
        self.assertNotEqual(changed_data["provenance"]["data_hash"], original["provenance"]["data_hash"])

    def test_gold_labels_do_not_change_candidate_inputs_or_rankings(self):
        request = self.request(scenario_id="catalog-matching", level="row", record_id="A1", query="")
        first = self.engine.submit(request, wait=True)
        self.evaluations["catalog-matching"]["pairs"] = [{"left_id": "A1", "right_id": "B2", "label": 1}]
        changed_labels = self.engine.submit(request, wait=True)
        a, b = first["results"][0], changed_labels["results"][0]
        self.assertEqual([(r["id"], r["score"]) for r in a["ranked_items"]], [(r["id"], r["score"]) for r in b["ranked_items"]])
        self.assertEqual(first["evidence"]["tfidf"]["inputs"][0]["corpus_text_hash"], changed_labels["evidence"]["tfidf"]["inputs"][0]["corpus_text_hash"])
        self.assertNotIn("A1", [r["id"] for r in a["ranked_items"]])
        self.assertNotEqual([r["annotation"] for r in a["ranked_items"]], [r["annotation"] for r in b["ranked_items"]])

    def test_value_index_contains_only_actual_column_values(self):
        self.evaluations["grounded-analytics"]["relevance"] = {"q1": {"cell": ["fabricated-gold-value"]}}
        run = self.engine.submit(self.request(level="cell", query="fabricated-gold-value", example_id="q1"), wait=True)
        self.assertEqual(run["status"], "completed")
        source_values = {(t["id"], c["id"], str(r["values"].get(c["id"]))) for t in self.payloads["grounded-analytics"]["tables"] for c in t["columns"] for r in t["rows"]}
        for item in run["results"][0]["ranked_items"]:
            self.assertIn((item["table_id"], item["column_id"], str(item["value"])), source_values)

    def test_replay_recomputes_and_rejects_data_drift(self):
        original = self.engine.submit(self.request(), wait=True)
        replay = self.engine.replay(original["id"], wait=True)
        self.assertEqual(replay["execution"], "computed")
        self.assertTrue(replay["evidence"]["replay"]["task_outputs_equal"])
        self.payloads["grounded-analytics"]["metadata"]["sha256"] = "changed"
        with self.assertRaises(ReplayConflict):
            self.engine.replay(original["id"], wait=True)

    def test_replay_rejects_changed_evaluation_labels(self):
        original = self.engine.submit(self.request(), wait=True)
        self.evaluations["grounded-analytics"]["relevance"]["q1"]["table"] = ["inventory"]
        with self.assertRaisesRegex(ReplayConflict, "annotations"):
            self.engine.replay(original["id"], wait=True)

    def test_cross_source_filter_and_unknown_labels_are_explicit(self):
        for row in self.payloads["catalog-matching"]["tables"][0]["rows"]:
            row["source"] = {"side": row["source"], "original_id": row["id"]}
        run = self.engine.submit(self.request(scenario_id="catalog-matching", query="", record_id="A1", candidate_scope="cross_source", level="row"), wait=True)
        result = run["results"][0]
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual({r["source"]["side"] for r in result["ranked_items"]}, {"B"})
        unannotated = self.engine.submit(self.request(scenario_id="catalog-matching", query="unknown product", record_id=None, level="row"), wait=True)
        self.assertIsNone(unannotated["results"][0]["metrics"])

    def test_prediction_target_in_input_or_override_is_rejected(self):
        request = self.request(scenario_id="prediction-readiness", operation="predict", level="row", recipe_ids=["test-predictor"], record_id="test-1", feature_overrides={"price": 9})
        with self.assertRaisesRegex(ValueError, "never the target"):
            self.engine.submit(request, wait=True)
        leaking = self.payloads["prediction-readiness"]["tables"][0]
        leaking["columns"].append({"id": "price"})
        leaking["rows"][0]["values"]["price"] = 10
        with self.assertRaisesRegex(ValueError, "contains its target"):
            self.engine.submit(request.model_copy(update={"feature_overrides": {}}), wait=True)

    def test_what_if_has_no_observed_truth_or_per_record_error(self):
        calls = []
        def predict(record_id, recipe_ids, feature_overrides, *, dataset_id="prediction-readiness"):
            calls.append(feature_overrides)
            return [{"recipe_id": "test-predictor", "prediction": 12.0, "actual": 10.0, "error": 2.0, "absolute_error": 2.0, "metrics": {"rmse": 3.0}}]
        with patch("api.engine.prediction_module", return_value=types.SimpleNamespace(predict=predict)):
            run = self.engine.submit(self.request(scenario_id="prediction-readiness", operation="predict", level="row", recipe_ids=["test-predictor"], record_id="test-1", feature_overrides={"size": 4.0}), wait=True)
        result = run["results"][0]
        self.assertTrue(result["what_if"])
        self.assertIsNone(result["actual"])
        self.assertIsNone(result["error"])
        self.assertIsNone(result["absolute_error"])
        self.assertEqual(calls, [{"size": 4.0}])
        self.assertEqual(result["metrics"], {"rmse": 3.0})

    def test_cancellation_is_cooperative_and_no_fake_result_is_returned(self):
        entered, release = threading.Event(), threading.Event()
        original_search = self.engine._search
        def slow_search(*args):
            entered.set()
            release.wait(5)
            return original_search(*args)
        with patch.object(self.engine, "_search", slow_search):
            run = self.engine.submit(self.request(), wait=False)
            self.assertTrue(entered.wait(5))
            self.engine.cancel(run["id"])
            release.set()
            for _ in range(100):
                current = self.engine.store.get(run["id"])
                if current["status"] == "cancelled":
                    break
                time.sleep(0.02)
            self.assertEqual(current["status"], "cancelled")
            self.assertFalse(current["results"])

    def test_task_aware_fallback_is_disclosed(self):
        run = self.engine.submit(self.request(policy="task_aware"), wait=True)
        self.assertTrue(run["selection"]["fallback"])
        self.assertIn("not a measured recommendation", run["selection"]["reason"])

    def test_measured_budget_filters_recipes_and_refuses_infeasible_budget(self):
        registry = test_capabilities() + [{"id": "minilm", "label": "MiniLM", "kind": "embedding", "operations": ["search"], "levels": ["table"], "available": True}]
        request = self.request(policy="task_aware", recipe_ids=["tfidf", "minilm"], budget_ms=5)
        self.engine.calibration_path.write_text(json.dumps({"grounded-analytics:table": {
            "calibration_identity": self.engine.calibration_identity(request, "test"), "recipes": {
            "tfidf": {"quality": .4, "latency_p95_ms": 2, "direction": "higher"},
            "minilm": {"quality": .8, "latency_p95_ms": 20, "direction": "higher"},
        }}}))
        with patch("api.engine.capabilities", return_value=registry):
            selected, decision = self.engine._select(request, {}, "test")
            self.assertEqual(selected, ["tfidf"])
            self.assertTrue(decision["budget_verified"])
            selected, _ = self.engine._select(request.model_copy(update={"budget_ms": 50}), {}, "test")
            self.assertEqual(selected, ["minilm"])
            with self.assertRaisesRegex(ValueError, "No measured recipe"):
                self.engine._select(request.model_copy(update={"budget_ms": 1}), {}, "test")

    def test_planned_workflow_executes_each_level_and_records_candidate_transfer(self):
        request = self.request(level="workflow", policy="task_aware", budget_ms=10)
        payload = self.payloads[request.scenario_id]
        data_hash = retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})})
        profiles = {f"grounded-analytics:{level}": {
                    "calibration_identity": self.engine.calibration_identity(request.model_copy(update={"level": level}), data_hash),
                    "recipes": {"tfidf": {"quality": .5, "latency_p95_ms": 1, "direction": "higher"}}}
                    for level in ("table", "column", "cell")}
        self.engine.calibration_path.write_text(json.dumps(profiles))
        run = self.engine.submit(request, wait=True)
        self.assertEqual(run["status"], "completed")
        self.assertEqual([r["level"] for r in run["results"]], ["table", "column", "cell"])
        self.assertEqual(len(run["selection"]["operator_plan"]), 3)
        self.assertTrue(run["selection"]["operator_plan"][1]["scope_transfer"])
        self.assertEqual(run["progress"]["completed"], 3)
        selected = run["results"][0]["ranked_items"][0]["table_id"]
        for result in run["results"][1:]:
            self.assertEqual(result["candidate_scope"]["tables"], [selected])
        self.assertIn("not a claim", run["selection"]["scope_warning"])

    def test_edited_query_does_not_inherit_example_labels(self):
        run = self.engine.submit(self.request(query="warehouse stock", example_id="q1"), wait=True)
        self.assertIsNone(run["results"][0]["metrics"])

    def test_http_validation_and_export(self):
        with TestClient(create_app(self.engine)) as client:
            invalid = client.post("/api/runs", json={"scenario_id": "grounded-analytics", "operation": "search", "k": 5000})
            self.assertEqual(invalid.status_code, 422)
            valid = client.post("/api/runs?wait=true", json=self.request().model_dump())
            self.assertEqual(valid.status_code, 200)
            result = valid.json()
            export = client.get(f'/api/runs/{result["id"]}/export')
            self.assertEqual(export.json()["provenance"], result["provenance"])
            self.assertIn("attachment", export.headers["content-disposition"])
            self.assertEqual(client.get("/api/runs/missing").status_code, 404)

    def test_unavailable_http_responses_keep_exception_details_in_server_logs(self):
        private_detail = "Cannot read /private/studio/credentials.json: private-test-token"
        def unavailable(scenario_id):
            raise data.DataUnavailable(private_detail)
        self.engine.data_loader = unavailable
        with patch("api.main.capabilities", test_capabilities), TestClient(create_app(self.engine)) as client:
            with self.assertLogs("api.main", level="WARNING") as diagnostics:
                health = client.get("/api/health")
                scenarios = client.get("/api/scenarios")
                detail = client.get("/api/scenarios/grounded-analytics")
                run = client.post("/api/runs", json=self.request().model_dump())
            self.assertEqual(health.status_code, 200)
            self.assertTrue(all(value["status"] == "unavailable" for value in health.json()["data_status"].values()))
            self.assertEqual(scenarios.status_code, 200)
            self.assertTrue(all(item["data_status"] == "unavailable" for item in scenarios.json()["scenarios"]))
            for response in (detail, run):
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["status"], "unavailable")
            for response in (health, scenarios, detail, run):
                self.assertNotIn(private_detail, response.text)
                self.assertIn("Studio server log", response.text)
            self.assertIn(private_detail, "\n".join(diagnostics.output))

    def test_capability_http_responses_hide_nested_and_caught_exception_details(self):
        private_detail = "Cannot read /private/studio/checkpoint: private-test-token"
        for encoder_failure in (True, False):
            with self.subTest(encoder_failure=encoder_failure):
                encoder_result = {"side_effect": RuntimeError(private_detail)} if encoder_failure else {
                    "return_value": [{"id": "minilm", "available": False, "reason": private_detail}]}
                with patch("workers.encoders.available_recipes", **encoder_result), \
                     patch("workers.structural.recipe_metadata", return_value={"available": False}), \
                     patch("api.engine.prediction_module", side_effect=FileNotFoundError(private_detail)), \
                     TestClient(create_app(self.engine)) as client:
                    with self.assertLogs("api.engine", level="WARNING") as diagnostics:
                        health = client.get("/api/health")
                        capabilities = client.get("/api/capabilities")
                for response in (health, capabilities):
                    self.assertEqual(response.status_code, 200)
                    self.assertNotIn("/private/studio", response.text)
                    self.assertNotIn("private-test-token", response.text)
                    self.assertIn("Studio server log", response.text)
                unavailable = [item for item in capabilities.json()["recipes"] if item["id"] in {"minilm", "raw-xgb", "minilm-xgb", "tabdpt"}]
                self.assertEqual(len(unavailable), 4)
                self.assertTrue(all(not item["available"] and item["reason"] for item in unavailable))
                self.assertIn(private_detail, "\n".join(diagnostics.output))

    def test_runtime_conflicts_keep_exception_details_out_of_http_responses(self):
        private_detail = "Cannot verify /private/studio/source: private-test-token"
        with patch("api.main.capabilities", test_capabilities), TestClient(create_app(self.engine)) as client:
            with patch.object(self.engine, "_assert_runtime_unchanged", side_effect=ReplayConflict(private_detail)), \
                 self.assertLogs("api.main", level="WARNING") as diagnostics:
                health = client.get("/api/health")
                run = client.post("/api/runs", json=self.request().model_dump())
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["runtime_integrity"]["status"], "restart_required")
            self.assertEqual(run.status_code, 409)
            for response in (health, run):
                self.assertNotIn("/private/studio", response.text)
                self.assertNotIn("private-test-token", response.text)
                self.assertIn("Studio server log", response.text)
            self.assertIn(private_detail, "\n".join(diagnostics.output))


class TransformTests(unittest.TestCase):
    def test_reordering_preserves_typed_duplicate_records(self):
        table = fixture()["tables"][0]
        table["rows"].append(copy.deepcopy(table["rows"][0]))
        table["rows"][-1]["id"] = "duplicate"
        for kind in ("rows", "columns"):
            changed, _ = transforms.apply(table, kind, 19)
            self.assertEqual(transforms.canonical(table), transforms.canonical(changed))
        changed = copy.deepcopy(table)
        changed["rows"][0]["values"]["quantity"] = "1"
        self.assertNotEqual(transforms.canonical(table), transforms.canonical(changed))

    def test_shuffling_changes_relation_but_preserves_column_collections(self):
        table = fixture()["tables"][0]
        changed, info = transforms.apply(table, "shuffle", 19, "item")
        self.assertNotEqual(transforms.canonical(table), transforms.canonical(changed))
        self.assertEqual(transforms.column_multisets(table), transforms.column_multisets(changed))
        self.assertGreater(info["changed_cells"], 0)
        self.assertEqual([r["id"] for r in table["rows"]], [r["id"] for r in changed["rows"]])

    def test_witness_binds_values_and_does_not_execute_supplied_sql(self):
        table = fixture()["tables"][0]
        result = transforms.witness_comparison(table, table, {"filters": [{"column_id": "customer", "value": "' OR 1=1 --"}]})
        self.assertEqual(result["before_count"], 0)
        self.assertEqual(result["query"], 'SELECT COUNT(*) FROM "records" WHERE "customer" = ?')
        with self.assertRaises(ValueError):
            transforms.count_query(table, {"filters": [{"column_id": "absent", "value": 1}]})

    def test_constant_column_cannot_be_silent_negative(self):
        table = fixture()["tables"][0]
        for row in table["rows"]:
            row["values"]["item"] = "same"
        with self.assertRaisesRegex(ValueError, "cannot produce"):
            transforms.apply(table, "shuffle", 19, "item")


class PersistentIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.clear_memory()

    def tearDown(self):
        self.clear_memory()

    def clear_memory(self):
        retrieval._indexes.clear()
        retrieval._embedding_documents.clear()
        retrieval._loaded_document_stores.clear()

    def test_tfidf_survives_memory_reset_with_identical_query_scores(self):
        texts = ["lamp for Asha", "chair for Ben", "chair for Cora"]
        first, _, _ = retrieval._index(texts, "tfidf", retrieval.recipe_metadata("tfidf"), self.root)
        expected = (first["vectorizer"].transform(["lamp Asha"]) @ first["matrix"].T).toarray()
        self.clear_memory()
        restored, reused, _ = retrieval._index(texts, "tfidf", retrieval.recipe_metadata("tfidf"), self.root)
        actual = (restored["vectorizer"].transform(["lamp Asha"]) @ restored["matrix"].T).toarray()
        self.assertTrue(reused)
        np.testing.assert_array_equal(actual, expected)

    def test_neural_documents_survive_memory_reset_without_reencoding(self):
        identity = {"id": "test-encoder", "revision": "test", "dimension": 2}
        encoded = {"embeddings": np.asarray([[1, 0], [0, 1]], dtype=np.float32),
                   "metadata": {"inputs": [{"serialized_text": "a", "model_visible_tokens": ["a"]}, {"serialized_text": "b", "model_visible_tokens": ["b"]}]}}
        with patch("workers.encoders.encode_texts", return_value=encoded):
            first, _, _ = retrieval._index(["a", "b"], "test-encoder", identity, self.root)
        self.clear_memory()
        with patch("workers.encoders.encode_texts", side_effect=AssertionError("Should restore cached documents")):
            restored, _, _ = retrieval._index(["b", "a"], "test-encoder", identity, self.root)
        np.testing.assert_array_equal(restored["matrix"], first["matrix"][[1, 0]])
        self.assertEqual(restored["metadata"]["disk_restored_document_count"], 2)
        self.assertEqual(restored["metadata"]["newly_encoded_count"], 0)

    def test_encoder_implementation_change_rebuilds_persistent_vectors(self):
        specs = {"test-encoder": {"dimension": 2, "label": "Test encoder"}}
        first_vectors = {"embeddings": np.asarray([[1, 0]], dtype=np.float32),
                         "metadata": {"inputs": [{"serialized_text": "a"}]}}
        new_vectors = {"embeddings": np.asarray([[0, 1]], dtype=np.float32),
                       "metadata": {"inputs": [{"serialized_text": "a"}]}}
        with patch("workers.encoders._registry", return_value=specs), patch(
                "workers.encoders._model_path", side_effect=FileNotFoundError("test checkpoint")):
            with patch("workers.encoders.implementation_hash", return_value="encoder-v1"):
                original_identity = retrieval.recipe_metadata("test-encoder")
            with patch("workers.encoders.encode_texts", return_value=first_vectors):
                original, _, _ = retrieval._index(["a"], "test-encoder", original_identity, self.root)
            self.clear_memory()
            with patch("workers.encoders.implementation_hash", return_value="encoder-v2"):
                updated_identity = retrieval.recipe_metadata("test-encoder")
            with patch("workers.encoders.encode_texts", return_value=new_vectors) as encode:
                updated, _, _ = retrieval._index(["a"], "test-encoder", updated_identity, self.root)
        self.assertEqual(encode.call_count, 1)
        self.assertNotEqual(original["key"], updated["key"])
        self.assertNotEqual(original["metadata"]["persistent_cache_key"], updated["metadata"]["persistent_cache_key"])
        np.testing.assert_array_equal(updated["matrix"], new_vectors["embeddings"])

    def test_corrupt_neural_cache_is_rebuilt(self):
        identity = {"id": "test-encoder", "revision": "test", "dimension": 2}
        encoded = {"embeddings": np.asarray([[1, 0]], dtype=np.float32), "metadata": {"inputs": [{"serialized_text": "a"}]}}
        with patch("workers.encoders.encode_texts", return_value=encoded):
            retrieval._index(["a"], "test-encoder", identity, self.root)
        matrix = next((self.root / "indexes").glob("*.npz"))
        matrix.write_bytes(b"corrupt")
        self.clear_memory()
        with patch("workers.encoders.encode_texts", return_value=encoded) as encoder:
            retrieval._index(["a"], "test-encoder", identity, self.root)
        self.assertEqual(encoder.call_count, 1)


if __name__ == "__main__":
    unittest.main()
