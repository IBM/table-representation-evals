"""Constructed labels and lifecycle contracts; fixtures are not model evidence."""

import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from pydantic import ValidationError
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import data, planning, portability, retrieval
from api.engine import Engine
from api.models import RunRequest
from studio_data import generation, registry, store


class GenerationBoundaryTests(unittest.TestCase):
    def setUp(self):
        generation.allow_generations()
        self.addCleanup(generation.allow_generations)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_spec_rejects_unbounded_and_executable_fields(self):
        for changes in ({"entity_count": 1000}, {"entity_count": True}, {"seed": -1}, {"typo_rate": .6},
                        {"missing_brand_rate": float("nan")}, {"template_id": "uploaded.py"}, {"module": "os"}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                generation.GenerationSpec(**changes)

    def test_missing_optional_environment_is_capability_not_server_error(self):
        with patch.object(generation, "generation_python", return_value=self.root / "missing-python"):
            result = generation.generation_capabilities()
        self.assertFalse(result["available"])
        self.assertIn("setup --generation", result["reason"])

    def test_http_generation_diagnostics_do_not_expose_private_runtime_details(self):
        from api.generation import router
        application = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False})
        application.include_router(router)
        private = "/private/source/customer-data.csv: worker exception details"
        with TestClient(application) as client:
            with patch.object(generation, "_worker", side_effect=OSError(private)):
                response = client.get("/api/generation/capabilities")
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["available"])
                self.assertNotIn(private, response.text)
                self.assertIn("server log", response.json()["reason"])
            for endpoint, method, body in (("preview", "preview_generation", {}),
                    ("publish", "publish_generation", {"spec": {}, "expected_fingerprint": "0" * 64})):
                for exception in (OSError(private), RuntimeError(private)):
                    with self.subTest(endpoint=endpoint, exception=type(exception).__name__), \
                            patch("api.generation." + method, side_effect=exception):
                        response = client.post("/api/generation/" + endpoint, json=body)
                        self.assertEqual(response.status_code, 409)
                        self.assertNotIn(private, response.text)
                        self.assertIn("server log", response.json()["detail"])

    def _script(self, content):
        path = self.root / "worker.py"
        path.write_text(content)
        return path

    def test_worker_deadline_and_output_limit_stop_children(self):
        for script, message in (("import time; time.sleep(5)", "deadline"),
                                ("print('x' * 5000000)", "output limit")):
            with self.subTest(message=message), patch.object(generation, "WORKER", self._script(script)), \
                    patch.object(generation, "generation_python", return_value=Path(sys.executable)):
                with self.assertRaisesRegex(RuntimeError, message):
                    generation._worker({}, timeout=.1 if message == "deadline" else 5)
                self.assertFalse(generation._ACTIVE)

    def test_cancel_shutdown_and_busy_guard_apply_to_service_callers(self):
        errors = []
        with patch.object(generation, "WORKER", self._script("import time; time.sleep(10)")), \
                patch.object(generation, "generation_python", return_value=Path(sys.executable)):
            def work():
                try:
                    generation.preview_generation({})
                except Exception as exc:
                    errors.append(exc)
            thread = threading.Thread(target=work)
            thread.start()
            deadline = time.monotonic() + 3
            while not generation._ACTIVE and time.monotonic() < deadline:
                time.sleep(.01)
            with self.assertRaisesRegex(RuntimeError, "busy"):
                generation.preview_generation({})
            generation.stop_generations(closing=True)
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            self.assertFalse(generation._ACTIVE)
            self.assertTrue(errors)
            with self.assertRaisesRegex(RuntimeError, "cancelled|shutting down"):
                generation.preview_generation({})


@unittest.skipUnless(generation.generation_python().is_file(), "optional pinned generation environment absent")
class ConstructedPackageTests(unittest.TestCase):
    def setUp(self):
        generation.allow_generations()
        portability.allow_reproductions()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for owner, key, value in ((registry, "LOCAL_REGISTRY_PATH", self.root / "registry.json"),
                                  (store, "DATA_ROOT", self.root / "data")):
            patcher = patch.object(owner, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.spec = generation.GenerationSpec(entity_count=30, seed=71)

    def publish(self, spec=None):
        preview = generation.preview_generation(spec or self.spec)
        publication = generation.publish_generation(preview["spec"], preview["fingerprint"])
        return preview, publication

    def test_repeat_bytes_variant_cases_and_complete_oracle(self):
        first = generation._build(self.spec)
        repeated = generation._build(self.spec)
        variant = generation._build(self.spec.model_copy(update={"missing_brand_rate": .8, "format_variation": 1.0}))
        self.assertEqual(first["preview"]["fingerprint"], repeated["preview"]["fingerprint"])
        self.assertNotEqual(first["preview"]["fingerprint"], variant["preview"]["fingerprint"])
        self.assertEqual(first["preview"]["lineage"]["family_id"], variant["preview"]["lineage"]["family_id"])
        self.assertEqual(first["preview"]["lineage"]["base_case_ids"], variant["preview"]["lineage"]["base_case_ids"])
        self.assertEqual(first["evaluation"]["pairs"], variant["evaluation"]["pairs"])
        rows = {r["id"]: r for r in first["serving"]["tables"][0]["rows"]}
        oracle = first["oracle"]["record_entities"]
        expected = {(a, b) for a in rows for b in rows if a.startswith("A_") and b.startswith("B_")
                    and rows[a]["partition"] == rows[b]["partition"]}
        actual = {(p["left_id"], p["right_id"]) for p in first["evaluation"]["pairs"]}
        self.assertEqual(expected, actual)
        self.assertEqual(sum(p["label"] for p in first["evaluation"]["pairs"]), 24)
        for pair in first["evaluation"]["pairs"]:
            self.assertEqual(pair["label"], int(oracle[pair["left_id"]] == oracle[pair["right_id"]]))
            self.assertEqual(rows[pair["left_id"]]["partition"], pair["split"])
            self.assertEqual(rows[pair["right_id"]]["partition"], pair["split"])
        for row in rows.values():
            text = retrieval.row_text(row, first["serving"]["tables"][0], "values")
            self.assertNotIn(row["id"], text)
            self.assertNotIn(oracle[row["id"]], text)

    def test_maximum_product_size_keeps_every_pair_within_existing_limits(self):
        built = generation._build(self.spec.model_copy(update={"entity_count": 200}))
        self.assertEqual(built["preview"]["counts"]["labeled_pairs"], 14256)
        self.assertEqual(built["preview"]["label_coverage"]["unknown_pairs"], 0)
        self.assertLess(len(built["import_spec"]["labels"]["csv_text"].encode()), 3_000_000)

    def test_immutable_publish_retry_fingerprint_and_tampering(self):
        preview, publication = self.publish()
        self.assertFalse(publication["already_exists"])
        self.assertTrue(generation.publish_generation(self.spec, preview["fingerprint"])["already_exists"])
        with self.assertRaisesRegex(ValueError, "differs from its preview"):
            generation.publish_generation(self.spec.model_copy(update={"typo_rate": .2}), preview["fingerprint"])
        folder = store.DATA_ROOT / "prepared" / publication["dataset_id"]
        (folder / "evaluation.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "incomplete or changed"):
            generation.publish_generation(self.spec, preview["fingerprint"])

    def test_partition_isolation_and_explicit_unmatched_scoring(self):
        preview, publication = self.publish()
        sid = publication["scenario_id"]
        payload, evaluation = data.load_scenario(sid), data.load_evaluation(sid)
        unmatched = preview["lineage"]["unmatched_case_ids"]["test"][0]
        objects, scope = retrieval.candidates(payload, "row", None, "values", unmatched, "cross_source")
        self.assertEqual(scope["candidate_partition"], "test")
        rows = {r["id"]: r for r in payload["tables"][0]["rows"]}
        self.assertTrue(all(rows[o["id"]]["partition"] == "test" and o["id"].startswith("B_") for o in objects))
        result = {"ranked_items": [{"id": o["id"]} for o in objects], "metrics": None}
        evidence = retrieval.evaluate_ranking(result, evaluation, unmatched, "row", 5)
        self.assertIsNone(result["metrics"])
        self.assertTrue(evidence["unmatched"])
        self.assertTrue(all(r["annotation"] == "negative" for r in result["ranked_items"]))
        with self.assertRaisesRegex(ValueError, "cross-source"):
            retrieval.candidates(payload, "row", None, "values", unmatched, "all")

    def test_invalidating_control_withholds_truth_and_keeps_partition_cases(self):
        base = generation._build(self.spec)
        invalid = generation._build(self.spec.model_copy(update={"label_policy": "invalidates"}))
        self.assertEqual(base["preview"]["lineage"]["family_id"], invalid["preview"]["lineage"]["family_id"])
        self.assertEqual(base["preview"]["lineage"]["base_case_ids"], invalid["preview"]["lineage"]["base_case_ids"])
        self.assertEqual(invalid["evaluation"]["pairs"], [])
        self.assertFalse(invalid["evaluation"]["available"])
        self.assertEqual(invalid["preview"]["lineage"]["label_origin"], "unknown")
        query = invalid["preview"]["lineage"]["base_case_ids"]["test"][0]
        _, scope = retrieval.candidates(invalid["serving"], "row", None, "values", query, "cross_source")
        self.assertEqual(scope["candidate_partition"], "test")

    def test_planner_synthetic_origin_does_not_validate_substitute_goal(self):
        _, publication = self.publish()
        body = {"goal": {"intent_id": "match-records", "record_relation": "substitute"},
                "inputs": {"data_source": "synthetic", "dataset_id": publication["dataset_id"], "source_count": 2},
                "truth": {"labels": "complete"}}
        report = planning.preview_plan(body, recipes=[{"id": "tfidf", "available": True, "operations": ["search"], "levels": ["row"]}])
        self.assertFalse(report["evaluation"]["can_score"])
        self.assertEqual(report["evaluation"]["evidence_scope"], "synthetic_constructed")
        self.assertEqual(report["dataset"]["label_origin"], "oracle")
        self.assertFalse(any(d["id"] == publication["dataset_id"] for d in planning._compatible_datasets("record-retrieval", "own")))

    def test_generated_tfidf_bundle_reproduces_after_original_state_removed(self):
        preview, publication = self.publish()
        engine = Engine(self.root / "original")
        self.addCleanup(engine.close)
        request = RunRequest(scenario_id=publication["scenario_id"], operation="search", level="row",
                             record_id=preview["lineage"]["base_case_ids"]["test"][0], candidate_scope="cross_source",
                             recipe_ids=["tfidf"], evaluation_split="evaluation", k=3)
        run = engine.submit(request, wait=True)
        self.assertEqual(run["status"], "completed", run.get("errors"))
        bundle = portability.export_run_bundle(run, include_data=True)
        engine.close()
        shutil.rmtree(self.root / "original")
        shutil.rmtree(self.root / "data")
        registry.LOCAL_REGISTRY_PATH.unlink()
        self.assertTrue(portability.inspect_bundle(bundle)["can_reproduce"])
        result = portability.reproduce_bundle(bundle, artifact_root=self.root / "fresh", timeout_seconds=60)
        self.assertTrue(result["matched"], result["comparison"])
        self.assertFalse(result["original_database_used"])
        self.assertNotEqual(result["run"]["executor_pid"], os.getpid())

    def test_portable_rejects_invalid_partitions_and_carried_invalid_labels(self):
        base = generation._build(self.spec)
        included = portability.IncludedData(serving=base["serving"], evaluation=base["evaluation"])
        changed = included.model_copy(deep=True)
        changed.serving["tables"][0]["rows"][0]["partition"] = "unknown"
        with self.assertRaisesRegex(ValueError, "partitions"):
            portability._validate_data(changed, "record_retrieval")
        changed = included.model_copy(deep=True)
        changed.serving["metadata"]["generation"]["label_policy"] = "invalidates"
        with self.assertRaisesRegex(ValueError, "cannot include quality"):
            portability._validate_data(changed, "record_retrieval")


if __name__ == "__main__":
    unittest.main()
