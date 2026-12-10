"""Portable reproduction uses tiny test-only records, never claimed research evidence."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import data, retrieval
from api.engine import Engine
from api.main import create_app
from api.models import RunRequest
from api.portability import export_run_bundle, inspect_bundle, reproduce_bundle, validate_bundle
from api import portability
from studio_data import record_import, registry, store


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        portability.allow_reproductions()
        self.addCleanup(portability.allow_reproductions)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for owner, key, value in ((registry, "LOCAL_REGISTRY_PATH", self.root / "registry.json"),
                                  (store, "DATA_ROOT", self.root / "data")):
            patcher = patch.object(owner, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        spec = {"title": "Test-only portable records", "dataset_id": "portable-fixture",
                "left": {"name": "A", "csv_text": "id,title\n1,Arc player mini 32 GB\n2,Other headphones\n", "id_column": "id"},
                "right": {"name": "B", "csv_text": "id,title\n1,Arc mini player 32 GB\n2,Arc player mini 64 GB\n", "id_column": "id"},
                "fields": [{"id": "title", "name": "Title", "left_column": "title", "right_column": "title"}],
                "labels": {"csv_text": "left_id,right_id,label,split\n1,1,1,test\n1,2,0,test\n", "split_column": "split"}}
        preview = record_import.preview_records(spec)
        record_import.import_records(spec, preview["fingerprint"])
        self.engine = Engine(self.root / "original")
        self.addCleanup(self.engine.close)
        self.request = RunRequest(scenario_id="portable-fixture", operation="search", level="row",
                                  record_id="A_1", candidate_scope="cross_source", recipe_ids=["tfidf"], k=2)

    def bundle(self, **updates):
        run = self.engine.submit(self.request.model_copy(update=updates), wait=True, force=True)
        self.assertEqual(run["status"], "completed", run.get("errors"))
        return run, export_run_bundle(run, include_data=True)

    def seal(self, bundle):
        bundle["bundle_id"] = retrieval.digest({key: value for key, value in bundle.items() if key != "bundle_id"})
        return bundle

    def test_real_fresh_process_reproduces_included_import_without_original_database(self):
        original, bundle = self.bundle()
        self.assertTrue(inspect_bundle(bundle)["can_reproduce"])
        self.engine.close()
        shutil.rmtree(self.root / "original")
        shutil.rmtree(self.root / "data")
        registry.LOCAL_REGISTRY_PATH.unlink()
        result = reproduce_bundle(bundle, artifact_root=self.root / "fresh", timeout_seconds=60)
        self.assertTrue(result["matched"], result["comparison"])
        self.assertFalse(result["original_database_used"])
        self.assertNotEqual(result["run"]["id"], original["id"])
        self.assertNotEqual(result["run"]["executor_pid"], os.getpid())
        self.assertEqual(result["run"]["results"][0]["ranked_items"][0]["id"], "B_1")
        self.assertEqual(result["run"]["results"][0]["metrics"], original["results"][0]["metrics"])
        self.assertTrue((self.root / "fresh/registry.json").is_file())
        self.assertTrue((self.root / "fresh/run/runs.sqlite3").is_file())

    def test_tampering_and_resealed_request_protocol_changes_are_rejected(self):
        _, bundle = self.bundle()
        changed = copy.deepcopy(bundle)
        changed["request"]["k"] = 1
        with self.assertRaisesRegex(ValueError, "integrity hash"):
            validate_bundle(changed)
        with self.assertRaisesRegex(ValueError, "recorded run content"):
            validate_bundle(self.seal(changed))
        changed = copy.deepcopy(bundle)
        changed["task"]["candidate_rules"] = "A changed candidate protocol"
        with self.assertRaisesRegex(ValueError, "recorded protocol"):
            validate_bundle(self.seal(changed))

    def test_resealed_data_and_annotation_changes_are_rejected(self):
        _, bundle = self.bundle()
        changed = copy.deepcopy(bundle)
        changed["included_data"]["serving"]["tables"][0]["rows"][0]["values"]["title"] = "different"
        with self.assertRaisesRegex(ValueError, "serving data differs"):
            validate_bundle(self.seal(changed))
        changed = copy.deepcopy(bundle)
        changed["included_data"]["evaluation"]["pairs"][0]["label"] = 0
        with self.assertRaisesRegex(ValueError, "annotations differ"):
            validate_bundle(self.seal(changed))

    def test_changed_live_data_cannot_be_attached_to_old_run(self):
        original, _ = self.bundle()
        changed = data.load_scenario("portable-fixture")
        changed["tables"][0]["rows"][0]["values"]["title"] = "changed after run"
        with self.assertRaisesRegex(ValueError, "serving data differs"):
            export_run_bundle(original, include_data=True, data_loader=lambda _: changed)

    def test_data_exclusion_is_explicit_and_missing_local_data_is_a_prerequisite(self):
        original, _ = self.bundle()
        bundle = export_run_bundle(original)
        self.assertIsNone(bundle["included_data"])
        self.assertTrue(inspect_bundle(bundle)["can_reproduce"])
        shutil.rmtree(self.root / "data")
        report = inspect_bundle(bundle)
        self.assertFalse(report["can_reproduce"])
        self.assertFalse(next(item for item in report["prerequisites"] if item["id"] == "data_annotations")["ready"])

    def test_exploration_bundle_contains_no_withheld_pair_labels(self):
        original, bundle = self.bundle(evaluation_mode="exploration")
        self.assertNotIn("pairs", bundle["included_data"]["evaluation"])
        self.assertFalse(bundle["included_data"]["evaluation"]["available"])
        self.assertIsNone(original["results"][0].get("metrics"))
        self.assertTrue(inspect_bundle(bundle)["can_reproduce"])

    def test_explicit_evaluation_split_survives_export_and_fresh_process(self):
        original, bundle = self.bundle(evaluation_split="evaluation")
        self.assertEqual(bundle["included_data"]["evaluation"]["metadata"]["active_evaluation_split"], "evaluation")
        result = reproduce_bundle(bundle, artifact_root=self.root / "split-reproduction", timeout_seconds=60)
        self.assertTrue(result["matched"], result["comparison"])
        self.assertEqual(result["run"]["provenance"]["evaluation_hash"], original["provenance"]["evaluation_hash"])

    def test_structural_controls_reproduce_similarity_equality_and_witnesses(self):
        payload = {"metadata": {"name": "Test-only structural fixture"}, "tables": [{
            "id": "orders", "columns": [{"id": "customer"}, {"id": "item"}],
            "rows": [{"id": "r1", "values": {"customer": "Asha", "item": "lamp"}},
                     {"id": "r2", "values": {"customer": "Ben", "item": "chair"}},
                     {"id": "r3", "values": {"customer": "Cora", "item": "lamp"}}]}]}
        engine = Engine(self.root / "structure", data_loader=lambda _: payload, evaluation_loader=lambda _: {})
        self.addCleanup(engine.close)
        original = engine.submit(RunRequest(scenario_id="grounded-analytics", operation="compare", level="table",
                                            table_id="orders", transformation="shuffle", recipe_ids=["exact", "tfidf"],
                                            witness={"filters": [{"column_id": "customer", "value": "Asha"}]}), wait=True)
        self.assertEqual(original["status"], "completed", original["errors"])
        bundle = export_run_bundle(original, include_data=True, data_loader=lambda _: payload, evaluation_loader=lambda _: {})
        result = reproduce_bundle(bundle, artifact_root=self.root / "structure-reproduction", timeout_seconds=60)
        self.assertTrue(result["matched"], result["comparison"])
        self.assertEqual(len(result["comparison"]["actual"]["results"]), 2)
        self.assertIn("selected_similarity", result["comparison"]["actual"]["results"][0])

    def test_task_aware_run_is_prerequisites_only(self):
        _, bundle = self.bundle(policy="task_aware")
        report = inspect_bundle(bundle)
        self.assertEqual(report["readiness"], "unsupported")
        self.assertFalse(report["can_reproduce"])

    def test_pathlike_handler_and_unknown_recipe_cannot_execute(self):
        _, bundle = self.bundle()
        changed = copy.deepcopy(bundle)
        changed["task"]["handler"] = "os.system"
        with self.assertRaises(ValueError):
            validate_bundle(self.seal(changed))
        changed = copy.deepcopy(bundle)
        changed["request"]["recipe_ids"] = ["../../arbitrary-model"]
        with self.assertRaises(ValueError):
            validate_bundle(self.seal(changed))

    def test_duplicate_records_and_orphan_judgments_are_rejected(self):
        _, bundle = self.bundle()
        changed = copy.deepcopy(bundle)
        rows = changed["included_data"]["serving"]["tables"][0]["rows"]
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaisesRegex(ValueError, "row IDs"):
            validate_bundle(self.seal(changed))
        changed = copy.deepcopy(bundle)
        changed["included_data"]["evaluation"]["pairs"][0]["left_id"] = "absent"
        with self.assertRaisesRegex(ValueError, "existing records"):
            validate_bundle(self.seal(changed))

    def test_malformed_included_metadata_is_a_validation_error(self):
        _, bundle = self.bundle()
        for metadata in (None, [], "invalid", {"generation": None}, {"generation": []}, {"generation": "invalid"}):
            with self.subTest(metadata=metadata):
                changed = copy.deepcopy(bundle)
                changed["included_data"]["serving"]["metadata"] = metadata
                with self.assertRaisesRegex(ValueError, "JSON objects"):
                    validate_bundle(self.seal(changed))
    def test_source_drift_blocks_reproduction_without_rewriting_recorded_identity(self):
        _, bundle = self.bundle()
        from api.engine import code_identity
        installed = code_identity()
        installed["source_hash"] = "0" * 64
        with patch("api.engine.code_identity", return_value=installed):
            report = inspect_bundle(bundle)
        self.assertFalse(report["can_reproduce"])
        self.assertFalse(next(item for item in report["prerequisites"] if item["id"] == "studio_source_runtime")["ready"])

    def test_prerequisite_failures_keep_private_details_in_server_logs(self):
        original, bundle = self.bundle()
        local_data_bundle = export_run_bundle(original, include_data=False)
        private_detail = "Cannot read /private/portable/checkpoint: private-test-token"
        failures = (("api.engine.code_identity", "source_verification", bundle),
                    ("api.portability.registry.get_task", "task_dataset_binding", bundle),
                    ("api.portability.retrieval.recipe_metadata", "recipe:tfidf", bundle),
                    ("api.portability.data.load_scenario", "data_annotations", local_data_bundle))
        for target, check_id, value in failures:
            with self.subTest(check=check_id), patch(target, side_effect=ValueError(private_detail)), \
                 self.assertLogs("api.portability", level="WARNING") as diagnostics:
                report = inspect_bundle(value)
            self.assertFalse(report["can_reproduce"])
            check = next(item for item in report["prerequisites"] if item["id"] == check_id)
            self.assertFalse(check["ready"])
            self.assertIn("Studio server log", check["detail"])
            self.assertNotIn(private_detail, json.dumps(report))
            self.assertIn(private_detail, "\n".join(diagnostics.output))

    def test_http_boundary_preserves_known_rejections_and_hides_unexpected_failures(self):
        _, bundle = self.bundle()
        private_detail = "Cannot open /private/portable/runtime: private-test-token"
        with TestClient(create_app(self.engine)) as client:
            tampered = copy.deepcopy(bundle)
            tampered["bundle_id"] = "0" * 64
            rejected = client.post("/api/experiments/inspect", json=tampered)
            self.assertEqual(rejected.status_code, 422)
            self.assertIn("integrity hash", rejected.json()["detail"])
            for operation in ("inspect", "reproduce"):
                for failure in (ValueError, RuntimeError, OSError):
                    with self.subTest(operation=operation, failure=failure.__name__), \
                         patch("api.main." + operation + "_bundle", side_effect=failure(private_detail)), \
                         self.assertLogs("api.main", level="ERROR") as diagnostics:
                        response = client.post("/api/experiments/" + operation, json=bundle)
                    self.assertEqual(response.status_code, 500, response.text)
                    self.assertIn("Studio server log", response.json()["detail"])
                    self.assertNotIn(private_detail, response.text)
                    self.assertIn(private_detail, "\n".join(diagnostics.output))

    def test_worker_error_text_is_logged_but_not_rethrown_to_callers(self):
        _, bundle = self.bundle()
        private_detail = "Worker failed at /private/portable/model: private-test-token"
        output = self.root / "failed-worker"
        with patch("api.portability.subprocess.Popen") as process, \
             self.assertLogs("api.portability", level="ERROR") as diagnostics:
            process.return_value.wait.side_effect = lambda **kwargs: (output / "reproduction.json").write_text(json.dumps({"error": private_detail}))
            with self.assertRaisesRegex(RuntimeError, "Check the Studio server log") as failure:
                reproduce_bundle(bundle, artifact_root=output)
        self.assertNotIn(private_detail, str(failure.exception))
        self.assertIn(private_detail, "\n".join(diagnostics.output))

    def test_shutdown_stops_registered_subprocess_and_blocks_new_reproductions(self):
        _, bundle = self.bundle()
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: process.kill() if process.poll() is None else None)
        with portability._PROCESS_LOCK:
            portability._PROCESSES.add(process)
        try:
            portability.stop_reproductions(closing=True)
            self.assertIsNotNone(process.poll())
            with self.assertRaisesRegex(ValueError, "shutting down"):
                reproduce_bundle(bundle, artifact_root=self.root / "shutdown-reproduction")
            self.assertFalse((self.root / "shutdown-reproduction").exists())
        finally:
            with portability._PROCESS_LOCK:
                portability._PROCESSES.discard(process)


if __name__ == "__main__":
    unittest.main()
