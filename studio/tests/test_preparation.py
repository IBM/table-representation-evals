"""No-download checks for generated data manifests and source identity boundaries."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from studio_data import prediction, prepare, store


class PreparationManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source"
        self.data_root = Path(self.temp.name) / "external-data"
        self.sid = "catalog-matching"
        self.folder = self.data_root / "prepared" / self.sid
        self.spec = self.root / "scenarios" / self.sid / "manifest.json"
        store.write_json(self.spec, {"schema_version": 2, "scenario_id": self.sid, "dataset": {"dataset": "test-only"},
                                     "preparation": {"source_ids": ["fixture"]}})
        self.asset = {"id": "fixture", "filename": "fixture.csv", "url": "https://example.invalid/fixture.csv",
                      "sha256": "0" * 64, "bytes": 1, "terms_reference": "https://example.invalid/terms"}
        store.write_json(self.root / "studio_data/sources.lock.json", {"assets": [self.asset]})
        self.source = {"repository_url": "https://example.invalid/tembed", "revision": "commit-a",
                       "source_hash": "core-a", "dirty": False, "adapter_version": "0.2.0"}
        for owner, name, value in ((store, "ROOT", self.root), (store, "DATA_ROOT", self.data_root),
                                   (prepare, "DATA_ROOT", self.data_root)):
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for owner in (prepare, store):
            patcher = patch.object(owner, "benchmark_provenance", side_effect=lambda: dict(self.source))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.serving = {"id": self.sid, "metadata": {"dataset": "synthetic test fixture"},
                        "tables": [{"id": "products", "rows": [{"id": "A", "values": {"name": "lamp"}}]}]}
        self.evaluation = {"pairs": [{"left_id": "A", "right_id": "B", "label": 1}]}

    def save(self):
        prepare.save_scenario(self.sid, copy.deepcopy(self.serving), copy.deepcopy(self.evaluation))

    def fitted_evidence(self):
        path = self.folder / "models/evaluation.json"
        store.write_json(path, {"schema_version": 2, "recipes": {"test-only": {}}})
        store.record_model_evidence(self.sid, path, ["test-only"])

    def test_preparation_and_model_evidence_only_write_generated_state(self):
        before = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.save()
        self.fitted_evidence()
        after = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        manifest = store.prepared_manifest(self.sid)
        self.assertEqual(manifest["benchmark"], self.source)
        self.assertEqual(manifest["artifacts"]["serving"]["path"], "serving.json")
        self.assertEqual(manifest["artifacts"]["models"]["path"], "models/evaluation.json")
        self.assertEqual(manifest["measured_recipes"], ["test-only"])
        self.assertEqual(store.verified_artifact(self.sid, "models"), (self.folder / "models/evaluation.json").resolve())
        self.assertIn("prepared_at", manifest)
        self.assertEqual(manifest["dataset"]["sources"], [self.asset])

    def test_model_evidence_accepts_configured_root_alias(self):
        self.save()
        alias = Path(self.temp.name) / "configured-data-alias"
        alias.symlink_to(self.data_root, target_is_directory=True)
        path = alias / "prepared" / self.sid / "models/evaluation.json"
        store.write_json(path, {"schema_version": 2, "recipes": {"test-only": {}}})
        store.record_model_evidence(self.sid, path, ["test-only"])
        manifest = store.prepared_manifest(self.sid)
        self.assertEqual(manifest["artifacts"]["models"]["path"], "models/evaluation.json")
        self.assertEqual(store.verified_artifact(self.sid, "models"), path.resolve())

    def test_model_evidence_rejects_descendant_alias_without_changing_manifest(self):
        self.save()
        path = self.folder / "models/evaluation.json"
        store.write_json(path, {"schema_version": 2, "recipes": {"test-only": {}}})
        manifest = (self.folder / "manifest.json").read_bytes()
        for target in (path, path.parent):
            relocated = target.with_name("original-" + target.name)
            target.rename(relocated)
            target.symlink_to(relocated, target_is_directory=relocated.is_dir())
            with self.subTest(target=target.name), self.assertRaisesRegex(ValueError, "symbolic"):
                store.record_model_evidence(self.sid, path, ["test-only"])
            self.assertEqual((self.folder / "manifest.json").read_bytes(), manifest)
            target.unlink(); relocated.rename(target)

    def test_source_lock_details_are_visible_before_preparation_without_copied_descriptors(self):
        from api import data
        specification = store.scenario_specification(self.sid)
        self.assertNotIn("sources", specification["dataset"])
        summary = data.summary(self.sid)
        self.assertEqual(summary["data_status"], "unavailable")
        self.assertEqual(summary["dataset"]["sources"], [self.asset])
        changed = dict(self.asset, url="https://example.invalid/updated.csv", sha256="1" * 64)
        store.write_json(self.root / "studio_data/sources.lock.json", {"assets": [changed]})
        self.assertEqual(data.source_manifest(self.sid)["dataset"]["sources"], [changed])
        self.save()
        self.assertEqual(store.load_scenario(self.sid)["metadata"]["sources"], [changed])

    def test_invalid_source_ids_are_rejected_before_acquisition(self):
        for source_ids, message in ((["unknown"], "unknown preparation source IDs"),
                                    (["fixture", "fixture"], "duplicate preparation source IDs")):
            with self.subTest(source_ids=source_ids):
                specification = store.scenario_specification(self.sid)
                specification["preparation"]["source_ids"] = source_ids
                store.write_json(self.spec, specification)
                with patch.object(prepare, "SCENARIO_IDS", (self.sid,)):
                    with patch.object(prepare, "acquire", side_effect=AssertionError("Invalid source declaration reached acquisition")):
                        with self.assertRaisesRegex(store.DataUnavailable, message):
                            prepare.prepare_all(offline=True)

    def test_duplicate_lock_ids_are_rejected(self):
        store.write_json(self.root / "studio_data/sources.lock.json", {"assets": [self.asset, self.asset]})
        with self.assertRaisesRegex(store.DataUnavailable, "lock contains duplicate source IDs"):
            store.scenario_sources(self.sid)

    def test_serving_never_needs_evaluation_bytes_and_rejects_changed_inputs(self):
        self.save()
        expected = store.load_scenario(self.sid)
        (self.folder / "evaluation.json").unlink()
        self.assertEqual(store.load_scenario(self.sid), expected)
        with self.assertRaises(store.DataUnavailable):
            store.load_evaluation(self.sid)
        (self.folder / "serving.json").write_text("{}")
        with self.assertRaisesRegex(store.DataUnavailable, "does not match"):
            store.load_scenario(self.sid)

    def test_changed_authored_specification_requires_preparation(self):
        self.save()
        store.write_json(self.spec, {"schema_version": 2, "scenario_id": self.sid, "changed": True})
        with self.assertRaisesRegex(store.DataUnavailable, "specification changed"):
            store.load_scenario(self.sid)

    def test_changed_preparation_implementation_requires_preparation(self):
        self.save()
        identity = store.preparation_identity(self.sid)
        identity["preparation_code_sha256"] = "changed-preparer"
        with patch.object(store, "preparation_identity", return_value=identity):
            with self.assertRaisesRegex(store.DataUnavailable, "specification changed"):
                store.load_scenario(self.sid)

    def test_repreparation_preserves_measurements_only_for_identical_inputs(self):
        self.save()
        self.fitted_evidence()
        self.source["revision"] = "ui-only-commit"
        self.save()
        self.assertEqual(store.prepared_manifest(self.sid)["status"], "measured")
        self.evaluation["pairs"][0]["label"] = 0
        self.save()
        manifest = store.prepared_manifest(self.sid)
        self.assertEqual(manifest["status"], "data_ready")
        self.assertNotIn("models", manifest["artifacts"])
        self.assertEqual(manifest["measured_recipes"], [])
        self.assertTrue((self.folder / "models/evaluation.json").exists(), "Old evidence must remain intact, even when no longer current.")

    def test_changed_benchmark_content_invalidates_prepared_measurements(self):
        self.save()
        self.fitted_evidence()
        self.source["source_hash"] = "core-b"
        with self.assertRaisesRegex(store.DataUnavailable, "benchmark source changed"):
            store.load_scenario(self.sid)
        self.save()
        manifest = store.prepared_manifest(self.sid)
        self.assertEqual(manifest["benchmark"]["source_hash"], "core-b")
        self.assertEqual(manifest["status"], "data_ready")
        self.assertEqual(store.load_scenario(self.sid)["metadata"]["preparation"]["benchmark_source_hash"], "core-b")

    def test_legacy_manifests_and_escaping_artifact_paths_are_rejected(self):
        self.save()
        manifest = store.prepared_manifest(self.sid)
        manifest["schema_version"] = 1
        store.write_json(self.folder / "manifest.json", manifest)
        with self.assertRaisesRegex(store.DataUnavailable, "historical evidence"):
            store.load_scenario(self.sid)
        manifest["schema_version"] = 2
        manifest["artifacts"]["serving"]["path"] = "../other/serving.json"
        store.write_json(self.folder / "manifest.json", manifest)
        with self.assertRaisesRegex(store.DataUnavailable, "unsafe storage path"):
            store.load_scenario(self.sid)

    def test_model_evidence_requires_declared_matching_checksum(self):
        self.save()
        self.fitted_evidence()
        manifest = store.prepared_manifest(self.sid)
        manifest["artifacts"]["models"].pop("sha256")
        store.write_json(self.folder / "manifest.json", manifest)
        with self.assertRaisesRegex(store.DataUnavailable, "does not match"):
            store.verified_artifact(self.sid, "models")


class PredictionSourceIdentityTests(unittest.TestCase):
    def test_capabilities_report_unavailable_for_invalid_preparation_or_source(self):
        from api.main import create_app
        from fastapi.testclient import TestClient
        from integration.tembed.source import SourceError
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            folder = data_root / "prepared/prediction-readiness"
            store.write_json(folder / "models/evaluation.json", {"schema_version": 2, "recipes": {}})
            for generated in (None, {"schema_version": 1, "scenario_id": "prediction-readiness"},
                              {"schema_version": 2, "scenario_id": "prediction-readiness",
                               "preparation_identity": store.preparation_identity("prediction-readiness"),
                               "benchmark": {"source_hash": "old-core"}}):
                with self.subTest(manifest=generated):
                    if generated is not None:
                        store.write_json(folder / "manifest.json", generated)
                    with patch.object(store, "DATA_ROOT", data_root), patch.object(prediction, "FOLDER", folder):
                        with patch("workers.encoders.available_recipes", return_value=[]):
                            with patch("workers.structural.recipe_metadata", return_value={"available": False}):
                                with patch("integration.tembed.source.resolve_source", side_effect=SourceError("Core source is dirty")):
                                    with TestClient(create_app(engine=Mock(artifact_root=folder / "test-runs"))) as client:
                                        response = client.get("/api/capabilities")
                    self.assertEqual(response.status_code, 200)
                    predictors = [item for item in response.json()["recipes"] if item["kind"] == "predictor"]
                    self.assertEqual(len(predictors), 3)
                    self.assertTrue(all(not item["available"] and item.get("reason") for item in predictors))

    def test_encoder_identity_tracks_core_content_instead_of_ui_commit(self):
        source = SimpleNamespace(source_hash="core-a", revision="commit-a")
        with patch("integration.tembed.source.resolve_source", return_value=source) as resolve:
            metadata = {"repository": "fixture", "files_sha256": {"tokenizer": "a"}, "implementation_hash": "encoder-a"}
            with patch("workers.encoders.recipe_metadata", return_value=metadata):
                first = prediction.encoder_identity()
                source.revision = "ui-only-commit"
                self.assertEqual(prediction.encoder_identity(), first)
                source.source_hash = "core-b"
                self.assertNotEqual(prediction.encoder_identity(), first)
                source.source_hash = "core-a"
                metadata["implementation_hash"] = "encoder-b"
                self.assertNotEqual(prediction.encoder_identity(), first)
            self.assertIn("development", resolve.call_args.kwargs)

    def test_fitted_native_evidence_cannot_silently_use_a_changed_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            path = folder / "models/evaluation.json"
            store.write_json(path, {"schema_version": 3, "benchmark": {"source_hash": "old-core"},
                                    "recipes": {"tabdpt": {"artifact": "tabdpt.joblib"}}})
            with patch.object(prediction, "FOLDER", folder), patch.object(prediction, "verified_artifact", return_value=path):
                with patch.object(prediction, "benchmark_provenance", return_value={"source_hash": "new-core"}):
                    with patch.object(prediction, "_read_model", side_effect=AssertionError("Incompatible artifact loaded")):
                        with self.assertRaisesRegex(store.DataUnavailable, "different benchmark source"):
                            prediction._artifact("tabdpt")

    def test_native_worker_edit_is_rejected_before_loading_fitted_model(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for filename in ("models/tabdpt.joblib", "split.json", "features.parquet"):
                path = folder / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic test-only artifact")
            manifest = {
                "recipes": {"tabdpt": {"artifact": "tabdpt.joblib", "artifact_sha256": store.sha256(folder / "models/tabdpt.joblib"),
                                        "configuration": {"native": {"implementation_hash": "old-worker"}}}},
                "split_sha256": store.sha256(folder / "split.json"),
                "features_sha256": store.sha256(folder / "features.parquet"),
            }
            with patch.object(prediction, "FOLDER", folder), patch.object(prediction, "model_manifest", return_value=manifest):
                with patch("workers.native_predictor.implementation_hash", return_value="new-worker"):
                    with patch.object(prediction, "_read_model", side_effect=AssertionError("Incompatible artifact loaded")):
                        with self.assertRaisesRegex(store.DataUnavailable, "Native prediction configuration or runtime differs"):
                            prediction._artifact("tabdpt")

    def test_native_recipe_identity_excludes_local_state_and_checks_runtime(self):
        from workers import native_predictor
        metadata = native_predictor.native_metadata()
        identity = native_predictor.recipe_identity(metadata)
        relocated = dict(metadata, checkpoint_path="/another/checkout/model.safetensors", worker_pid=99,
                         fit_ms=123, predict_ms=456, available=False, training_rows=2048, training_identity="another-context")
        self.assertEqual(native_predictor.recipe_identity(relocated), identity)
        for key in ("repository", "revision", "filename", "weights_sha256", "package", "package_version",
                    "context_size", "n_ensembles", "batch_size", "seed", "device", "compile", "implementation_hash"):
            with self.subTest(field=key):
                self.assertNotEqual(native_predictor.recipe_identity(dict(metadata, **{key: "changed"})), identity)
        with patch.object(native_predictor, "version", return_value="different-installed-version"):
            self.assertNotEqual(native_predictor.recipe_identity(), identity)

    def test_native_configuration_drift_is_unavailable_before_loading_or_inference(self):
        from api.main import create_app
        from fastapi.testclient import TestClient
        from workers import native_predictor
        saved = native_predictor.native_metadata()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "models").mkdir()
            (folder / "models/tabdpt.joblib").write_bytes(b"synthetic test-only artifact")
            spec = {"artifact": "tabdpt.joblib", "artifact_sha256": store.sha256(folder / "models/tabdpt.joblib"), "configuration": {"native": saved}}
            manifest = {"recipes": {"tabdpt": spec}}
            cases = [(key, "changed") for key in ("context_size", "weights_sha256", "runtime_package_version", "implementation_hash")]
            cases.append(("available", False))
            for key, value in cases:
                with self.subTest(field=key), patch.object(prediction, "FOLDER", folder):
                    with patch.object(prediction, "model_manifest", return_value=manifest):
                        with patch.object(native_predictor, "native_metadata", return_value=dict(saved, **{key: value})):
                            with patch.object(prediction, "_read_model", side_effect=AssertionError("Incompatible artifact loaded")):
                                with patch.object(native_predictor, "_call", side_effect=AssertionError("Incompatible inference executed")):
                                    with patch("workers.encoders.available_recipes", return_value=[]):
                                        with patch("workers.structural.recipe_metadata", return_value={"available": False}):
                                            with TestClient(create_app(engine=Mock(artifact_root=folder / "test-runs"))) as client:
                                                response = client.get("/api/capabilities")
                                    self.assertEqual(response.status_code, 200)
                                    capability = next(item for item in response.json()["recipes"] if item["id"] == "tabdpt")
                                    self.assertFalse(capability["available"])
                                    self.assertIn("prepare" if key == "available" else "refit", capability["reason"])
                                    with self.assertRaisesRegex(store.DataUnavailable, "checkpoint is missing" if key == "available" else "configuration or runtime differs"):
                                        prediction._artifact("tabdpt")


if __name__ == "__main__":
    unittest.main()
