"""Registry and dataset-boundary checks using small test-only artifacts."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from api import data
from studio_data import acquisition, prepare, registry, store
from studio_data.contracts import DatasetPackage, EvaluationReport, ExperimentSpec, ScenarioTemplate, TaskSpec


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.authored = json.loads(registry.REGISTRY_PATH.read_text())
        self.path = self.root / "registry.json"
        self.local = self.root / "local.json"
        self.path.write_text(json.dumps(self.authored))
        for owner, attribute, value in (
            (registry, "REGISTRY_PATH", self.path),
            (registry, "LOCAL_REGISTRY_PATH", self.local),
            (store, "DATA_ROOT", self.root / "data"),
            (prepare, "DATA_ROOT", self.root / "data"),
        ):
            patcher = patch.object(owner, attribute, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.source = {"repository_url": "https://example.invalid/test", "revision": "test",
                       "source_hash": "test-source", "dirty": False, "adapter_version": "test"}
        for owner in (store, prepare):
            patcher = patch.object(owner, "benchmark_provenance", return_value=self.source)
            patcher.start()
            self.addCleanup(patcher.stop)

    def alias(self, **updates):
        value = copy.deepcopy(self.authored["scenarios"][1])
        value.update(id="research-records", title="Find corresponding research records", **updates)
        return value

    def save_package(self):
        prepare.save_scenario("catalog-matching", {
            "id": "catalog-matching", "metadata": {"dataset": "test-only records"},
            "tables": [{"id": "records", "columns": [{"id": "title"}], "rows": [
                {"id": "A1", "values": {"title": "Table representations"}, "source": {"side": "A"}},
                {"id": "B1", "values": {"title": "Table representations"}, "source": {"side": "B"}},
            ]}],
            "examples": [{"id": "test-query", "record_id": "A1", "table_id": "records"}],
        }, {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"}]})

    def test_metadata_alias_uses_same_package_and_rebinds_defaults(self):
        self.save_package()
        original = store.load_scenario("catalog-matching")
        registry.register_scenario(self.alias())
        payload = data.load_scenario("research-records")
        detail = data.detail("research-records", payload)
        self.assertEqual(payload["tables"], original["tables"])
        self.assertEqual(payload["metadata"], original["metadata"])
        self.assertEqual(store.verified_artifact("research-records", "serving"),
                         store.verified_artifact("catalog-matching", "serving"))
        self.assertEqual(detail["dataset_id"], "catalog-matching")
        self.assertEqual(detail["task_family"], "record_retrieval")
        self.assertEqual(detail["default_request"]["scenario_id"], "research-records")
        self.assertEqual(detail["default_request"]["record_id"], "A1")
        self.assertIn("research-records", data.SCENARIOS)
        self.assertIn("research-records", store.SCENARIO_IDS)

    def test_alias_serving_never_reads_evaluation_labels(self):
        self.save_package()
        registry.register_scenario(self.alias())
        store.verified_artifact("catalog-matching", "evaluation").unlink()
        self.assertEqual(len(data.load_scenario("research-records")["tables"][0]["rows"]), 2)
        self.assertFalse(data.load_evaluation("research-records")["available"])

    def test_presentation_and_new_card_do_not_change_execution_identity(self):
        before = registry.execution_identity("catalog-matching")
        self.authored["scenarios"][1]["title"] = "Revised explanation"
        self.authored["scenarios"][1]["guide"][0]["body"] = "A clearer first step."
        self.authored["tasks"][1]["title"] = "Revised task display title"
        self.authored["tasks"][1]["metrics"][0]["title"] = "Revised metric display title"
        self.path.write_text(json.dumps(self.authored))
        registry.register_scenario(self.alias())
        self.assertEqual(before, registry.execution_identity("catalog-matching"))
        self.assertEqual(before, registry.execution_identity("research-records"))

    def test_selected_task_protocol_changes_execution_identity(self):
        before = registry.execution_identity("catalog-matching")
        self.authored["tasks"][1]["candidate_rules"] = "A different candidate protocol"
        self.path.write_text(json.dumps(self.authored))
        self.assertNotEqual(before, registry.execution_identity("catalog-matching"))

    def test_unrelated_task_does_not_change_execution_identity(self):
        before = registry.execution_identity("catalog-matching")
        self.authored["tasks"][0]["candidate_rules"] = "A different analytics protocol"
        self.path.write_text(json.dumps(self.authored))
        self.assertEqual(before, registry.execution_identity("catalog-matching"))

    def test_selected_sources_only_affect_preparation_identity(self):
        fake_root = self.root / "source"
        spec = store.scenario_specification("catalog-matching")
        store.write_json(fake_root / "scenarios/catalog-matching/manifest.json", spec)
        sources = store.scenario_sources("catalog-matching")
        lock_path = fake_root / "studio_data/sources.lock.json"
        store.write_json(lock_path, {"assets": sources})
        with patch.object(store, "ROOT", fake_root):
            before = store.preparation_identity("catalog-matching")
            store.write_json(lock_path, {"assets": sources + [{"id": "unrelated", "sha256": "other"}]})
            self.assertEqual(before, store.preparation_identity("catalog-matching"))
            changed = copy.deepcopy(sources)
            changed[0]["sha256"] = "changed"
            store.write_json(lock_path, {"assets": changed})
            self.assertNotEqual(before, store.preparation_identity("catalog-matching"))

    def test_capability_validation_rejects_unsupported_binding_and_request(self):
        with self.assertRaisesRegex(ValueError, "unsupported task/dataset binding"):
            registry.register_scenario(self.alias(task_id="regression"))
        with self.assertRaisesRegex(ValueError, "operation"):
            registry.validate_request({"scenario_id": "catalog-matching", "operation": "predict", "level": "row"})
        with self.assertRaisesRegex(ValueError, "level"):
            registry.validate_request({"scenario_id": "catalog-matching", "operation": "search", "level": "cell"})
        with self.assertRaisesRegex(ValueError, "transformation"):
            registry.validate_request({"scenario_id": "catalog-matching", "operation": "search", "level": "row",
                                       "transformation": "shuffle"})
        with self.assertRaisesRegex(ValueError, "Unknown scenario"):
            registry.get_scenario("../missing")
        self.assertFalse(self.local.exists())

    def test_unknown_contract_versions_handlers_and_paths_are_rejected(self):
        with self.assertRaises(ValidationError):
            ScenarioTemplate.model_validate(dict(self.alias(), schema_version="future"))
        with self.assertRaises(ValidationError):
            TaskSpec.model_validate(dict(self.authored["tasks"][0], handler="arbitrary.module"))
        for path in ("../outside.json", ".", "./", "././"):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                DatasetPackage.model_validate(dict(self.authored["datasets"][0], specification_path=path))
        with self.assertRaisesRegex(ValueError, "cannot add executable"):
            self.local.write_text(json.dumps({"schema_version": "1.0", "tasks": [self.authored["tasks"][0]]}))
            registry.validate_registry()

    def test_duplicate_registration_is_rejected_without_modifying_local_state(self):
        registry.register_scenario(self.alias())
        before = self.local.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            registry.register_scenario(self.alias())
        self.assertEqual(before, self.local.read_bytes())

    def test_unknown_default_fields_are_rejected_before_persistence(self):
        with self.assertRaisesRegex(ValueError, "unsupported request fields"):
            registry.register_scenario(self.alias(default_request={"python": "run arbitrary code"}))
        self.assertFalse(self.local.exists())

    def test_invalid_default_values_are_rejected_before_persistence(self):
        for defaults in ({"k": -1}, {"seed": "not-a-seed"}, {"recipe_ids": ["tfidf", "tfidf"]}):
            with self.subTest(defaults=defaults), self.assertRaises(ValidationError):
                registry.register_scenario(self.alias(default_request=defaults))
        self.assertFalse(self.local.exists())

    def test_local_dataset_cannot_select_a_preparation_implementation(self):
        dataset = dict(self.authored["datasets"][1], id="private-records")
        with self.assertRaisesRegex(ValueError, "import workflow"):
            registry.register_dataset(dataset)

    def test_scoped_preparation_dispatches_only_selected_sources_and_handler(self):
        with patch.object(prepare, "acquire", return_value={"amazon-google": Path("pinned.zip")}) as acquire:
            with patch.object(prepare, "prepare_catalog") as catalog, patch.object(prepare, "prepare_analytics") as analytics:
                prepare.prepare_all(offline=True, dataset_ids=["catalog-matching"])
        acquire.assert_called_once_with(offline=True, source_ids=["amazon-google"])
        catalog.assert_called_once_with({"amazon-google": Path("pinned.zip")})
        analytics.assert_not_called()

    def test_acquisition_never_fetches_unselected_assets(self):
        with patch.object(acquisition, "fetch_asset", return_value=Path("pinned.zip")) as fetch:
            result = acquisition.acquire(offline=True, source_ids=["amazon-google"])
        self.assertEqual(set(result), {"amazon-google"})
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args.args[0]["id"], "amazon-google")

    def test_experiment_and_report_roundtrip_reject_unknown_schema(self):
        experiment = ExperimentSpec(
            id="record-comparison", task_id="record-retrieval", dataset_id="catalog-matching",
            task_version="1", dataset_version="1", recipe_ids=["tfidf"], split="test",
            protocol="Judged retrieval over the frozen corpus", candidate_scope="cross_source",
        )
        report = EvaluationReport(id="record-report", experiment=experiment, status="completed")
        self.assertEqual(EvaluationReport.model_validate_json(report.model_dump_json()), report)
        with self.assertRaises(ValidationError):
            EvaluationReport.model_validate(dict(report.model_dump(), schema_version="2"))


if __name__ == "__main__":
    unittest.main()
