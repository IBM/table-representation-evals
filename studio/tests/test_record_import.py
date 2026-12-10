"""CSV intake regression checks use synthetic fixtures, separately from acquired data."""

import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from api import data
from api.engine import Engine
from api.models import RunRequest
from studio_data import prepare, record_import, registry, store
from test_api import test_capabilities

DBLP_ARCHIVE = store.DATA_ROOT / "raw/dblp-acm.zip"


class RecordImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.authored = self.root / "registry.json"
        self.authored.write_text(registry.REGISTRY_PATH.read_text())
        self.local = self.root / "local-registry.json"
        self.data_root = self.root / "data"
        source = {"repository_url": "https://example.invalid/test", "revision": "test",
                  "source_hash": "test-source", "dirty": False, "adapter_version": "test"}
        for owner, name, value in (
            (registry, "REGISTRY_PATH", self.authored),
            (registry, "LOCAL_REGISTRY_PATH", self.local),
            (store, "DATA_ROOT", self.data_root),
            (prepare, "DATA_ROOT", self.data_root),
        ):
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for owner in (store, prepare):
            patcher = patch.object(owner, "benchmark_provenance", return_value=source)
            patcher.start()
            self.addCleanup(patcher.stop)

    def spec(self):
        return {
            "title": "Test-only record package",
            "left": {"name": "Source A", "filename": "left.csv", "id_column": "key",
                     "csv_text": "key,description,capacity\n1,Arc mini player,32 GB\n2,Arc player,64 GB\n"},
            "right": {"name": "Source B", "filename": "right.csv", "id_column": "id",
                      "csv_text": "id,name,size\nx,Arc player mini,32 GB\ny,Arc player,64 GB\n"},
            "fields": [
                {"id": "title", "name": "Title", "left_column": "description", "right_column": "name"},
                {"id": "capacity", "name": "Capacity", "left_column": "capacity", "right_column": "size"},
            ],
            "labels": {"csv_text": "left_id,right_id,label,split\n1,x,1,valid\n2,y,1,test\n", "split_column": "split"},
        }

    def publish(self, spec=None):
        spec = spec or self.spec()
        preview = record_import.preview_records(spec)
        self.assertTrue(preview["valid"], preview["diagnostics"])
        return record_import.import_records(spec, preview["fingerprint"])

    def codes(self, preview):
        return {item["code"] for item in preview["diagnostics"]}

    def test_inspect_parses_quoted_commas_and_multiline_cells(self):
        response = record_import.inspect_csv('id,name\n1,"Lamp, deluxe\nBright"\n')
        self.assertTrue(response["valid"])
        self.assertEqual(response["headers"], ["id", "name"])
        self.assertEqual(response["rows"], [{"id": "1", "name": "Lamp, deluxe\nBright"}])

    def test_csv_parser_exception_details_stay_out_of_diagnostics(self):
        reader = unittest.mock.MagicMock()
        reader.__next__.side_effect = csv.Error("private parser context")
        reader.line_num = 2
        with patch.object(record_import.csv, "reader", return_value=reader):
            response = record_import.inspect_csv("id,name\n1,Lamp\n")
        self.assertFalse(response["valid"])
        self.assertNotIn("private parser context", json.dumps(response))
        self.assertEqual(response["diagnostics"][0]["row"], 2)

    def test_repeat_import_rejects_symlinked_manifests_and_artifacts(self):
        result = self.publish()
        folder = self.data_root / "prepared" / result["dataset_id"]
        for name in ("manifest.json", "serving.json"):
            path = folder / name
            original = path.read_bytes()
            relocated = folder / ("original-" + name)
            path.rename(relocated)
            path.symlink_to(relocated)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "symbolic"):
                self.publish()
            self.assertEqual(relocated.read_bytes(), original)
            path.unlink(); relocated.rename(path)

    def test_preview_maps_fields_and_discloses_unknown_pairs_without_writing(self):
        preview = record_import.preview_records(self.spec())
        self.assertTrue(preview["valid"])
        self.assertEqual(preview["counts"]["records"], 4)
        self.assertEqual(preview["preview"]["left"][0]["id"], "A_1")
        self.assertEqual(preview["preview"]["right"][0]["values"]["title"], "Arc player mini")
        self.assertNotIn("key", preview["preview"]["left"][0]["values"])
        self.assertEqual(preview["label_coverage"]["unknown_pairs"], 2)
        self.assertFalse(preview["label_coverage"]["labels_complete"])
        self.assertFalse(self.local.exists())
        self.assertFalse(self.data_root.exists())

    def test_bad_ids_fields_headers_and_rows_are_rejected(self):
        variants = [
            ("duplicate_record_id", {"left": {"csv_text": "key,description,capacity\n1,a,32\n1,b,64\n"}}),
            ("invalid_record_id", {"left": {"csv_text": "key,description,capacity\n ,a,32\n"}}),
            ("invalid_headers", {"left": {"csv_text": "key,description,description\n1,a,b\n"}}),
            ("column_count", {"left": {"csv_text": "key,description,capacity\n1,a\n"}}),
            ("empty_record_features", {"left": {"csv_text": "key,description,capacity\n1,,\n"}}),
            ("cell_too_long", {"left": {"csv_text": "key,description,capacity\n1," + "x" * 4097 + ",32\n"}}),
            ("invalid_encoding", {"left": {"csv_text": "key,description,capacity\n1,\ufffd,32\n"}}),
        ]
        for expected, change in variants:
            with self.subTest(expected=expected):
                spec = self.spec()
                for key, values in change.items():
                    spec[key].update(values)
                preview = record_import.preview_records(spec)
                self.assertFalse(preview["valid"])
                self.assertIn(expected, self.codes(preview))
        spec = self.spec()
        spec["fields"][0]["left_column"] = "key"
        self.assertIn("identifier_feature", self.codes(record_import.preview_records(spec)))
        spec = self.spec()
        spec["fields"][0]["right_column"] = "missing"
        self.assertIn("missing_feature_column", self.codes(record_import.preview_records(spec)))
        self.assertFalse(self.data_root.exists())

    def test_pair_references_conflicts_and_duplicate_splits_are_rejected(self):
        for rows, expected in (
            ("missing,x,1,test", "unknown_label_record"),
            ("1,x,unknown,test", "invalid_label"),
            ("1,x,1,unrecognized", "invalid_split"),
            ("1,x,1,test\n1,x,0,test", "conflicting_label"),
            ("1,x,1,test\n1,x,1,test", "duplicate_pair"),
            ("1,x,1,valid\n1,x,1,test", "pair_split_overlap"),
        ):
            with self.subTest(expected=expected):
                spec = self.spec()
                spec["labels"]["csv_text"] = "left_id,right_id,label,split\n" + rows + "\n"
                preview = record_import.preview_records(spec)
                self.assertFalse(preview["valid"])
                self.assertIn(expected, self.codes(preview))
                with self.assertRaisesRegex(ValueError, "validation failed"):
                    record_import.import_records(spec, preview["fingerprint"])
        self.assertFalse(self.local.exists())
        self.assertFalse(self.data_root.exists())

    def test_entity_overlap_is_visible_and_claimed_disjointness_is_enforced(self):
        spec = self.spec()
        spec["labels"]["csv_text"] += "1,y,0,train\n"
        preview = record_import.preview_records(spec)
        self.assertTrue(preview["valid"])
        self.assertFalse(preview["split_audit"]["entity_disjoint"])
        self.assertIn("entity_split_overlap", self.codes(preview))
        spec["require_entity_disjoint"] = True
        self.assertFalse(record_import.preview_records(spec)["valid"])
        disjoint = self.spec()
        disjoint["require_entity_disjoint"] = True
        self.assertTrue(record_import.preview_records(disjoint)["valid"])

    def test_transitive_positive_identity_cannot_contain_a_negative(self):
        spec = self.spec()
        spec["labels"]["csv_text"] = "left_id,right_id,label,split\n1,x,1,test\n2,x,1,test\n2,y,1,test\n1,y,0,test\n"
        preview = record_import.preview_records(spec)
        self.assertFalse(preview["valid"])
        self.assertIn("inconsistent_identity_labels", self.codes(preview))

    def test_import_without_labels_is_exploration_and_target_judgments_stay_separate(self):
        spec = self.spec()
        spec["labels"] = None
        result = self.publish(spec)
        sid = result["scenario_id"]
        scenario = registry.get_scenario(sid)
        self.assertEqual(scenario["default_request"]["evaluation_mode"], "exploration")
        self.assertEqual(scenario["task_family"], "record_retrieval")
        self.assertFalse(store.load_evaluation(sid)["available"])
        self.assertEqual(store.load_evaluation(sid)["pairs"], [])
        serving = store.load_scenario(sid)
        self.assertNotIn("pairs", serving)
        self.assertEqual(len(serving["tables"][0]["rows"]), 4)

    def test_published_package_uses_existing_task_and_sparse_annotations(self):
        result = self.publish()
        sid = result["scenario_id"]
        with patch("api.engine.capabilities", test_capabilities):
            engine = Engine(self.root / "runs", data_loader=data.load_scenario, evaluation_loader=data.load_evaluation)
            self.addCleanup(engine.close)
            run = engine.submit(RunRequest(scenario_id=sid, operation="search", level="row", record_id="A_1",
                                           candidate_scope="cross_source", recipe_ids=["tfidf"]), wait=True)
        self.assertEqual(run["status"], "completed", run["errors"])
        ranked = {item["id"]: item["annotation"] for item in run["results"][0]["ranked_items"]}
        self.assertEqual(ranked["B_x"], "positive")
        self.assertEqual(ranked["B_y"], "unknown")
        self.assertEqual(run["task_family"], "record_retrieval")
        self.assertIsNotNone(run["results"][0]["metrics"])

    def test_import_is_immutable_and_repeated_submission_is_idempotent(self):
        spec = self.spec()
        spec["dataset_id"] = "personal-records"
        first = self.publish(spec)
        folder = self.data_root / "prepared" / first["dataset_id"]
        original = {path.name: path.read_bytes() for path in folder.iterdir()}
        registry_bytes = self.local.read_bytes()
        second = self.publish(spec)
        self.assertTrue(second["already_exists"])
        self.assertEqual(original, {path.name: path.read_bytes() for path in folder.iterdir()})
        self.assertEqual(self.local.read_bytes(), registry_bytes)
        changed = copy.deepcopy(spec)
        changed["left"]["csv_text"] = changed["left"]["csv_text"].replace("Arc mini player", "Changed product")
        preview = record_import.preview_records(changed)
        with self.assertRaisesRegex(ValueError, "different content"):
            record_import.import_records(changed, preview["fingerprint"])
        self.assertEqual(original, {path.name: path.read_bytes() for path in folder.iterdir()})

    def test_commit_requires_the_exact_preview(self):
        spec = self.spec()
        preview = record_import.preview_records(spec)
        spec["fields"][0]["name"] = "Revised header"
        with self.assertRaisesRegex(ValueError, "differs from its preview"):
            record_import.import_records(spec, preview["fingerprint"])
        self.assertFalse(self.data_root.exists())

    def test_orphaned_publication_can_be_retried_without_rewriting_files(self):
        spec = self.spec()
        preview = record_import.preview_records(spec)
        with patch.object(registry, "register_package", side_effect=OSError("test publication interruption")):
            with self.assertRaises(OSError):
                record_import.import_records(spec, preview["fingerprint"])
        folder = self.data_root / "prepared" / preview["dataset_id"]
        manifest = (folder / "manifest.json").read_bytes()
        self.assertFalse(self.local.exists())
        result = record_import.import_records(spec, preview["fingerprint"])
        self.assertEqual(result["dataset_id"], preview["dataset_id"])
        self.assertEqual((folder / "manifest.json").read_bytes(), manifest)
        self.assertEqual(len(data.load_scenario(result["scenario_id"])["tables"]), 1)

    def test_changed_artifact_is_not_silently_replaced(self):
        result = self.publish()
        serving = self.data_root / "prepared" / result["dataset_id"] / "serving.json"
        serving.write_text("{}")
        with self.assertRaisesRegex(ValueError, "immutable contents"):
            self.publish()
        self.assertEqual(serving.read_text(), "{}")

    def test_import_implementation_is_part_of_preparation_identity(self):
        spec, preview, _, _ = record_import._analyze(self.spec())
        package, _ = record_import._descriptors(spec, preview)
        before = store.preparation_identity_for(package, [])
        sha = store.sha256
        with patch.object(store, "sha256", side_effect=lambda path: "changed-importer" if Path(path).name == "record_import.py" else sha(path)):
            self.assertNotEqual(before, store.preparation_identity_for(package, []))
            catalog = store.preparation_identity("catalog-matching")
        self.assertEqual(catalog, store.preparation_identity("catalog-matching"))

    def test_changed_benchmark_or_incomplete_manifest_blocks_repeated_import(self):
        result = self.publish()
        manifest_path = self.data_root / "prepared" / result["dataset_id"] / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        with patch.object(store, "benchmark_provenance", return_value={"source_hash": "different"}):
            with self.assertRaisesRegex(ValueError, "different benchmark source"):
                self.publish()
        manifest["artifacts"] = {}
        store.write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "immutable contents"):
            self.publish()

    def test_invalid_unicode_is_rejected_by_contract_and_inspection(self):
        spec = self.spec()
        spec["left"]["csv_text"] = "key,description,capacity\n1,\ud800,32\n"
        with self.assertRaises(ValidationError):
            record_import.preview_records(spec)
        self.assertFalse(record_import.inspect_csv(spec["left"]["csv_text"])["valid"])
        self.assertFalse(record_import.inspect_csv("id,title\n1,valid\n", "bad\ud800.csv")["valid"])
        self.assertFalse(self.data_root.exists())

    def test_traversal_identifiers_are_rejected(self):
        spec = self.spec()
        spec["dataset_id"] = "../outside"
        with self.assertRaises(ValidationError):
            record_import.preview_records(spec)
        self.assertFalse(self.data_root.exists())

    def test_atomic_registry_registration_rejects_bad_binding_without_partial_write(self):
        spec, preview, _, _ = record_import._analyze(self.spec())
        package, scenario = record_import._descriptors(spec, preview)
        scenario["task_id"] = "regression"
        with self.assertRaisesRegex(ValueError, "unsupported task/dataset binding"):
            registry.register_package(package, scenario)
        self.assertFalse(self.local.exists())

    def test_csv_row_limit_is_enforced_before_publication(self):
        spec = self.spec()
        spec["left"]["csv_text"] = "key,description,capacity\n" + "".join(f"{index},record,32\n" for index in range(10001))
        preview = record_import.preview_records(spec)
        self.assertFalse(preview["valid"])
        self.assertIn("too_many_rows", self.codes(preview))

    @unittest.skipUnless(DBLP_ARCHIVE.exists(), "Acquire the pinned DBLP–ACM archive first.")
    def test_real_dblp_archive_uses_generic_preparation(self):
        archive = DBLP_ARCHIVE
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                         "a15b752ffc318a714690cf13286d31c2012f686525803ca803c392ceff4aa4f3")
        with patch.object(prepare, "acquire", return_value={"dblp-acm": archive}) as acquire:
            prepare.prepare_all(offline=True, dataset_ids=["dblp-acm"])
        acquire.assert_called_once_with(offline=True, source_ids=["dblp-acm"])
        serving, labels = store.load_scenario("dblp-acm"), store.load_evaluation("dblp-acm")
        self.assertEqual(len(serving["tables"][0]["rows"]), 4910)
        self.assertEqual(len(labels["pairs"]), 12363)
        self.assertEqual(sum(pair["label"] for pair in labels["pairs"]), 2220)
        self.assertFalse(serving["metadata"]["split_audit"]["entity_disjoint"])
        self.assertEqual(data.detail("dblp-acm", serving)["task_family"], "record_retrieval")


if __name__ == "__main__":
    unittest.main()
