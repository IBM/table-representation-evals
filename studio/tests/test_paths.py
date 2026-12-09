"""Storage boundaries reject traversal and symlink aliases before reading files."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from studio_data import store
from studio_data.paths import child_path, confined_path


class StoragePathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.storage = self.root / "storage"
        self.storage.mkdir()

    def test_relative_children_and_configured_root_relocation(self):
        self.assertEqual(child_path(self.storage, "package/models/result.json"),
                         self.storage / "package/models/result.json")
        alias = self.root / "configured-root"
        alias.symlink_to(self.storage, target_is_directory=True)
        self.assertEqual(child_path(alias, "result.json"), self.storage / "result.json")

    def test_empty_absolute_and_parent_paths_are_rejected(self):
        for relative in ("", ".", "..", "../outside.json", "a/../../outside.json",
                         "/tmp/outside.json", "a\\outside.json", "a\x00b"):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                child_path(self.storage, relative)

    def test_absolute_root_alias_preserves_unresolved_descendant_checks(self):
        alias = self.root / "configured-alias"
        alias.symlink_to(self.storage, target_is_directory=True)
        folder = self.storage / "package"
        folder.mkdir()
        (folder / "alias").symlink_to(self.storage, target_is_directory=True)
        self.assertEqual(confined_path(self.storage, alias / "package/result.json"),
                         folder / "result.json")
        with self.assertRaisesRegex(ValueError, "symbolic"):
            confined_path(self.storage, alias / "package/alias/result.json")
        with self.assertRaisesRegex(ValueError, "escapes"):
            confined_path(self.storage, self.root / "outside.json")
        with self.assertRaisesRegex(ValueError, "traverse"):
            confined_path(self.storage, alias / "package/../result.json")

    def test_symlinked_files_and_ancestors_are_rejected_even_within_root(self):
        target = self.storage / "original.json"
        target.write_text("{}"); outside = self.root / "outside.json"
        outside.write_text("{}")
        directory = self.storage / "original"
        directory.mkdir()
        for name, destination in (("inside.json", target), ("outside.json", outside),
                                  ("missing.json", self.root / "missing.json"), ("alias", directory)):
            alias = self.storage / name
            alias.symlink_to(destination, target_is_directory=destination.is_dir())
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "symbolic"):
                child_path(self.storage, name + ("/result.json" if name == "alias" else ""))

    def test_json_write_uses_exclusive_temporary_and_leaves_existing_links_untouched(self):
        target = self.storage / "result.json"
        outside = self.root / "outside.json"
        outside.write_text("preserve")
        previous_temporary = target.with_suffix(".json.tmp")
        previous_temporary.symlink_to(outside)
        store.write_json(target, {"written": True})
        self.assertEqual(json.loads(target.read_text()), {"written": True})
        self.assertEqual(outside.read_text(), "preserve")
        self.assertTrue(previous_temporary.is_symlink())
        self.assertEqual(list(self.storage.glob(".json-*.tmp")), [])
        target.unlink(); target.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            store.write_json(target, {"written": False})
        self.assertEqual(outside.read_text(), "preserve")

    def test_artifact_manifest_paths_are_checked_before_hashing(self):
        folder = self.storage / "prepared/package"
        folder.mkdir(parents=True)
        (folder / "alias.json").symlink_to(self.root / "outside.json")
        for relative in ("../outside.json", "alias.json"):
            manifest = {"artifacts": {"serving": {"path": relative, "sha256": "unused"}}}
            with self.subTest(relative=relative), patch.object(store, "DATA_ROOT", self.storage), \
                    patch.object(store, "dataset_id", side_effect=lambda value: value), \
                    patch.object(store, "prepared_manifest", return_value=manifest), \
                    patch.object(store, "sha256") as checksum:
                with self.assertRaisesRegex(store.DataUnavailable, "unsafe storage path"):
                    store.verified_artifact("package", "serving")
                checksum.assert_not_called()

    def test_prepared_manifest_cannot_follow_a_symlink(self):
        folder = self.storage / "prepared/package"
        folder.mkdir(parents=True)
        (folder / "manifest.json").symlink_to(self.root / "outside.json")
        with patch.object(store, "DATA_ROOT", self.storage), \
                patch.object(store, "dataset_id", side_effect=lambda value: value), \
                patch.object(store, "preparation_identity") as identity:
            with self.assertRaises(store.DataUnavailable):
                store.prepared_manifest("package")
            identity.assert_not_called()


if __name__ == "__main__":
    unittest.main()
