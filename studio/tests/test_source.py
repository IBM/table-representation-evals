"""Exercise real Git trees for the enclosing benchmark source contract."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from integration.tembed.source import SourceError, resolve_source


class SourceContractTests(unittest.TestCase):
    def git(self, root, *args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
        ).strip()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("TEMBED_BENCHMARK_ROOT", None)
        self.source = Path(self.temp.name).resolve() / "tembed"
        self.root = self.source / "studio"
        self.root.mkdir(parents=True)
        self.git(self.source, "init", "-b", "main")
        for folder in ("benchmark_src", "configs", "approaches"):
            (self.source / folder).mkdir()
            (self.source / folder / "fixture.txt").write_text("fixture\n")
        (self.source / "run_experiments.py").write_text("# fixture\n")
        (self.source / ".gitignore").write_text("__pycache__/\n*.pyc\nstudio/artifacts/\n")
        self.contract = {
            "schema_version": 2, "path": "..", "url": "https://example.invalid/tembed.git",
            "adapter_version": "0.2.0", "reviewed_base_commit": "informational-only",
        }
        self.write_contract()
        self.commit_source()
        self.initial = resolve_source(studio_root=self.root)

    def write_contract(self):
        (self.root / "benchmark-source.json").write_text(json.dumps(self.contract))

    def commit_source(self):
        self.git(self.source, "add", ".")
        self.git(self.source, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-m", "Fixture revision")

    def test_parent_source_has_serializable_provenance_without_a_submodule(self):
        record = resolve_source(studio_root=self.root)
        self.assertEqual(record.revision, self.git(self.source, "rev-parse", "HEAD"))
        self.assertFalse(record.dirty)
        self.assertFalse(record.development_override)
        self.assertEqual(json.loads(json.dumps(asdict(record)))["root"], str(self.source))
        self.assertEqual(len(record.source_hash), 64)

    def test_ui_docs_and_generated_artifacts_do_not_dirty_benchmark(self):
        for relative in ("studio/ui/App.tsx", "studio/docs/tour.md", "studio/artifacts/run.json", "README.md", "approaches/README.md", "configs/guide.md"):
            path = self.source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("an unrelated edit")
        record = resolve_source(studio_root=self.root)
        self.assertFalse(record.dirty)
        self.assertEqual(record.source_hash, self.initial.source_hash)
        self.commit_source()
        committed = resolve_source(studio_root=self.root)
        self.assertNotEqual(committed.revision, self.initial.revision)
        self.assertEqual(committed.source_hash, self.initial.source_hash)

    def test_core_edits_fail_release_and_change_development_fingerprint(self):
        (self.source / "benchmark_src" / "fixture.txt").write_text("changed\n")
        with self.assertRaisesRegex(SourceError, "modified"):
            resolve_source(studio_root=self.root)
        record = resolve_source(studio_root=self.root, development=True)
        self.assertTrue(record.dirty)
        self.assertNotEqual(record.source_hash, self.initial.source_hash)

    def test_untracked_core_source_is_detected_but_ignored_bytecode_is_not(self):
        (self.source / "benchmark_src" / "fixture.pyc").write_bytes(b"cache")
        self.assertEqual(resolve_source(studio_root=self.root).source_hash, self.initial.source_hash)
        (self.source / "benchmark_src" / "unreviewed.py").write_text("# change\n")
        with self.assertRaisesRegex(SourceError, "modified"):
            resolve_source(studio_root=self.root)
        self.assertNotEqual(resolve_source(studio_root=self.root, development=True).source_hash, self.initial.source_hash)

    def test_clean_core_commit_is_supported_and_has_a_distinct_content_identity(self):
        (self.source / "run_experiments.py").write_text("# revised fixture\n")
        self.commit_source()
        record = resolve_source(studio_root=self.root)
        self.assertNotEqual(record.revision, self.initial.revision)
        self.assertNotEqual(record.source_hash, self.initial.source_hash)
        self.assertFalse(record.dirty)

    def test_source_hash_does_not_depend_on_checkout_location(self):
        clone = Path(self.temp.name) / "clone"
        self.git(self.source, "clone", "--no-hardlinks", str(self.source), str(clone))
        cloned = resolve_source(studio_root=clone / "studio")
        self.assertEqual(cloned.source_hash, self.initial.source_hash)

    def test_override_requires_explicit_development_mode(self):
        os.environ["TEMBED_BENCHMARK_ROOT"] = str(self.source)
        with self.assertRaisesRegex(SourceError, "requires explicit development"):
            resolve_source(studio_root=self.root)
        self.assertTrue(resolve_source(studio_root=self.root, development=True).development_override)

    def test_relative_override_uses_callers_working_directory(self):
        os.environ["TEMBED_BENCHMARK_ROOT"] = "tembed"
        previous = Path.cwd()
        try:
            os.chdir(self.temp.name)
            record = resolve_source(studio_root=self.root, development=True)
        finally:
            os.chdir(previous)
        self.assertEqual(record.root, str(self.source))

    def test_override_subdirectory_cannot_be_mistaken_for_repository_root(self):
        absent = self.source / "uninitialized"
        absent.mkdir()
        os.environ["TEMBED_BENCHMARK_ROOT"] = str(absent)
        with self.assertRaisesRegex(SourceError, "not a Git checkout"):
            resolve_source(studio_root=self.root, development=True)

    def test_old_or_incorrect_contract_fails_even_in_development(self):
        for values in ({"schema_version": 1}, {"path": "third_party/benchmark"}, {"adapter_version": ""}):
            with self.subTest(values=values):
                original = self.contract.copy()
                self.contract.update(values)
                self.write_contract()
                with self.assertRaises(SourceError):
                    resolve_source(studio_root=self.root, development=True)
                self.contract = original

    def test_missing_framework_tree_fails_development_check(self):
        (self.source / "run_experiments.py").unlink()
        with self.assertRaisesRegex(SourceError, "missing run_experiments.py"):
            resolve_source(studio_root=self.root, development=True)

    def test_optional_submodule_initialization_preserves_identity_and_edits_are_detected(self):
        dependency = Path(self.temp.name) / "dependency"
        dependency.mkdir()
        self.git(dependency, "init", "-b", "main")
        (dependency / "implementation.py").write_text("# source\n")
        self.git(dependency, "add", ".")
        self.git(dependency, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-m", "Dependency")
        self.git(self.source, "-c", "protocol.file.allow=always", "submodule", "add", str(dependency), "approaches/dependency")
        self.commit_source()
        initialized = resolve_source(studio_root=self.root)
        clone = Path(self.temp.name) / "uninitialized-clone"
        self.git(self.source, "clone", "--no-hardlinks", str(self.source), str(clone))
        self.assertEqual(resolve_source(studio_root=clone / "studio").source_hash, initialized.source_hash)
        (self.source / "approaches/dependency/implementation.py").write_text("# edited\n")
        with self.assertRaisesRegex(SourceError, "modified"):
            resolve_source(studio_root=self.root)
        self.assertNotEqual(resolve_source(studio_root=self.root, development=True).source_hash, initialized.source_hash)


class SerializationBoundaryTests(unittest.TestCase):
    def test_shared_serializers_preserve_outputs_without_neural_imports(self):
        # A fresh process catches transitive imports even when other test modules
        # have already imported model packages into the test runner.
        code = r"""
import importlib.abc
import json
import sys

class RejectNeuralImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "sentence_transformers", "transformers"}:
            raise AssertionError(f"Lexical serialization imported {fullname}")

sys.meta_path.insert(0, RejectNeuralImports())
from integration.tembed.serialization import serialize_rows, serialize_table, serialize_column, serialize_value
rows = [{"name": "desk | lamp", "count": 2}, {"name": "chair", "count": 0}]
outputs = {
    "rows": serialize_rows(rows),
    "markdown": serialize_table(rows, max_rows=1),
    "csv": serialize_table(rows, max_rows=1, format="csv"),
    "column": serialize_column("name", ["lamp", "lamp", "chair", ""]),
    "value": serialize_value("name", "lamp"),
}
assert not {"torch", "sentence_transformers", "transformers"}.intersection(sys.modules)
print(json.dumps(outputs))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
            capture_output=True, text=True, check=True, timeout=30,
        )
        self.assertEqual(json.loads(completed.stdout), {
            "rows": ["name: desk | lamp; count: 2", "name: chair; count: 0"],
            "markdown": "| name | count |\n| --- | --- |\n| desk | lamp | 2 |\n",
            "csv": "name,count\ndesk | lamp,2\n",
            "column": "name:lamp | chair",
            "value": "name: lamp",
        })


if __name__ == "__main__":
    unittest.main()
