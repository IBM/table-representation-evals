"""Conformance to inspected upstream configuration and aggregate-only evidence."""

import ast
from pathlib import Path
from typing import Optional
import unittest

from omegaconf import OmegaConf
from pydantic import ValidationError

from integration.tembed.bridge import (
    BenchmarkExportRequest, BenchmarkImportRequest, benchmark_catalog,
    export_benchmark, import_benchmark,
)


class BridgeTests(unittest.TestCase):
    def test_catalog_reads_real_upstream_declarations(self):
        catalog = benchmark_catalog()
        row = next(item for item in catalog["tasks"] if item["id"] == "row_similarity_search")
        self.assertIn("Amazon-Google", row["datasets"])
        self.assertIn("DBLP-ACM", row["datasets"])
        tfidf = next(item for item in catalog["approaches"] if item["id"] == "tfidf")
        self.assertNotIn("row_similarity_search", tfidf["supported_tasks"])
        self.assertEqual(len(catalog["source"]["source_hash"]), 64)

    def test_export_expands_with_actual_upstream_job_builder(self):
        # Execute the exact inspected builder definitions, without importing
        # optional Typer CLI dependencies or invoking benchmark/model code.
        root = Path(__file__).resolve().parents[2]
        source = ast.parse((root / "run_experiments.py").read_text())
        functions = [node for node in source.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("_load_yaml", "_build_jobs")]
        namespace = {"Path": Path, "Optional": Optional, "OmegaConf": OmegaConf}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(root / "run_experiments.py"), "exec"), namespace)
        for sid, dataset in (("catalog-matching", "Amazon-Google"), ("dblp-acm", "DBLP-ACM")):
            exported = export_benchmark(BenchmarkExportRequest(scenario_id=sid, recipe_ids=["minilm", "e5"], top_k=7))
            jobs = namespace["_build_jobs"](OmegaConf.create(exported["config"]), root, "results")
            self.assertEqual(len(jobs), 2)
            for job in jobs:
                self.assertEqual(job.task.task_name, "row_similarity_search")
                self.assertEqual(job.dataset_name, dataset)
                self.assertEqual(job.task.top_k, 7)
                self.assertIsNone(job.test_case_limit, "The export must not imply a query bound ignored by this runner.")
                self.assertEqual(job.approach.approach_name, "sentence_transformer")
                self.assertIn(exported["config"]["benchmark_output_dir"], job.output_dir)
            self.assertEqual(exported["protocol_equivalence"], "unverified")
            self.assertIn("full", " ".join(exported["limitations"]))
            self.assertEqual(exported["command"].split()[-1], exported["config"]["benchmark_output_dir"])

    def test_fresh_attempt_and_content_identity_are_separate(self):
        request = BenchmarkExportRequest(scenario_id="catalog-matching", recipe_ids=["minilm"])
        first, second = export_benchmark(request), export_benchmark(request)
        self.assertEqual(first["experiment_identity"], second["experiment_identity"])
        self.assertNotEqual(first["output_directory"], second["output_directory"])
        third = export_benchmark(request.model_copy(update={"top_k": 5}))
        self.assertNotEqual(first["experiment_identity"], third["experiment_identity"])

    def test_unsupported_task_recipe_and_ignored_parameter_are_rejected(self):
        for values in ({"recipe_ids": ["tfidf"]}, {"recipe_ids": ["minilm", "minilm"]},
                       {"recipe_ids": ["minilm"], "max_queries": 3}):
            with self.assertRaises(ValidationError):
                BenchmarkExportRequest(scenario_id="catalog-matching", **values)
        with self.assertRaisesRegex(ValueError, "record retrieval"):
            export_benchmark(BenchmarkExportRequest(scenario_id="grounded-analytics", recipe_ids=["minilm"]))

    def test_aggregate_import_retains_unknown_provenance_without_cases(self):
        result = import_benchmark(BenchmarkImportRequest(results={"task": "row_similarity_search", "dataset": "Amazon-Google",
                                                                  "approach": "sentence_transformer", "MAP": 0.7,
                                                                  "unknown_note": "Supplied metadata"},
            source={"source_hash": "claimed-hash"}, resolved_config="task:\n  task_name: row_similarity_search\ndataset_name: Amazon-Google\napproach:\n  approach_name: sentence_transformer\n"))
        self.assertEqual(result["aggregates"], {"MAP": 0.7})
        self.assertEqual(result["unmapped_fields"], {"unknown_note": "Supplied metadata"})
        self.assertEqual(result["cases"], [])
        self.assertEqual(result["provenance"]["source_verification"], "supplied_unverified")
        self.assertIn("split_membership", result["missing_provenance"])
        missing = import_benchmark(BenchmarkImportRequest(results={"MAP": 0.2}))
        self.assertIsNone(missing["identity"]["task"])
        self.assertEqual(missing["provenance"]["source_verification"], "unknown")

    def test_import_rejects_config_conflicts_unsafe_yaml_and_aliases(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            import_benchmark(BenchmarkImportRequest(results={"task": "row_similarity_search"}, resolved_config={"task": {"task_name": "predictive_ml"}}))
        for config in ("!!python/object/apply:os.system ['false']", "value: &x [1, 2]\nother: *x\n"):
            with self.assertRaises(ValueError):
                import_benchmark(BenchmarkImportRequest(results={}, resolved_config=config))


if __name__ == "__main__":
    unittest.main()
