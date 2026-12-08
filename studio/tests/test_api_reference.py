"""Ranking/metric conformance with the pinned benchmark's search primitive.

Controlled vectors isolate search semantics from encoder implementation. These
are test vectors, not fabricated benchmark measurements.
"""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sentence_transformers.util import semantic_search

from api import retrieval


class ReferenceConformanceTests(unittest.TestCase):
    def check_case(self, corpus, ids, gold):
        with tempfile.TemporaryDirectory() as tmp:
            query = np.asarray([corpus[0]], dtype=np.float32)
            candidates = np.asarray(corpus[1:], dtype=np.float32)
            objects = [{"id": rid, "row_id": rid, "level": "row", "table_id": "fixture", "label": rid, "text": f"conformance-{rid}"} for rid in ids[1:]]
            identity = {"id": "conformance", "revision": "controlled-vectors-v1", "dimension": len(corpus[0])}
            def encode(texts, recipe_id, role):
                vectors = query if role == "query" else candidates
                return {"embeddings": vectors, "metadata": {"inputs": [{"serialized_text": text} for text in texts]}}
            retrieval._indexes.clear()
            retrieval._embedding_documents.clear()
            retrieval._loaded_document_stores.clear()
            with patch("api.retrieval.recipe_metadata", return_value=identity), patch("workers.encoders.encode_texts", side_effect=encode):
                result, _ = retrieval.rank(objects, "query", "conformance", len(objects), Path(tmp))
            reference = semantic_search(torch.tensor(corpus[0], dtype=torch.float32), torch.tensor(corpus, dtype=torch.float32), top_k=len(corpus))[0]
            reference = [{"id": ids[item["corpus_id"]], "score": item["score"]} for item in reference if item["corpus_id"] != 0]
            # Upstream torch.topk does not specify a stable tie order. Studio
            # explicitly canonicalizes equal scores by object ID for replay.
            reference.sort(key=lambda item: (-round(item["score"], 6), item["id"]))
            studio = sorted(result["ranked_items"], key=lambda item: (-round(item["score"], 6), item["id"]))
            self.assertEqual([r["id"] for r in studio], [r["id"] for r in reference])
            self.assertNotIn(ids[0], [r["id"] for r in studio])
            np.testing.assert_allclose([r["score"] for r in studio], [r["score"] for r in reference], atol=1e-6)
            metric = retrieval._benchmark_metrics()
            studio_metrics = metric.compute_testcase_metrics(gold, [r["id"] for r in studio], (1, 3))
            reference_metrics = metric.compute_testcase_metrics(gold, [r["id"] for r in reference], (1, 3))
            self.assertEqual(studio_metrics, reference_metrics)
            retrieval._indexes.clear()
            retrieval._embedding_documents.clear()
            retrieval._loaded_document_stores.clear()

    def test_metrics_use_the_same_resolved_source_as_other_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            module = source / "benchmark_src/utils/benchmark_metrics.py"
            module.parent.mkdir(parents=True)
            module.write_text("SOURCE_MARKER = 'development-checkout'\n")
            with patch("integration.tembed.source.resolve_source", return_value=SimpleNamespace(root=str(source))):
                self.assertEqual(retrieval._benchmark_metrics().SOURCE_MARKER, "development-checkout")

    def test_distinct_scores_ids_self_exclusion_and_metric_parity(self):
        self.check_case([[1, 0, 0], [.8, .6, 0], [.6, .8, 0], [0, 0, 1]], ["query", "A", "B", "C"], ["B"])

    def test_ties_use_declared_stable_id_order_and_same_relevance(self):
        self.check_case([[1, 0], [1, 1], [1, -1], [-1, 0]], ["query", "B", "A", "C"], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
