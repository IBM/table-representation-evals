"""Exploration must not silently reuse labels for a different user goal."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from api.engine import Engine
from api.models import RunRequest
from test_api import fixture, test_capabilities


class ExplorationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        patcher = patch("api.engine.capabilities", test_capabilities)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.label_loads = []
        self.engine = Engine(Path(self.temp.name),
                             data_loader=lambda sid: fixture(sid),
                             evaluation_loader=self.labels)
        self.addCleanup(self.engine.close)

    def labels(self, sid):
        self.label_loads.append(sid)
        return {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1}]}

    def request(self, **changes):
        return RunRequest(**{"scenario_id": "catalog-matching", "operation": "search",
                             "level": "row", "record_id": "A1", "recipe_ids": ["tfidf"],
                             **changes})

    def test_exploration_preserves_rankings_without_loading_or_showing_labels(self):
        scored = self.engine.submit(self.request(), wait=True)
        self.label_loads.clear()
        explored = self.engine.submit(self.request(evaluation_mode="exploration"), wait=True)
        self.assertEqual(explored["status"], "completed")
        self.assertFalse(self.label_loads)
        self.assertIsNotNone(scored["results"][0]["metrics"])
        self.assertIsNone(explored["results"][0]["metrics"])
        a, b = scored["results"][0], explored["results"][0]
        self.assertEqual([(x["id"], x["score"]) for x in a["ranked_items"]],
                         [(x["id"], x["score"]) for x in b["ranked_items"]])
        self.assertNotEqual(scored["provenance"]["content_hash"], explored["provenance"]["content_hash"])
        self.assertEqual(explored["outcome"]["evaluation_mode"], "exploration")
        self.assertTrue(explored["warnings"])

    def test_exploration_never_selects_from_quality_calibration(self):
        request = self.request(evaluation_mode="exploration", policy="task_aware")
        with patch.object(self.engine, "_development", side_effect=AssertionError("Quality must not be consulted")):
            run = self.engine.submit(request, wait=True)
        self.assertEqual(run["status"], "completed")
        self.assertTrue(run["selection"]["fallback"])
        self.assertIsNone(run["selection"]["evidence"])
        self.assertFalse(run["selection"]["budget_verified"])
        self.assertIn("not a measured recommendation", run["selection"]["reason"])


if __name__ == "__main__":
    unittest.main()
