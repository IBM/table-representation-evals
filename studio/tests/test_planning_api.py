"""HTTP contracts for reviewed plans and private persisted drafts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import planning
from api.engine import Engine
from api.main import create_app
from studio_data import registry
from test_api import fixture, test_capabilities


class PlanningAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        for target, name, value in (
            (planning, "PLANS_ROOT", root / "plans"),
            (registry, "LOCAL_REGISTRY_PATH", root / "registry.json"),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("api.main.capabilities", test_capabilities)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = Engine(root / "runs", data_loader=fixture,
                             evaluation_loader=lambda sid: {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1}]})
        self.client = TestClient(create_app(self.engine))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def body(self):
        catalog = self.client.get("/api/use-cases").json()["use_cases"]
        intent = next(item["id"] for item in catalog if item["task_id"] == "record-retrieval")
        return {"goal": {"intent_id": intent, "description": "Find alternatives for review", "record_relation": "similar"},
                "inputs": {"data_source": "example", "dataset_id": "catalog-matching", "source_count": 2},
                "truth": {"labels": "none", "definition": "Similar enough for manual inspection"},
                "constraints": {"offline": True, "hardware": "cpu", "preparation": "minimal"}}

    def test_preview_withholds_identity_quality_for_similarity_goal(self):
        response = self.client.post("/api/plans/preview", json=self.body())
        self.assertEqual(response.status_code, 200, response.text)
        plan = response.json()
        self.assertEqual(plan["status"], "exploration")
        self.assertFalse(plan["evaluation"]["can_score"])
        self.assertEqual(plan["run_request"]["evaluation_mode"], "exploration")
        self.assertEqual(plan["run_request"]["candidate_scope"], "cross_source")
        self.assertNotEqual(plan["recommendation"]["tier"], "measured")

    def test_draft_roundtrip_delete_and_missing_status(self):
        response = self.client.post("/api/plans/drafts", json={"title": "Supplier alternatives", "plan": self.body()})
        self.assertEqual(response.status_code, 200, response.text)
        draft = response.json()
        draft_id = draft["id"]
        self.assertEqual(self.client.get(f"/api/plans/drafts/{draft_id}").json()["title"], "Supplier alternatives")
        self.assertTrue(self.client.get("/api/plans/drafts").json()["drafts"])
        self.assertEqual(self.client.delete(f"/api/plans/drafts/{draft_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/plans/drafts/{draft_id}").status_code, 404)

    def test_saved_scenario_retains_reviewed_exploration_policy(self):
        response = self.client.post("/api/plans/scenarios",
                                    json={"id": "supplier-alternatives", "title": "Supplier alternatives", "plan": self.body()})
        self.assertEqual(response.status_code, 200, response.text)
        scenario = registry.get_scenario("supplier-alternatives")
        self.assertEqual(scenario["default_request"]["evaluation_mode"], "exploration")
        self.assertEqual(scenario["dataset_id"], "catalog-matching")


if __name__ == "__main__":
    unittest.main()
