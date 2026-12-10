"""HTTP comparison lifecycle executes the same engine and retained run traces."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import data
from api.engine import Engine
from api.main import create_app
from test_api import fixture, test_capabilities


class ExperimentAPITests(unittest.TestCase):
    def test_unsaved_exploration_plan_cannot_request_scored_comparisons(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = Engine(Path(directory))
            with TestClient(create_app(engine)) as client:
                body = {"scenario_id": "catalog-matching", "operation": "search", "level": "row",
                        "recipe_ids": ["tfidf"], "evaluation_mode": "exploration"}
                for endpoint in ("/api/experiments/preview", "/api/experiments"):
                    for split in ("development", "evaluation"):
                        with self.subTest(endpoint=endpoint, split=split):
                            response = client.post(endpoint, json={**body, "split": split})
                            self.assertEqual(response.status_code, 422)
                            self.assertIn("exploration", response.text)

    def test_preview_run_report_and_trace_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = fixture("catalog-matching")
            evaluation = {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"}]}
            def load(sid):
                if sid != "catalog-matching":
                    raise data.DataUnavailable("No fixture is prepared.")
                return payload
            engine = Engine(Path(directory), data_loader=load, evaluation_loader=lambda sid: evaluation)
            with patch("api.engine.capabilities", test_capabilities), patch("api.experiments.capabilities", test_capabilities), TestClient(create_app(engine)) as client:
                body = {"scenario_id": "catalog-matching", "operation": "search", "level": "row", "recipe_ids": ["tfidf"],
                        "split": "evaluation", "limit": 1, "variants": [{"id": "cross-source", "candidate_scope": "cross_source"}]}
                preview = client.post("/api/experiments/preview", json=body)
                self.assertEqual(preview.status_code, 200, preview.text)
                created = client.post("/api/experiments", params={"expected_preview_id": preview.json()["preview_id"]}, json=body)
                self.assertEqual(created.status_code, 202, created.text)
                identifier = created.json()["id"]
                for _ in range(100):
                    response = client.get(f"/api/experiments/{identifier}")
                    job = response.json()
                    if job["status"] not in {"queued", "running"}:
                        break
                    time.sleep(.02)
                self.assertEqual(job["status"], "completed", job)
                self.assertEqual(job["coverage"]["scored"], 1, job)
                run = client.get(f"/api/runs/{job['cases'][0]['run_id']}").json()
                self.assertEqual(job["aggregates"][0]["quality_completed"], run["results"][0]["metrics"]["map"])
                self.assertEqual(run["request"]["evaluation_split"], "evaluation")
                self.assertEqual(run["request"]["candidate_scope"], "cross_source")
                self.assertEqual(client.get(f"/api/experiments/{identifier}/export").json(), job)
                self.assertEqual(client.get("/api/experiments").json()["experiments"][0]["id"], identifier)
                self.assertEqual(client.get("/api/experiments/invalid-id").status_code, 404)


if __name__ == "__main__":
    unittest.main()
