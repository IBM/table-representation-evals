"""Dataset intake publishes only reviewed content and rejects oversized bodies."""

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.engine import Engine
from api.limits import IntakeBodyLimit
from api.main import create_app
from studio_data import registry, store
from studio_data.errors import InputValidationError
from test_api import test_capabilities


class IntakeAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        for target, name, value in ((store, "DATA_ROOT", root / "data"),
                                    (registry, "LOCAL_REGISTRY_PATH", root / "registry.json")):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for module in ("api.main.capabilities", "api.engine.capabilities"):
            patcher = patch(module, test_capabilities)
            patcher.start()
            self.addCleanup(patcher.stop)
        engine = Engine(root / "runs")
        self.client = TestClient(create_app(engine))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def specification(self):
        return {"title": "Independent records", "dataset_id": "independent-records",
                "left": {"name": "Source A", "csv_text": "id,name\na,desk lamp\nb,wooden chair\n", "id_column": "id"},
                "right": {"name": "Source B", "csv_text": "id,title\nx,desk lamp\ny,office chair\n", "id_column": "id"},
                "fields": [{"id": "title", "name": "Title", "left_column": "name", "right_column": "title"}]}

    def test_preview_publish_and_execute_without_label_claims(self):
        spec = self.specification()
        preview = self.client.post("/api/datasets/records/preview", json=spec)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertTrue(preview.json()["valid"])
        self.assertNotIn("independent-records", registry.dataset_ids())
        imported = self.client.post("/api/datasets/records/import",
                                    json={"spec": spec, "expected_fingerprint": preview.json()["fingerprint"]})
        self.assertEqual(imported.status_code, 200, imported.text)
        sid = imported.json()["scenario_id"]
        detail = self.client.get(f"/api/scenarios/{sid}")
        self.assertEqual(detail.status_code, 200, detail.text)
        request = detail.json()["default_request"]
        request["recipe_ids"] = ["tfidf"]
        result = self.client.post("/api/runs?wait=true", json=request)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["status"], "completed", result.text)
        self.assertIsNone(result.json()["results"][0]["metrics"])

    def test_content_changes_require_another_preview(self):
        spec = self.specification()
        fingerprint = self.client.post("/api/datasets/records/preview", json=spec).json()["fingerprint"]
        spec["right"]["csv_text"] += "z,other record\n"
        response = self.client.post("/api/datasets/records/import",
                                    json={"spec": spec, "expected_fingerprint": fingerprint})
        self.assertEqual(response.status_code, 422)
        self.assertIn("Preview", response.json()["detail"])
        self.assertNotIn("independent-records", registry.dataset_ids())

    def test_inspection_parses_quoted_headers(self):
        response = self.client.post("/api/datasets/records/inspect",
                                    json={"csv_text": 'id,"product,name"\n1,"lamp, blue"\n'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("product,name", response.json()["headers"])

    def test_unexpected_intake_failures_are_logged_without_http_disclosure(self):
        private_detail = "Cannot read /private/intake/secret.csv: private-test-token"
        record = self.specification()
        numeric = {"title": "Test numeric data",
                   "source": {"name": "Source", "csv_text": "id,x,target\na,1,2\n", "id_column": "id"},
                   "features": [{"id": "x", "name": "X", "column": "x"}],
                   "target": {"column": "target", "name": "Target", "unit": "units"},
                   "split": {"method": "random"}}
        operations = (
            ("inspect_csv", "/records/inspect", {"csv_text": "id,title\na,lamp\n"}),
            ("preview_records", "/records/preview", record),
            ("import_records", "/records/import", {"spec": record, "expected_fingerprint": "0" * 64}),
            ("preview_regression", "/regression/preview", numeric),
            ("import_regression", "/regression/import", {"spec": numeric, "expected_fingerprint": "0" * 64}),
        )
        for function, route, body in operations:
            for failure in (ValueError, RuntimeError, OSError):
                with self.subTest(function=function, failure=failure.__name__), \
                     patch("api.intake." + function, side_effect=failure(private_detail)), \
                     self.assertLogs("api.intake", level="ERROR") as diagnostics:
                    response = self.client.post("/api/datasets" + route, json=body)
                self.assertEqual(response.status_code, 500, response.text)
                self.assertNotIn(private_detail, response.text)
                self.assertIn("Studio server log", response.json()["detail"])
                self.assertIn(private_detail, "\n".join(diagnostics.output))

    def test_deliberate_intake_rejection_retains_actionable_guidance(self):
        explanation = "The dataset ID is already registered with different content; choose a new ID."
        with patch("api.intake.import_records", side_effect=InputValidationError(explanation)):
            response = self.client.post("/api/datasets/records/import",
                                        json={"spec": self.specification(), "expected_fingerprint": "0" * 64})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], explanation)


class IntakeLimitTests(unittest.TestCase):
    def test_streamed_body_limit_does_not_trust_content_length(self):
        messages = iter([{"type": "http.request", "body": b"x" * 40, "more_body": True},
                         {"type": "http.request", "body": b"x" * 40, "more_body": False}])
        sent = []
        async def receive():
            return next(messages)
        async def send(message):
            sent.append(message)
        async def application(scope, receive, send):
            self.fail("Oversized body must not reach JSON parsing.")
        scope = {"type": "http", "method": "POST", "path": "/api/datasets/records/preview",
                 "headers": [(b"content-length", b"1")]}
        asyncio.run(IntakeBodyLimit(application, max_bytes=64)(scope, receive, send))
        self.assertEqual(sent[0]["status"], 413)


if __name__ == "__main__":
    unittest.main()
