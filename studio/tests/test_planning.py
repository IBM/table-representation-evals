"""Use-case plans must distinguish capability, labels, and measured evidence."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from api import planning
from studio_data import registry


CAPABILITIES = [
    {"id": "tfidf", "label": "TF-IDF", "kind": "lexical", "available": True,
     "operations": ["search", "compare"], "levels": ["table", "column", "cell", "row", "workflow"]},
    {"id": "minilm", "label": "MiniLM", "kind": "encoder", "available": True,
     "operations": ["search", "compare"], "levels": ["table", "column", "cell", "row", "workflow"]},
    {"id": "exact", "label": "Exact relationship check", "kind": "exact", "available": True,
     "operations": ["compare"], "levels": ["table"]},
    {"id": "raw-xgb", "label": "Raw features + XGBoost", "kind": "predictor", "available": True,
     "operations": ["predict"], "levels": ["row"]},
    {"id": "not-installed", "label": "Optional encoder", "kind": "encoder", "available": False,
     "reason": "Model files are not installed.", "operations": ["search"], "levels": ["row"]},
]


def fixture():
    return {"id": "test-only", "metadata": {"target_column": "strength", "unit": "MPa"},
            "tables": [{"id": "table-a", "columns": [{"id": "name"}, {"id": "mass"}], "rows": [
                {"id": "A1", "values": {"name": "sample", "mass": 10}, "source": {"side": "A"}},
                {"id": "B1", "values": {"name": "sample", "mass": 10}, "source": {"side": "B"}},
            ]}], "examples": [{"id": "example-a", "query": "sample mass", "record_id": "A1", "table_id": "table-a"}]}


def annotations():
    return {"pairs": [{"left_id": "A1", "right_id": "B1", "label": 1, "split": "test"}],
            "queries": [{"id": "query-a", "query": "sample mass", "split": "evaluation",
                         "table_ids": ["table-a"], "column_ids": ["table-a::mass"]}],
            "targets": {"A1": 42.0, "B1": 43.0},
            "metadata": {"labels_complete": False}}


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.registry_path = self.root / "registry.json"
        self.registry_path.write_bytes(registry.REGISTRY_PATH.read_bytes())
        for owner, name, value in (
            (registry, "REGISTRY_PATH", self.registry_path),
            (registry, "LOCAL_REGISTRY_PATH", self.root / "local-registry.json"),
            (planning, "PLANS_ROOT", self.root / "plans"),
        ):
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def body(self, intent="match-records", **overrides):
        values = {
            "goal": {"intent_id": intent, "description": "Compare records from two sources", "record_relation": "same_entity"},
            "inputs": {"data_source": "example", "source_count": 2},
            "truth": {"labels": "partial", "definition": "The same entity"},
            "constraints": {"offline": True, "hardware": "cpu"},
        }
        for key, value in overrides.items():
            values[key].update(value)
        return planning.PlanRequest.model_validate(values)

    def preview(self, body=None, *, evaluation=None, recipes=None):
        return planning.preview_plan(body or self.body(), recipes if recipes is not None else CAPABILITIES,
                                     data_loader=lambda sid: fixture(),
                                     evaluation_loader=lambda sid: annotations() if evaluation is None else evaluation)

    def test_catalog_has_six_plain_language_intents_and_honest_expansion_status(self):
        catalog = planning.use_cases()
        self.assertEqual(len(catalog["use_cases"]), 6)
        enrichment = next(item for item in catalog["use_cases"] if item["id"] == "enrich-table")
        self.assertEqual(enrichment["support"], "upstream_only")
        self.assertIn("join correctness", " ".join(enrichment["limitations"]))

    def test_free_text_does_not_silently_select_a_task(self):
        result = self.preview(planning.PlanRequest(goal={"description": "Make my records better"}))
        self.assertEqual(result["status"], "needs_clarification")
        self.assertIsNone(result["task"])
        self.assertTrue(result["questions"])
        self.assertIsNone(result["run_request"])

    def test_identity_similarity_ambiguity_prevents_unreviewed_execution(self):
        result = self.preview(self.body(goal={"record_relation": "unsure"}))
        self.assertEqual(result["status"], "needs_clarification")
        self.assertIsNone(result["run_request"])
        self.assertFalse(result["evaluation"]["can_score"])

    def test_claiming_complete_labels_does_not_invent_annotations(self):
        result = self.preview(self.body(truth={"labels": "complete"}), evaluation={})
        self.assertEqual(result["status"], "exploration")
        self.assertFalse(result["evaluation"]["can_score"])
        self.assertEqual(result["evaluation"]["annotation_count"], 0)
        self.assertEqual(result["run_request"]["evaluation_mode"], "exploration")
        self.assertIn("not backed", " ".join(result["missing_evidence"]))

    def test_invalid_pair_references_do_not_enable_scoring(self):
        result = self.preview(evaluation={"pairs": [{"left_id": "A1", "right_id": "missing", "label": 1}]})
        self.assertFalse(result["evaluation"]["can_score"])
        self.assertEqual(result["evaluation"]["annotation_count"], 0)

    def test_no_labels_withholds_scoring_even_when_example_annotations_exist(self):
        for labels in ("none", "unknown"):
            with self.subTest(labels=labels):
                result = self.preview(self.body(truth={"labels": labels}))
                self.assertFalse(result["evaluation"]["can_score"])
                self.assertEqual(result["evaluation"]["annotation_count"], 1)
                self.assertEqual(result["evaluation"]["evidence_scope"], "example")
                self.assertEqual(result["run_request"]["evaluation_mode"], "exploration")
                self.assertEqual(result["recommendation"]["tier"], "insufficient")

    def test_identity_annotations_do_not_score_similarity_or_substitutes(self):
        for relation in ("similar", "substitute"):
            with self.subTest(relation=relation):
                result = self.preview(self.body(goal={"record_relation": relation}))
                self.assertEqual(result["status"], "exploration")
                self.assertFalse(result["evaluation"]["can_score"])
                self.assertEqual(result["run_request"]["evaluation_mode"], "exploration")
                self.assertIn("Identity annotations", " ".join(result["missing_evidence"]))
                self.assertEqual(result["run_request"]["candidate_scope"], "cross_source")
                self.assertIn("only candidates from the other source", " ".join(result["assumptions"]))

    def test_scored_example_is_a_starting_comparison_not_a_measured_winner(self):
        result = self.preview()
        self.assertEqual(result["status"], "ready")
        self.assertTrue(result["evaluation"]["can_score"])
        self.assertEqual(result["evaluation"]["evidence_scope"], "example")
        self.assertEqual(result["recommendation"]["tier"], "starter")
        self.assertEqual(result["run_request"]["evaluation_mode"], "annotated")
        self.assertEqual(result["run_request"]["candidate_scope"], "cross_source")
        self.assertNotIn("exact", [item["id"] for item in result["recommendation"]["recipes"]])
        self.assertEqual(result["recommendation"]["recipes"][0]["role"], "baseline")

    def test_partial_dataset_judgments_remain_partial_under_complete_claim(self):
        result = self.preview(self.body(truth={"labels": "complete"}))
        self.assertTrue(result["evaluation"]["can_score"])
        self.assertIn("remain unknown", " ".join(result["missing_evidence"]))

    def test_no_data_never_creates_evidence(self):
        result = self.preview(self.body(inputs={"data_source": "none"}))
        self.assertEqual(result["status"], "needs_data")
        self.assertIsNone(result["dataset"])
        self.assertIsNone(result["run_request"])
        self.assertFalse(result["evaluation"]["can_score"])

    def test_private_data_choice_does_not_silently_bind_an_acquired_example(self):
        result = self.preview(self.body(inputs={"data_source": "own", "dataset_id": "catalog-matching"}))
        self.assertEqual(result["status"], "needs_clarification")
        self.assertIsNone(result["dataset"])

    def test_imported_dataset_is_available_only_in_appropriate_input_choice(self):
        authored = json.loads(self.registry_path.read_text())
        authored["datasets"].append({
            "id": "private-records", "title": "Private record fixture", "task_ids": ["record-retrieval"],
            "origin": "real_imported", "preparation_handler": "imported",
            "specification": {"scenario_id": "private-records", "dataset": {}, "preparation": {"source_ids": []}},
        })
        authored["scenarios"].append({
            "id": "private-records", "title": "My records", "dataset_id": "private-records", "task_id": "record-retrieval",
        })
        self.registry_path.write_text(json.dumps(authored))
        result = self.preview(self.body(inputs={"data_source": "own", "dataset_id": "private-records"}), evaluation={})
        self.assertEqual(result["dataset"]["origin"], "real_imported")
        self.assertEqual(result["evaluation"]["evidence_scope"], "bound_dataset")
        self.assertEqual(result["run_request"]["evaluation_mode"], "exploration")
        self.assertNotIn("private-records", [item["id"] for item in self.preview()["compatible_datasets"]])

    def test_structure_uses_declared_oracle_without_external_labels(self):
        result = self.preview(self.body("preserve-relationships", truth={"labels": "none"}), evaluation={})
        self.assertTrue(result["evaluation"]["can_score"])
        self.assertEqual(result["run_request"]["operation"], "compare")
        self.assertIn("exact", [item["id"] for item in result["recommendation"]["recipes"]])
        self.assertEqual(result["evaluation"]["metrics"][0]["id"], "relation-equality")

    def test_workflow_plan_retains_discovery_and_annotation_scope(self):
        result = self.preview(self.body("find-fields-values"))
        self.assertEqual(result["task"]["level"], "workflow")
        self.assertIsNone(result["run_request"]["table_id"])
        self.assertIn("end-to-end", " ".join(result["assumptions"]))

    def test_prediction_target_mismatch_needs_review(self):
        result = self.preview(self.body("predict-number", inputs={"target_column": "wrong-target"}))
        self.assertEqual(result["status"], "needs_clarification")
        self.assertIsNone(result["run_request"])
        self.assertIn("strength", " ".join(result["questions"]))

    def test_unavailable_data_error_does_not_disclose_local_details(self):
        def unavailable(sid):
            raise planning.data.DataUnavailable("/private/sensitive/source/file.csv")
        result = planning.preview_plan(self.body(), CAPABILITIES, data_loader=unavailable)
        self.assertEqual(result["status"], "needs_data")
        self.assertNotIn("/private", json.dumps(result))

    def test_budget_and_hardware_constraints_are_not_measured_claims(self):
        gpu = {"id": "gpu-encoder", "label": "GPU", "available": True, "operations": ["search"],
               "levels": ["row"], "metadata": {"device": "cuda:0"}}
        result = self.preview(self.body(constraints={"budget_ms": 1}), recipes=[*CAPABILITIES, gpu])
        candidate = next(item for item in result["recommendation"]["recipes"] if item["id"] == "gpu-encoder")
        self.assertFalse(candidate["available"])
        self.assertIn("no candidate is claimed", " ".join(result["assumptions"]))

    def test_upstream_only_task_cannot_be_registered_as_interactive(self):
        result = self.preview(self.body("enrich-table"))
        self.assertEqual(result["status"], "unsupported")
        self.assertIsNone(result["run_request"])
        with self.assertRaisesRegex(ValueError, "resolved"):
            planning.create_scenario(planning.ScenarioFromPlan(id="enrich-mine", title="Enrich",
                                                              plan=self.body("enrich-table")), CAPABILITIES)

    def test_draft_roundtrip_update_and_deletion(self):
        saved = planning.save_draft(planning.DraftRequest(title="My evaluation", plan=self.body()))
        self.assertEqual(planning.get_draft(saved["id"]), saved)
        updated = planning.save_draft(planning.DraftRequest(id=saved["id"], title="Reviewed evaluation",
                                                           plan=self.body(truth={"labels": "none"})))
        self.assertEqual(updated["created_at"], saved["created_at"])
        self.assertEqual(len(planning.list_drafts()["drafts"]), 1)
        self.assertEqual(updated["plan"]["truth"]["labels"], "none")
        self.assertTrue(planning.delete_draft(saved["id"])["deleted"])
        with self.assertRaises(KeyError):
            planning.get_draft(saved["id"])

    def test_draft_paths_versions_and_limit_are_validated(self):
        with self.assertRaises(ValueError):
            planning.get_draft("../../private")
        with self.assertRaises(ValidationError):
            planning.PlanRequest.model_validate({"schema_version": "999"})
        with patch.object(planning, "MAX_DRAFTS", 1):
            saved = planning.save_draft(planning.DraftRequest(title="First", plan=self.body()))
            planning.save_draft(planning.DraftRequest(id=saved["id"], title="Updated", plan=self.body()))
            with self.assertRaisesRegex(ValueError, "limit"):
                planning.save_draft(planning.DraftRequest(title="Second", plan=self.body()))

    def test_draft_symlink_alias_cannot_read_replace_or_delete_another_draft(self):
        saved = planning.save_draft(planning.DraftRequest(title="Original", plan=self.body()))
        original = planning.PLANS_ROOT / (saved["id"] + ".json")
        before = original.read_bytes()
        alias = planning.PLANS_ROOT / "alias.json"
        alias.symlink_to(original)
        for operation in (lambda: planning.get_draft("alias"),
                          lambda: planning.save_draft(planning.DraftRequest(id="alias", title="Changed", plan=self.body())),
                          lambda: planning.delete_draft("alias")):
            with self.assertRaisesRegex(ValueError, "symbolic"):
                operation()
        self.assertEqual(original.read_bytes(), before)
        self.assertTrue(alias.is_symlink())

    def test_draft_write_does_not_follow_predictable_pending_symlink(self):
        planning.PLANS_ROOT.mkdir()
        outside = self.root / "untouched.json"
        outside.write_text("preserve")
        previous_temporary = planning.PLANS_ROOT / "reviewed.pending"
        previous_temporary.symlink_to(outside)
        saved = planning.save_draft(planning.DraftRequest(id="reviewed", title="Reviewed", plan=self.body()))
        self.assertEqual(planning.get_draft("reviewed"), saved)
        self.assertEqual(outside.read_text(), "preserve")
        self.assertTrue(previous_temporary.is_symlink())
        self.assertEqual(list(planning.PLANS_ROOT.glob(".draft-*.pending")), [])

    def test_custom_scenario_registers_only_reviewed_binding_and_exploration_policy(self):
        created = planning.create_scenario(
            planning.ScenarioFromPlan(id="custom-similarity", title="Explore similar records",
                                      plan=self.body(goal={"record_relation": "similar"})),
            CAPABILITIES, data_loader=lambda sid: fixture(), evaluation_loader=lambda sid: annotations())
        scenario = created["scenario"]
        self.assertEqual(scenario["dataset_id"], "catalog-matching")
        self.assertEqual(scenario["task_id"], "record-retrieval")
        self.assertEqual(scenario["default_request"]["evaluation_mode"], "exploration")
        self.assertIn("custom-similarity", registry.scenario_ids())
        with self.assertRaisesRegex(ValueError, "resolved"):
            planning.create_scenario(planning.ScenarioFromPlan(
                id="ambiguous-records", title="Unreviewed", plan=self.body(goal={"record_relation": "unsure"})),
                CAPABILITIES, data_loader=lambda sid: fixture(), evaluation_loader=lambda sid: annotations())

    def test_plan_identity_is_stable_and_changes_with_reviewed_assumptions(self):
        first = self.preview()
        self.assertEqual(first["id"], self.preview()["id"])
        self.assertNotEqual(first["id"], self.preview(self.body(truth={"labels": "none"}))["id"])


if __name__ == "__main__":
    unittest.main()
