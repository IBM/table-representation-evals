"""Regression intake and dataset isolation with explicitly synthetic fixtures."""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pydantic import ValidationError

from studio_data import prediction, prepare, regression, registry, store, train_prediction

AIRFOIL_ARCHIVE = store.DATA_ROOT / "raw/airfoil-self-noise.zip"


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.authored = self.root / "registry.json"
        self.authored.write_text(registry.REGISTRY_PATH.read_text())
        self.local = self.root / "local.json"
        self.data_root = self.root / "data"
        self.source = {"source_hash": "test-source", "revision": "test", "repository_url": "https://example.invalid/test", "dirty": False, "adapter_version": "test"}
        for owner, key, value in ((registry, "REGISTRY_PATH", self.authored), (registry, "LOCAL_REGISTRY_PATH", self.local),
                                  (store, "DATA_ROOT", self.data_root), (prepare, "DATA_ROOT", self.data_root)):
            ctx = patch.object(owner, key, value); ctx.start(); self.addCleanup(ctx.stop)
        for owner in (store, prepare, prediction):
            ctx = patch.object(owner, "benchmark_provenance", return_value=self.source);ctx.start();self.addCleanup(ctx.stop)

    def spec(self, identifier="numeric-fixture", unit="MPa", offset=0):
        lines = ["sample,x,y,outcome,split,group"]
        for i in range(50):
            part = "train" if i < 30 else "valid" if i < 40 else "test"
            lines.append(f"r{i},{i},{i % 7},{i * 2 + offset},{part},g{i//2}")
        return {"title": "Synthetic test-only measurements", "dataset_id": identifier,
                "source": {"name": "Test-only source", "csv_text": "\n".join(lines), "id_column": "sample"},
                "features": [{"id": "x", "name": "X", "column": "x"}, {"id": "y", "name": "Y", "column": "y"}],
                "target": {"column": "outcome", "name": "Measured outcome", "unit": unit},
                "split": {"method": "provided", "column": "split", "group_columns": ["group"]}}

    def publish(self, spec=None):
        spec = spec or self.spec()
        preview = regression.preview_regression(spec)
        self.assertTrue(preview["valid"], preview["diagnostics"])
        return regression.import_regression(spec, preview["fingerprint"])

    def precise_spec(self):
        spec = self.spec("precision-fixture")
        lines = ["sample,x,y,outcome,split,group"]
        for i in range(50):
            part = "train" if i < 30 else "valid" if i < 40 else "test"
            small = repr((i + 1) * 1e-12)
            precise = "" if i % 10 == 0 else repr(1.2345678901234567 + i)
            lines.append(f"r{i},{small},{precise},{i * 2},{part},g{i//2}")
        spec["source"]["csv_text"] = "\n".join(lines)
        return spec

    def fake_fit(self, identifier, prediction_value=2):
        context = regression.context(identifier)
        folder = context["folder"] / "models"
        folder.mkdir()
        (folder / "raw-xgb.joblib").write_text(str(prediction_value))
        test_rows = [{"record_id": context["row_ids"][i], "actual": float(i*2), "prediction": prediction_value} for i in context["split"]["test_ids"]]
        store.write_json(folder / "test.json", {"split_identity": context["split"]["identity"], "recipe_id": "raw-xgb", "records": test_rows})
        manifest = {"schema_version": 3, "benchmark": self.source, "data_identity": context["identity"],
                    "fitting_identity": regression.fitting_identity(), "target": "outcome", "unit": context["identity"]["unit"],
                    "feature_names": ["x", "y"], "split_identity": context["split"]["identity"],
                    "split_sha256": context["identity"]["artifacts"]["split"], "features_sha256": context["identity"]["artifacts"]["features"],
                    "counts": {part: len(context["split"][part+"_ids"]) for part in ("train", "development", "test")},
                    "evaluation_labels_sha256": store.sha256(context["folder"] / "evaluation.json"),
                    "error_bin_edges": [0, 50, 100, 150],
                    "recipes": {"raw-xgb": {"artifact": "raw-xgb.joblib", "artifact_sha256": store.sha256(folder/"raw-xgb.joblib"),
                    "configuration": {"kind": "synthetic_test_fixture"}, "metrics": {"development": {"rmse": 1.0}}, "timings": {"warm_p95_ms": 1.0},
                    "prediction_artifacts": {"test": {"path": "test.json", "sha256": store.sha256(folder/"test.json")}}}}}
        store.write_json(folder / "evaluation.json", manifest)
        store.record_model_evidence(identifier, folder / "evaluation.json", ["raw-xgb"])
        return manifest

    def test_preview_is_read_only_and_targets_are_separate_after_import(self):
        preview = regression.preview_regression(self.spec())
        self.assertTrue(preview["valid"])
        self.assertFalse(self.data_root.exists())
        result = self.publish()
        context = regression.training_data(result["dataset_id"])
        self.assertEqual(context["identity"]["unit"], "MPa")
        self.assertNotIn("outcome", context["frame"].columns)
        serving = store.load_scenario(result["dataset_id"])
        self.assertTrue(all("outcome" not in row["values"] for row in serving["tables"][0]["rows"]))
        evaluation = store.load_evaluation(result["dataset_id"])
        self.assertEqual(evaluation["row_ids"]["test"], [f"row:r{i}" for i in range(40,50)])
        self.assertEqual(evaluation["row_ids"]["development"], [f"row:r{i}" for i in range(30,40)])

    def test_import_and_live_prediction_preserve_precise_features_and_missing_values(self):
        identifier = self.publish(self.precise_spec())["dataset_id"]
        context = regression.training_data(identifier)
        rows = context["payload"]["tables"][0]["rows"]
        for row, position in zip(rows, context["split"]["test_ids"]):
            self.assertEqual(row["values"]["x"], (position + 1) * 1e-12)
            self.assertNotEqual(row["values"]["x"], 0.0)
            for name in context["frame"].columns:
                original = context["frame"].iloc[position][name]
                if pd.isna(original):
                    self.assertIsNone(row["values"][name])
                else:
                    self.assertEqual(row["values"][name], original)
            self.assertEqual(json.loads(json.dumps(row["values"], allow_nan=False)), row["values"])
        captured = []
        def predict_features(recipe, frame, *, dataset_id):
            self.assertEqual(dataset_id, identifier)
            captured.append(frame.copy())
            return np.array([1.0]), {}, {"metrics": {}, "artifact_sha256": "fixture", "configuration": {}}, {"unit": "MPa", "split_identity": "fixture"}
        with patch.object(prediction, "predict_features", side_effect=predict_features), patch.object(prediction, "error_distribution", return_value={}):
            result = prediction.predict("row:r40", ["raw-xgb"], dataset_id=identifier)[0]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(captured[0].iloc[0]["x"], context["frame"].iloc[40]["x"])
        self.assertTrue(pd.isna(captured[0].iloc[0]["y"]))
        self.assertEqual(result["features"], rows[0]["values"])

    def test_training_warm_request_and_inference_share_exact_numeric_serialization(self):
        from integration.tembed.serialization import upstream_utils
        identifier = self.publish(self.precise_spec())["dataset_id"]
        context = regression.training_data(identifier)
        calls = []
        def encode(texts, recipe_id, role):
            calls.append(list(texts))
            return {"embeddings": np.zeros((len(texts), 2)), "metadata": {}}
        model = SimpleNamespace(fit=lambda inputs, targets: None, predict=lambda inputs: np.zeros(len(inputs)))
        with (patch("xgboost.XGBRegressor", return_value=model),
              patch.object(train_prediction, "encode_texts", side_effect=encode),
              patch("workers.encoders.encode_texts", side_effect=encode),
              patch.object(train_prediction, "recipe_metadata", return_value={"id": "minilm"}),
              patch.object(prediction, "encoder_identity", return_value={"fixture": "serialization-only"}),
              patch.object(train_prediction, "benchmark_provenance", return_value=self.source),
              patch.object(train_prediction.joblib, "dump", side_effect=lambda model, path: Path(path).write_text("serialization fixture")),
              patch.object(prediction, "_read_model", return_value=model)):
            train_prediction.train(identifier, recipes=["minilm-xgb"])
            rows = context["payload"]["tables"][0]["rows"][:2]
            frame = pd.DataFrame([row["values"] for row in rows], columns=context["frame"].columns)
            prediction._predict_features_local("minilm-xgb", frame, identifier)
        order = [*context["split"]["train_ids"], *context["split"]["development_ids"], *context["split"]["test_ids"]]
        expected = [{"x": (i + 1) * 1e-12, "y": None if i % 10 == 0 else 1.2345678901234567 + i} for i in order]
        expected_text = [upstream_utils().convert_row_to_string(pd.Series(row, dtype=object)) for row in expected]
        self.assertEqual(calls[0], expected_text)
        self.assertEqual(calls[-1], [calls[0][order.index(40)], calls[0][order.index(41)]])
        for warm_call in calls[1:-1]:
            self.assertEqual(warm_call, [calls[0][order.index(30)]])
        self.assertEqual(len(calls), 7)

    def test_invalid_targets_features_ids_and_splits_cannot_publish(self):
        cases = []
        spec=self.spec();spec["features"][1]["id"]="x";cases.append(spec)
        spec=self.spec();spec["features"][0]["column"]="outcome";cases.append(spec)
        spec=self.spec();spec["source"]["csv_text"]=spec["source"]["csv_text"].replace("r0,0,0,0,train", "r0,0,0,nan,train");cases.append(spec)
        spec=self.spec();spec["source"]["csv_text"]=spec["source"]["csv_text"].replace("r0,0,0,0,train", "r0,inf,0,0,train");cases.append(spec)
        spec=self.spec();spec["source"]["csv_text"]=spec["source"]["csv_text"].replace("r1,1,1,2,train", "r0,1,1,2,train");cases.append(spec)
        spec=self.spec();spec["source"]["csv_text"]=spec["source"]["csv_text"].replace(",valid,", ",unknown,");cases.append(spec)
        spec=self.spec();spec["split"]["group_columns"]=["outcome"];cases.append(spec)
        for spec in cases:
            with self.subTest(spec=spec["features"]):
                preview=regression.preview_regression(spec)
                self.assertFalse(preview["valid"])
                with self.assertRaisesRegex(ValueError,"validation failed"):
                    regression.import_regression(spec,preview["fingerprint"])
        self.assertFalse(self.data_root.exists())

    def test_provided_groups_cannot_cross_splits(self):
        spec=self.spec();spec["source"]["csv_text"]=spec["source"]["csv_text"].replace("valid,g15", "valid,g0")
        preview=regression.preview_regression(spec)
        self.assertFalse(preview["valid"])
        self.assertTrue(any("overlap" in item["message"] for item in preview["diagnostics"]))

    def test_incidental_split_exception_details_stay_out_of_diagnostics(self):
        with patch.object(regression, "validate_split", side_effect=ValueError("private split context")):
            preview = regression.preview_regression(self.spec())
        self.assertFalse(preview["valid"])
        self.assertNotIn("private split context", json.dumps(preview))
        self.assertTrue(any(item["code"] == "invalid_split" for item in preview["diagnostics"]))

    def test_repeat_import_rejects_symlinked_manifests_and_artifacts(self):
        self.publish()
        folder = self.data_root / "prepared/numeric-fixture"
        for name in ("manifest.json", "features.parquet"):
            path = folder / name
            original = path.read_bytes()
            relocated = folder / ("original-" + name)
            path.rename(relocated)
            path.symlink_to(relocated)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "symbolic"):
                self.publish()
            self.assertEqual(relocated.read_bytes(), original)
            path.unlink(); relocated.rename(path)

    def test_group_and_random_splits_are_deterministic_and_disjoint(self):
        for method in ("group", "random"):
            spec=self.spec();spec["split"]={"method":method,"seed":42}
            if method=="group":spec["split"]["group_columns"]=["group"]
            first=regression.analyze(spec)
            self.assertTrue(first[1]["valid"],first[1]["diagnostics"])
            self.assertEqual(first[5],regression.analyze(spec)[5])
            parts=[set(first[5][name+"_ids"]) for name in ("train","development","test")]
            self.assertFalse(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
            self.assertEqual(len(set.union(*parts)),50)

    def test_import_is_immutable_idempotent_and_can_retry_registration(self):
        spec=self.spec();preview=regression.preview_regression(spec)
        with patch.object(registry,"register_package",side_effect=OSError("test interruption")):
            with self.assertRaises(OSError):regression.import_regression(spec,preview["fingerprint"])
        result=regression.import_regression(spec,preview["fingerprint"])
        self.assertEqual(result["dataset_id"],"numeric-fixture")
        self.assertTrue(regression.import_regression(spec,preview["fingerprint"])["already_exists"])
        with self.assertRaisesRegex(ValueError,"differs from its preview"):
            regression.import_regression(spec,"0"*64)
        path=self.data_root/"prepared/numeric-fixture/features.parquet";path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"immutable"):
            regression.import_regression(spec,preview["fingerprint"])
        self.assertEqual(path.read_bytes(),b"changed")

    def test_dataset_predictions_are_isolated_and_use_declared_units(self):
        self.publish();self.publish(self.spec("other-fixture","dB",100))
        self.fake_fit("numeric-fixture",2);self.fake_fit("other-fixture",7)
        def load(path,digest):
            return SimpleNamespace(predict=lambda frame: np.repeat(float(Path(path).read_text()),len(frame)))
        with patch.object(prediction,"_read_model",side_effect=load), patch.dict("os.environ",{"TEMBED_PREDICTION_IN_PROCESS":"1"}):
            def run(identifier):
                return prediction.predict("row:r40",["raw-xgb"],dataset_id=identifier)[0]
            with ThreadPoolExecutor(max_workers=2) as executor:
                values=list(executor.map(run,["numeric-fixture","other-fixture"]*3))
            self.assertEqual([item["prediction"] for item in values],[2,7]*3)
            self.assertEqual([item["unit"] for item in values],["MPa","dB"]*3)
            with patch.object(prediction,"load_evaluation",side_effect=AssertionError("Truth entered what-if inference")):
                edited=prediction.predict("row:r40",["raw-xgb"],{"x":12},dataset_id="numeric-fixture")[0]
            self.assertEqual(edited["status"],"completed")
            self.assertIsNone(edited["actual"]);self.assertIsNone(edited["error"])
            with self.assertRaisesRegex(ValueError,"Unknown held-out"):
                prediction.predict("row:r0",["raw-xgb"],dataset_id="numeric-fixture")
            with self.assertRaisesRegex(ValueError,"forbidden"):
                prediction.predict("row:r40",["raw-xgb"],{"outcome":5},dataset_id="numeric-fixture")

    def test_model_path_and_contract_drift_are_rejected(self):
        self.publish();manifest=self.fake_fit("numeric-fixture")
        self.assertEqual(prediction.model_manifest("numeric-fixture")["unit"],"MPa")
        identity=regression.context("numeric-fixture")
        for field,new in (("unit","USD"),("target","different"),("feature_schema",[]),("dataset_id","other")):
            changed=copy.deepcopy(identity);changed["identity"][field]=new
            with patch.object(regression,"context",return_value=changed):
                with self.assertRaisesRegex(store.DataUnavailable,"fitted contract"):
                    prediction.model_manifest("numeric-fixture")
        manifest["recipes"]["raw-xgb"]["artifact"]="../../escape.joblib"
        with patch.object(prediction,"model_manifest",return_value=manifest):
            with self.assertRaisesRegex(store.DataUnavailable,"escapes"):
                prediction._artifact("raw-xgb",dataset_id="numeric-fixture")

    def test_availability_is_per_dataset_and_import_retry_allows_own_fitted_evidence(self):
        self.publish();self.publish(self.spec("unfitted"));self.fake_fit("numeric-fixture")
        available={item["id"]:item["available"] for item in prediction.recipes("numeric-fixture")}
        self.assertTrue(available["raw-xgb"]);self.assertFalse(available["tabdpt"])
        self.assertFalse(any(item["available"] for item in prediction.recipes("unfitted")))
        self.assertTrue(self.publish()["already_exists"])

    def test_worker_call_carries_selected_dataset(self):
        pool=SimpleNamespace(call=lambda fn,*args: args)
        with patch.object(prediction,"_POOL",pool),patch.dict("os.environ",{"TEMBED_PREDICTION_IN_PROCESS":"0"}):
            result=prediction.predict_features("raw-xgb",pd.DataFrame({"x":[1]}),dataset_id="selected-fixture")
        self.assertEqual(result[-1],"selected-fixture")

    @unittest.skipUnless(AIRFOIL_ARCHIVE.exists(),"Acquire pinned Airfoil first.")
    def test_real_airfoil_retains_groups_target_and_source_rows(self):
        with patch.object(prepare,"acquire",return_value={"airfoil-self-noise":AIRFOIL_ARCHIVE}):
            prepare.prepare_all(offline=True,dataset_ids=["airfoil-self-noise"])
        context=regression.training_data("airfoil-self-noise")
        self.assertEqual(context["frame"].shape,(1503,5))
        self.assertEqual(context["identity"]["unit"],"dB")
        self.assertEqual([len(context["split"][part+"_ids"]) for part in ("train","development","test")],[887,303,313])
        groups=[set(map(tuple,context["frame"].iloc[context["split"][part+"_ids"],1:].to_numpy())) for part in ("train","development","test")]
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        self.assertNotIn("tabdpt",context["supported_recipes"])


if __name__=="__main__":unittest.main()
