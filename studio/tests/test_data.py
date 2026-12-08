"""Real artifact checks; skipped explicitly when data has not been prepared."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from studio_data import store
from studio_data import prediction


@unittest.skipUnless((store.DATA_ROOT / 'prepared/prediction-readiness/split.json').exists(), 'Prepare the pinned real scenario data first.')
class PreparedDataTests(unittest.TestCase):
    def test_serving_data_remains_identical_without_evaluation_labels(self):
        for sid in store.SCENARIO_IDS:
            baseline=store.load_scenario(sid)
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);target=root/'prepared'/sid;target.mkdir(parents=True)
                shutil.copyfile(store.DATA_ROOT/'prepared'/sid/'serving.json',target/'serving.json')
                shutil.copyfile(store.DATA_ROOT/'prepared'/sid/'manifest.json',target/'manifest.json')
                with patch.object(store,'DATA_ROOT',root):
                    self.assertEqual(store.load_scenario(sid),baseline)
                    with self.assertRaises(store.DataUnavailable):store.load_evaluation(sid)

    def test_changed_serving_bytes_are_rejected(self):
        sid='catalog-matching'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);target=root/'prepared'/sid;target.mkdir(parents=True)
            (target/'serving.json').write_text('{}')
            shutil.copyfile(store.DATA_ROOT/'prepared'/sid/'manifest.json',target/'manifest.json')
            with patch.object(store,'DATA_ROOT',root):
                with self.assertRaisesRegex(store.DataUnavailable,'does not match'):store.load_scenario(sid)

    def test_prediction_splits_are_disjoint_and_features_exclude_target(self):
        evaluation=store.load_evaluation('prediction-readiness');split=evaluation['split']
        parts=[set(split[k]) for k in ['train_ids','development_ids','test_ids']]
        self.assertEqual([len(x) for x in parts],[2048,256,512])
        self.assertFalse(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
        payload=store.load_scenario('prediction-readiness')
        self.assertNotIn('price',[c['id'] for c in payload['tables'][0]['columns']])
        for row in payload['tables'][0]['rows']:
            self.assertNotIn('price',row['values']);self.assertNotIn('id',row['values'])
            self.assertIn(row['source']['openml_row_id'],parts[2])
            self.assertIn(row['id'],evaluation['targets'])

    def test_catalog_labels_reference_real_rows_and_preserve_unknown_pairs(self):
        payload=store.load_scenario('catalog-matching');evaluation=store.load_evaluation('catalog-matching')
        ids={r['id'] for r in payload['tables'][0]['rows']}
        self.assertEqual(len(ids),4589)
        for pair in evaluation['pairs']:
            self.assertIn(pair['left_id'],ids);self.assertIn(pair['right_id'],ids)
            self.assertIn(pair['label'],[0,1]);self.assertIn(pair['split'],['train','valid','test'])
        self.assertLess(len(evaluation['pairs']),len(ids)*(len(ids)-1)//2)
        for row in payload['tables'][0]['rows']:
            self.assertEqual(set(row['values']),{'title','manufacturer','price'})

    def test_analytics_value_labels_have_actual_typed_source_occurrences(self):
        payload=store.load_scenario('grounded-analytics');evaluation=store.load_evaluation('grounded-analytics')
        tables={t['id']:t for t in payload['tables']}
        for query in evaluation['queries']:
            for target in query['value_targets']:
                values=[r['values'][target['column_id']] for r in tables[target['table_id']]['rows']]
                self.assertTrue(any(type(value)==type(target['value']) and value==target['value'] for value in values))

    @unittest.skipUnless((prediction.FOLDER/'models/raw-xgb.joblib').exists(),'Fit raw prediction artifact first.')
    def test_preprocessing_is_fitted_on_training_rows_only(self):
        # Keep XGBoost loading out of the shared API/unit-test process, just as
        # serving does. The child returns only plain preprocessing statistics.
        script = '''import json
from studio_data.prediction import _artifact
model,_,_=_artifact("raw-xgb")
pre=model.named_steps["preprocess"]
print(json.dumps({"numeric":pre.transformers_[0][2],"medians":pre.named_transformers_["numeric"].statistics_.tolist(),"categorical":pre.transformers_[1][2],"categories":[x.tolist() for x in pre.named_transformers_["categorical"].named_steps["encode"].categories_]}))
'''
        completed=subprocess.run([sys.executable,'-c',script],cwd=store.ROOT,capture_output=True,text=True,check=True)
        fitted=json.loads(completed.stdout)
        split=json.loads((prediction.FOLDER/'split.json').read_text())
        frame=pd.read_parquet(prediction.FOLDER/'features.parquet').iloc[split['train_ids']]
        numeric=fitted['numeric']
        self.assertTrue(np.allclose(fitted['medians'],frame[numeric].median().to_numpy()))
        categorical=fitted['categorical']
        actual=fitted['categories']
        for name,seen in zip(categorical,actual):self.assertEqual(set(seen),set(frame[name].dropna()))

    @unittest.skipUnless((prediction.FOLDER/'models/raw-xgb.joblib').exists(),'Fit raw prediction artifact first.')
    def test_what_if_inference_does_not_load_truth_and_has_no_error(self):
        payload=store.load_scenario('prediction-readiness');record=payload['tables'][0]['rows'][0]
        with patch.object(prediction,'load_evaluation',side_effect=AssertionError('Labels entered what-if inference')):
            output=prediction.predict(record['id'],['raw-xgb'],{'carat':record['values']['carat']+0.1})[0]
        self.assertEqual(output['status'],'completed');self.assertTrue(output['what_if'])
        self.assertIsNone(output['actual']);self.assertIsNone(output['error']);self.assertIsNone(output['absolute_error'])
        with self.assertRaisesRegex(ValueError,'forbidden'):prediction.predict(record['id'],['raw-xgb'],{'price':999})
        with self.assertRaisesRegex(ValueError,'finite'):prediction.predict(record['id'],['raw-xgb'],{'carat':float('nan')})

    @unittest.skipUnless((prediction.FOLDER/'models/raw-xgb.joblib').exists(),'Fit raw prediction artifact first.')
    def test_prediction_completes_without_evaluation_labels(self):
        record=store.load_scenario('prediction-readiness')['tables'][0]['rows'][0]
        with patch.object(prediction,'load_evaluation',side_effect=store.DataUnavailable('Labels intentionally absent')):
            output=prediction.predict(record['id'],['raw-xgb'])[0]
        self.assertEqual(output['status'],'completed')
        self.assertIsNone(output['actual']);self.assertIsNone(output['error'])
        self.assertIn('evaluation_unavailable',output['metadata'])
        self.assertFalse(output['metadata']['embedding_quality_claim'])

    @unittest.skipUnless((prediction.FOLDER/'models/minilm-xgb.joblib').exists(),'Fit embedding prediction artifact first.')
    def test_encoder_configuration_drift_is_rejected_before_model_loading(self):
        with patch.object(prediction,'encoder_identity',return_value={'different_checkpoint':True}):
            with patch.object(prediction,'_read_model',side_effect=AssertionError('Incompatible artifact loaded')):
                with self.assertRaisesRegex(store.DataUnavailable,'encoder or serialization'):
                    prediction._artifact('minilm-xgb')

    def test_encoder_identity_includes_all_config_files_device_and_dimension(self):
        from workers.encoders import recipe_metadata
        metadata=recipe_metadata('minilm')
        identity=prediction.encoder_identity()['encoder']
        for key in ('files_sha256','device','dimension'):
            self.assertEqual(identity[key],metadata[key])
        changed={**metadata,'files_sha256':{**metadata['files_sha256'],'tokenizer_config.json':'changed'}}
        with patch('workers.encoders.recipe_metadata',return_value=changed):
            self.assertNotEqual(prediction.encoder_identity()['encoder'],identity)

    @unittest.skipUnless((prediction.FOLDER/'models/evaluation.json').exists(),'Fit prediction artifacts first.')
    def test_prediction_selection_uses_development_metrics(self):
        evaluation=store.load_evaluation('prediction-readiness')
        for recipe_id,spec in prediction.model_manifest()['recipes'].items():
            metric=evaluation['development_metrics'][recipe_id]
            self.assertEqual(metric['quality'],spec['metrics']['development']['rmse'])
            self.assertNotEqual(metric['quality'],spec['metrics']['rmse'])
            self.assertEqual(metric['direction'],'lower')
            self.assertIn('excludes outer',metric['latency_scope'])

    @unittest.skipUnless((prediction.FOLDER/'models/evaluation.json').exists(),'Fit prediction artifacts first.')
    def test_prediction_label_identity_drift_is_rejected(self):
        fitted=prediction.model_manifest()
        fitted['evaluation_labels_sha256']='different-targets'
        with patch.object(prediction,'model_manifest',return_value=fitted):
            with self.assertRaisesRegex(store.DataUnavailable,'labels differ'):
                store.load_evaluation('prediction-readiness')

    @unittest.skipUnless((prediction.FOLDER/'models/evaluation.json').exists(),'Fit prediction artifacts first.')
    def test_error_distribution_counts_measured_test_outputs(self):
        for rid,spec in prediction.model_manifest()['recipes'].items():
            dist=prediction.error_distribution(rid)
            self.assertEqual(sum(b['count'] for b in dist['bins']),512)
            self.assertEqual(dist['count'],512)
            self.assertEqual(dist['source_sha256'],spec['prediction_artifacts']['test']['sha256'])
            self.assertEqual(dist['split'],'held_out_test')
            self.assertLessEqual(dist['quantiles']['0.5'],dist['quantiles']['0.95'])


if __name__=='__main__':unittest.main()
