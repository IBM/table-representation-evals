#!/usr/bin/env python3
"""Verify measured outputs against exact split/targets; optionally add evidence hashes."""

from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import numpy as np
    from studio_data.prediction import artifact_folder, model_manifest
    from studio_data.regression import training_data
    from studio_data.store import record_model_evidence, sha256, write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-identities',action='store_true')
    parser.add_argument('--dataset',default='prediction-readiness')
    args=parser.parse_args()
    FOLDER=artifact_folder(args.dataset)
    context=training_data(args.dataset)
    row_ids=context['row_ids']
    manifest=model_manifest(args.dataset)
    for name in ('split','targets'):
        assert sha256(FOLDER/f'{name}.json')==manifest[f'{name}_sha256'],f'{name} artifact changed'
    assert sha256(FOLDER/'features.parquet')==manifest['features_sha256'],'Feature artifact changed'
    split=json.loads((FOLDER/'split.json').read_text())
    labels=np.array(json.loads((FOLDER/'targets.json').read_text())['values'],dtype=float)
    evaluation=json.loads((FOLDER/'evaluation.json').read_text())
    expected_test={row_ids[i]:float(labels[i]) for i in split['test_ids']}
    assert evaluation['targets']==expected_test,'Serving evaluation targets differ from measured source targets'
    assert evaluation['split']['identity']==manifest['split_identity']
    for rid,spec in manifest['recipes'].items():
        for part,key in [('development','development_ids'),('test','test_ids')]:
            path=FOLDER/'models'/f'{rid}-{part}-predictions.json'
            value=json.loads(path.read_text());rows=value['records']
            assert value['recipe_id']==rid and value['split_identity']==manifest['split_identity']
            assert [r['record_id'] for r in rows]==[row_ids[i] for i in split[key]]
            truth=np.array([r['actual'] for r in rows]);pred=np.array([r['prediction'] for r in rows])
            assert np.array_equal(truth,labels[split[key]]) and np.isfinite(pred).all()
            expected=spec['metrics'] if part=='test' else spec['metrics']['development']
            assert np.isclose(np.sqrt(np.mean((pred-truth)**2)),expected['rmse'],rtol=0,atol=1e-9)
            assert np.isclose(np.mean(np.abs(pred-truth)),expected['mae'],rtol=0,atol=1e-9)
            reference={'path':path.name,'sha256':sha256(path)}
            if args.record_identities:
                spec.setdefault('prediction_artifacts',{})[part]=reference
            else:
                assert spec['prediction_artifacts'][part]==reference,'Prediction file identity changed'
    reference=sha256(FOLDER/'evaluation.json')
    if args.record_identities:
        manifest['evaluation_labels_sha256']=reference
        destination=FOLDER/'models/evaluation.json';write_json(destination,manifest)
        record_model_evidence(args.dataset, destination, list(manifest['recipes']))
    else:
        assert manifest['evaluation_labels_sha256']==reference,'Evaluation label identity changed'
    print('Verified source targets, split order, all development/test predictions, metric recomputation, and evidence identities for:',', '.join(manifest['recipes']))


if __name__=='__main__':main()
