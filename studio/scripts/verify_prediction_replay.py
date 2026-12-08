#!/usr/bin/env python3
"""Compare saved held-out outputs with genuine single-record serving inference."""

from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import json
    import numpy as np
    import pandas as pd
    from studio_data.prediction import FOLDER, model_manifest, predict, predict_features
    from studio_data.store import write_json, sha256
    frame=pd.read_parquet(FOLDER/'features.parquet')
    manifest=model_manifest()
    checks={}
    for recipe in manifest['recipes']:
        saved=json.loads((FOLDER/'models'/f'{recipe}-test-predictions.json').read_text())['records']
        differences=[];repeat_differences=[];edited=[]
        for index in [0,len(saved)//2,len(saved)-1]:
            record=saved[index];row=int(record['record_id'].split(':')[1])
            actual,_,_,_=predict_features(recipe,frame.iloc[[row]])
            repeated,_,_,_=predict_features(recipe,frame.iloc[[row]])
            differences.append(abs(float(actual[0])-record['prediction']))
            repeat_differences.append(abs(float(actual[0])-float(repeated[0])))
            change=predict(record['record_id'],[recipe],{'carat':float(frame.iloc[row].carat)+0.1})[0]
            assert change['status']=='completed',change
            assert change['actual'] is change['error'] is change['absolute_error'] is None
            edited.append({'record_id':record['record_id'],'prediction':change['prediction'],'actual':None,'what_if':True})
        checks[recipe]={'sampled_test_positions':[0,len(saved)//2,len(saved)-1],'max_saved_batch_vs_live_single_absolute_difference':max(differences),'max_repeated_single_absolute_difference':max(repeat_differences),'what_if_checks':edited,'repeated_single_tolerance_usd':0.001,'batch_single_tolerance_usd':0.01,'repeated_single_pass':max(repeat_differences)<=.001,'saved_batch_single_pass':max(differences)<=.01,'interpretation':'Batch versus single-record floating point differences are checked within one cent; identical single-record repeats use a stricter 0.001 USD tolerance.'}
        checks[recipe].update(artifact_sha256=manifest['recipes'][recipe]['artifact_sha256'],evaluation_sha256=sha256(FOLDER/'models/evaluation.json'),split_identity=manifest['split_identity'])
        print(recipe,checks[recipe],flush=True)
    write_json(FOLDER/'models/serving-consistency.json',checks)
    assert all(x['repeated_single_pass'] for x in checks.values()),'Repeated identical serving request changed predictions'
    assert all(x['saved_batch_single_pass'] for x in checks.values()),'Saved batch and live single-record predictions differ by more than one cent'


if __name__=='__main__':main()
