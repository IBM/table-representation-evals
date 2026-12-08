from __future__ import annotations

import argparse
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from integration.tembed.serialization import serialize_rows
from workers.encoders import encode_texts, recipe_metadata
from workers.native_predictor import NativePredictor
from .store import DATA_ROOT, benchmark_provenance, canonical_hash, record_model_evidence, sha256, verified_artifact, write_json

FOLDER=DATA_ROOT / "prepared" / "prediction-readiness"


def error_metrics(truth,prediction):
    errors=np.asarray(prediction,dtype=float)-np.asarray(truth,dtype=float)
    if not np.isfinite(errors).all():raise ValueError("Non-finite prediction errors")
    return {"rmse":float(np.sqrt(np.mean(errors**2))),"mae":float(np.mean(np.abs(errors))),"count":len(errors)}


def main():
    # Spawned encoder workers import this entry module. Keep XGBoost/BLAS
    # initialization in the parent so incompatible OpenMP runtimes do not load
    # into the neural worker before Torch.
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBRegressor
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes",nargs="+",default=["raw-xgb","minilm-xgb","tabdpt"],choices=["raw-xgb","minilm-xgb","tabdpt"])
    args=parser.parse_args()
    folder=FOLDER / "models";folder.mkdir(parents=True,exist_ok=True)
    split=json.loads(verified_artifact("prediction-readiness", "split").read_text())
    frame=pd.read_parquet(verified_artifact("prediction-readiness", "features"))
    labels=np.array(json.loads(verified_artifact("prediction-readiness", "targets").read_text())["values"],dtype=float)
    verified_artifact("prediction-readiness", "evaluation")
    assert "price" not in frame.columns
    ids={name:split[key] for name,key in [("train","train_ids"),("development","development_ids"),("test","test_ids")]}
    assert not (set(ids['train'])&set(ids['development']) or set(ids['train'])&set(ids['test']) or set(ids['development'])&set(ids['test']))
    X={name:frame.iloc[index].reset_index(drop=True) for name,index in ids.items()}
    y={name:labels[index] for name,index in ids.items()}
    target=folder / "evaluation.json"
    manifest=json.loads(target.read_text()) if target.exists() else {"schema_version":2,"recipes":{}}
    if manifest.get("schema_version") != 2:
        raise ValueError("Historical prediction evidence requires its original checkout; use a new artifact directory for this version.")
    if manifest.get("split_identity") not in (None,split["identity"]):raise ValueError("Existing models use a different split; choose a new artifact directory.")
    benchmark = benchmark_provenance()
    if manifest.get("benchmark", {}).get("source_hash") not in (None, benchmark["source_hash"]):
        raise ValueError("Existing models use different benchmark source; choose a new artifact directory before refitting.")
    for name, path in (("split", FOLDER/'split.json'), ("features", FOLDER/'features.parquet'), ("targets", FOLDER/'targets.json')):
        if manifest.get(f"{name}_sha256") not in (None, sha256(path)):
            raise ValueError("Existing models use different preparation artifacts; choose a new artifact directory.")
    manifest.update({"status":"measured","split_identity":split["identity"],"split_sha256":sha256(FOLDER/'split.json'),"features_sha256":sha256(FOLDER/'features.parquet'),"targets_sha256":sha256(FOLDER/'targets.json'),"feature_names":list(frame.columns),"counts":{k:len(v) for k,v in ids.items()},"target":"price","unit":"USD","selection_protocol":"Fixed declared hyperparameters; no tuning on development/test. Development metrics are available for selection policy, final test remains separate.","scope":split["scope"],"benchmark":benchmark})
    manifest['evaluation_labels_sha256']=sha256(FOLDER/'evaluation.json')
    config={"n_estimators":200,"max_depth":5,"learning_rate":0.06,"subsample":0.9,"colsample_bytree":0.9,"random_state":42,"n_jobs":4,"objective":"reg:squarederror","tree_method":"hist"}
    embeddings=None;encoder_evidence=None
    for rid in args.recipes:
        print(f"Fitting {rid}: train={len(X['train'])}, development={len(X['development'])}, test={len(X['test'])}",flush=True)
        start=perf_counter()
        preprocessing_ms=0.0
        if rid=="raw-xgb":
            categories=[c for c in frame if str(frame[c].dtype)=='category' or pd.api.types.is_string_dtype(frame[c].dtype)]
            numbers=[c for c in frame if c not in categories]
            pre=ColumnTransformer([("numeric",SimpleImputer(strategy="median"),numbers),("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categories)])
            model=Pipeline([("preprocess",pre),("predictor",XGBRegressor(**config))])
            model.fit(X['train'],y['train']);inputs=X
            recipe={"kind":"raw_feature_prediction","xgboost":config,"preprocessing":"Numeric median imputation; categorical most-frequent imputation and one-hot encoding; fitted only on training rows."}
        elif rid=="minilm-xgb":
            before=perf_counter()
            order=[*ids['train'],*ids['development'],*ids['test']]
            texts=serialize_rows(json.loads(frame.iloc[order].to_json(orient="records")),columns=list(frame.columns))
            encoded=encode_texts(texts,'minilm',role='document')
            encoder_evidence=encoded['metadata'];vectors=encoded['embeddings'];a,b=len(ids['train']),len(ids['train'])+len(ids['development'])
            embeddings={'train':vectors[:a],'development':vectors[a:b],'test':vectors[b:]}
            np.savez_compressed(folder/'minilm-features.npz',row_ids=np.array(order),embeddings=vectors)
            write_json(folder/'minilm-encoding.json',encoder_evidence)
            preprocessing_ms=(perf_counter()-before)*1000
            model=XGBRegressor(**config);model.fit(embeddings['train'],y['train']);inputs=embeddings
            from .prediction import encoder_identity
            recipe={"kind":"embedding_prediction","encoder":recipe_metadata('minilm'),"encoder_identity":encoder_identity(),"xgboost":config,"serialization":"TEmBed convert_row_to_string over feature columns only","preprocessing_ms":preprocessing_ms,"encoding_artifact_sha256":sha256(folder/'minilm-features.npz')}
        else:
            model=NativePredictor(target_name='price').fit(X['train'],y['train']);inputs=X
            recipe={"kind":"native_prediction","native":model.metadata,"embedding_quality_claim":False}
        fit_ms=(perf_counter()-start)*1000
        predicted={};batch_ms={}
        for part in ('development','test'):
            before=perf_counter();predicted[part]=np.asarray(model.predict(inputs[part]),dtype=float);batch_ms[part]=(perf_counter()-before)*1000
            print(rid,part,error_metrics(y[part],predicted[part]),f"batch_ms={batch_ms[part]:.1f}",flush=True)
        # Measure actual single-record requests; never label batch time/row as request latency.
        latency=[]
        for _ in range(5):
            before=perf_counter()
            if rid=='minilm-xgb':
                text=serialize_rows(json.loads(X['development'].iloc[:1].to_json(orient='records')),columns=list(frame.columns))
                value=encode_texts(text,'minilm',role='document')['embeddings'];model.predict(value)
            else:model.predict(X['development'].iloc[:1])
            latency.append((perf_counter()-before)*1000)
        if rid=='tabdpt':recipe['native']=model.metadata
        artifact=folder/f'{rid}.joblib';joblib.dump(model,artifact)
        metrics={**error_metrics(y['test'],predicted['test']),"test_count":len(y['test']),"development":error_metrics(y['development'],predicted['development']),"split_identity":split['identity'],"scope":split['scope'],"unit":"USD"}
        spec={"artifact":artifact.name,"artifact_sha256":sha256(artifact),"configuration":recipe,"metrics":metrics,"timings":{"fit_ms":fit_ms,"preprocessing_ms":preprocessing_ms,"batch_predict_ms":batch_ms,"warm_single_request_ms":latency,"warm_p50_ms":float(np.median(latency)),"warm_p95_ms":float(np.quantile(latency,.95))},"counts":{"attempted_test":len(y['test']),"completed_test":len(predicted['test']),"failed_test":0},"input_identity":canonical_hash({"train_ids":ids['train'],"features":manifest['features_sha256'],"targets":manifest['targets_sha256']})}
        manifest['recipes'][rid]=spec
        for part in ('development','test'):
            predictions_path=folder/f'{rid}-{part}-predictions.json'
            write_json(predictions_path,{"split_identity":split['identity'],"recipe_id":rid,"records":[{"record_id":f'diamonds:{index}',"actual":float(truth),"prediction":float(pred)} for index,truth,pred in zip(ids[part],y[part],predicted[part])]})
            spec.setdefault('prediction_artifacts',{})[part]={'path':predictions_path.name,'sha256':sha256(predictions_path)}
        write_json(target,manifest)
        record_model_evidence("prediction-readiness", target, list(manifest['recipes']))
        print(f"Saved {rid} artifact and held-out evidence",flush=True)


if __name__=='__main__':main()
