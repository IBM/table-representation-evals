#!/usr/bin/env python3
"""Measure development-selected uniform and heterogeneous composed workflows."""

from pathlib import Path
import argparse
import copy
from datetime import datetime, timezone
import json
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

RECIPES=('tfidf','minilm','e5','granite')
STAGES=('table','column','cell')


def score_case(query,run,k,recipe_id=None):
    from api.evaluate import required_levels
    results=[r for r in run.get('results',[]) if recipe_id is None or r['recipe_id']==recipe_id]
    completed={r['level']:r for r in results if r.get('status')=='completed'}
    required=required_levels(query,'workflow')
    all_executed=set(completed)==set(STAGES)
    stages={}
    for stage in STAGES:
        result=completed.get(stage)
        metric=result.get('metrics') if result else None
        recall=metric['recall_at_k'].get(str(k),metric['recall_at_k'].get(k,0)) if metric else 0
        phases=result.get('metadata',{}).get('phases_ms',{}) if result else {}
        stages[stage]={'annotated':stage in required,'executed':result is not None,'scored':bool(metric),
                       'map':float(metric['map']) if metric else 0.0,'recall_at_k':float(recall),
                       'recovered':bool(metric) and recall==1,
                       'recipe_id':result['recipe_id'] if result else None,
                       'query_and_search_ms':sum(phases.get(p,0) for p in ('query_encode','search')) if result else None}
    success=all_executed and all(stages[s]['recovered'] for s in required)
    return {'query_id':query['id'],'run_id':run.get('id'),'status':run.get('status'),
            'all_three_stages_executed':all_executed,'required_annotated_stages':sorted(required),
            'all_three_stages_labeled':required==set(STAGES),'annotated_subset_recovered':success,
            'full_three_stage_recovered':success if required==set(STAGES) else None,
            'stages':stages,'errors':run.get('errors',[]),'selection':run.get('selection'),
            'run_provenance':run.get('provenance'),
            'end_to_end_ms':run.get('timings',{}).get('total_ms') if recipe_id is None else None,
            'end_to_end_scope':'One complete held-out workflow request.' if recipe_id is None else 'Not attributed per recipe: development requests jointly execute all four uniform recipes; stage timing remains measured per recipe.'}


def percentile(values,fraction):
    if not values:return None
    values=sorted(values);position=(len(values)-1)*fraction;low=int(position);high=min(low+1,len(values)-1)
    return values[low]+(values[high]-values[low])*(position-low)


def aggregate(cases,k):
    complete=[c for c in cases if c['all_three_stages_executed']]
    full=[c for c in cases if c['all_three_stages_labeled']]
    summary={'attempted':len(cases),'completed':len(complete),'failed':len(cases)-len(complete),
             'annotated_subset_recovery_rate':sum(c['annotated_subset_recovered'] for c in cases)/len(cases) if cases else None,
             'fully_labeled_query_count':len(full),'partially_labeled_query_count':len(cases)-len(full),
             'full_three_stage_recovery_rate':sum(c['full_three_stage_recovered'] for c in full)/len(full) if full else None,
             'per_stage':{},'denominator':'All attempted eligible queries; missing/failed execution contributes zero. Full-three-stage recovery uses only queries with all three stages labeled and includes failed executions in that denominator.'}
    for stage in STAGES:
        eligible=[c['stages'][stage] for c in cases if c['stages'][stage]['annotated']]
        timings=[c['stages'][stage]['query_and_search_ms'] for c in cases if c['stages'][stage]['executed']]
        warm=timings[1:] or timings
        summary['per_stage'][stage]={'annotated_queries':len(eligible),'scored':sum(c['scored'] for c in eligible),
            'MAP_at_k':statistics.mean(c['map'] for c in eligible) if eligible else None,
            'mean_recall_at_k':statistics.mean(c['recall_at_k'] for c in eligible) if eligible else None,
            'target_recovery_rate':statistics.mean(c['recovered'] for c in eligible) if eligible else None,
            'observed_warm_query_search_p95_ms':percentile(warm,.95),
            'attempted_operator_budget_overruns':sum(x>100 for x in timings)}
    timings=[c['end_to_end_ms'] for c in cases if c['end_to_end_ms'] is not None]
    summary['observed_end_to_end_p50_ms']=percentile(timings,.5)
    summary['observed_end_to_end_p95_ms']=percentile(timings,.95)
    summary['end_to_end_scope']=cases[0]['end_to_end_scope'] if cases else None
    summary['k']=k
    return summary


def self_check():
    query={'id':'check','table_ids':['t'],'column_ids':['c'],'value_targets':[{'value':1}]}
    good={'status':'completed','metrics':{'map':1,'recall_at_k':{'10':1}},'recipe_id':'x','metadata':{}}
    missing={'results':[{**good,'level':s} for s in ('table','column')]}
    assert not score_case(query,missing,10)['annotated_subset_recovered']
    complete={'results':[{**good,'level':s} for s in STAGES]}
    partial=score_case({**query,'value_targets':[]},complete,10)
    assert partial['annotated_subset_recovered'] and partial['full_three_stage_recovered'] is None
    summary=aggregate([score_case(query,missing,10),score_case(query,complete,10)],10)
    assert summary['annotated_subset_recovery_rate']==.5 and summary['full_three_stage_recovery_rate']==.5
    print('Workflow denominator, missing-stage, and partial-annotation checks passed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.self_check:self_check();return
    from api import data,retrieval
    from api.engine import Engine
    from api.evaluate import artifact_reference,select_queries
    from api.models import RunRequest
    from studio_data.store import write_json,sha256
    k=10;budget=100.0
    full=data.load_evaluation('grounded-analytics');payload=data.load_scenario('grounded-analytics')
    dev_queries,dev_labels=select_queries('grounded-analytics',full,'development','table',16)
    test_queries,test_labels=select_queries('grounded-analytics',full,'evaluation','table',24)
    assert not {q['id'] for q in dev_queries}&{q['id'] for q in test_queries}
    active_labels=dev_labels
    engine=Engine(evaluation_loader=lambda sid:active_labels)
    try:
        created=datetime.now(timezone.utc)
        destination=args.output or engine.artifact_root.parent/'evidence'/f"workflow-{created.strftime('%Y%m%dT%H%M%S%fZ')}"
        destination.mkdir(parents=True,exist_ok=False)
        calibration_path=engine.calibration_path
        calibration=json.loads(calibration_path.read_text())
        data_hash=retrieval.digest({'tables':payload['tables'],'metadata':payload.get('metadata',{})})
        feasible={};calibrations={}
        for stage in STAGES:
            profile=calibration[f'grounded-analytics:{stage}']
            assert profile['split']=='development' and profile['data_hash']==data_hash,'Calibration split/data mismatch'
            calibrations[stage]=profile
        for rid in RECIPES:
            profiles=[calibrations[s]['recipes'][rid] for s in STAGES]
            identity=retrieval.recipe_metadata(rid)
            assert all(p['recipe_identity']==identity for p in profiles),'Calibration recipe identity changed'
            feasible[rid]=all(p.get('completed',0)>0 and p['latency_p95_ms']<=budget for p in profiles)
        if not any(feasible.values()):raise RuntimeError('No fixed uniform recipe satisfies every measured operator budget.')
        heterogeneous_plan={stage:min((rid for rid in RECIPES if calibrations[stage]['recipes'][rid]['latency_p95_ms']<=budget),
                             key=lambda rid:(-calibrations[stage]['recipes'][rid]['quality'],calibrations[stage]['recipes'][rid]['latency_p95_ms'],rid)) for stage in STAGES}
        frozen_calibration=destination/'stage-calibration.json';write_json(frozen_calibration,calibration)
        engine.calibration_path=frozen_calibration
        fixed_reference=None
        for path in sorted((engine.artifact_root/'evaluations').glob('grounded-analytics-table-evaluation-*/evaluation.json'),reverse=True):
            candidate=json.loads(path.read_text())
            if candidate.get('query_ids')==[q['id'] for q in test_queries] and candidate.get('data_hash')==data_hash and candidate.get('k')==k:
                fixed_reference=artifact_reference(path);break
        if fixed_reference is None:raise RuntimeError('No matching held-out table evaluation exists for the predeclared24 queries.')
        plan={'created_at':created.isoformat(),'k':k,'per_operator_budget_ms':budget,'recipes':list(RECIPES),
              'development_query_ids':[q['id'] for q in dev_queries],'heldout_query_ids':[q['id'] for q in test_queries],
              'heldout_table_evaluation':fixed_reference,'data_hash':data_hash,'data_provenance':payload['metadata'],
              'development_evaluation_hash':retrieval.digest(dev_labels),'heldout_evaluation_hash':retrieval.digest(test_labels),
              'calibration_source_sha256':sha256(calibration_path),'frozen_calibration_sha256':sha256(frozen_calibration),
              'uniform_budget_feasible':feasible,'source':engine._code,'benchmark':engine._benchmark,
              'heterogeneous_stage_plan':heterogeneous_plan,
              'selection_protocol':'Among uniform recipes feasible under the frozen development per-operator p95 budget, maximize development composed annotated-subset recovery; ties choose the lowest sum of frozen development operator p95, then stable recipe ID. No held-out outcomes enter selection.',
              'heterogeneous_protocol':'Use the existing static per-stage task-aware policy with the frozen development profiles and100ms per operator. No per-query adaptation.',
              'limitations':['All3 operators must execute. Partial annotations support only recovery of the annotated subset; fully3-stage-labeled results use their own declared denominator. Neither metric is SQL correctness.','One discovered top table restricts downstream candidates; global stage calibration transfers to that restricted scope.','The100ms bound refers to each measured warm operator; it is not an end-to-end service guarantee.','The16 development and24 held-out questions are fixed bounded slices, not a full benchmark rerun.']}
        write_json(destination/'plan.json',plan)
        print('Frozen workflow plan',destination,flush=True)
        dev_cases={r:[] for r in RECIPES};heldout={'uniform':[],'heterogeneous':[]};started=time.perf_counter()
        for query in dev_queries:
            request=RunRequest(scenario_id='grounded-analytics',operation='search',level='workflow',recipe_ids=list(RECIPES),
                               query=query['query'],evaluation_query_id=query['id'],k=k,policy='fixed')
            try:run=engine.submit(request,wait=True,force=True)
            except Exception as exc:run={'results':[],'status':'failed','errors':[str(exc)]}
            for rid in RECIPES:dev_cases[rid].append(score_case(query,run,k,rid))
            write_json(destination/'development-cases.json',dev_cases)
            print('development',query['id'],run.get('status'),run.get('id'),flush=True)
        dev_summary={rid:aggregate(cases,k) for rid,cases in dev_cases.items()}
        candidates=[rid for rid in RECIPES if feasible[rid]]
        def selection_key(rid):
            return (-dev_summary[rid]['annotated_subset_recovery_rate'],sum(calibrations[s]['recipes'][rid]['latency_p95_ms'] for s in STAGES),rid)
        chosen=min(candidates,key=selection_key)
        selection={'selected_uniform_recipe':chosen,'development_summary':dev_summary,'uniform_budget_feasible':feasible,
                   'primary_quality_ties':[rid for rid in candidates if dev_summary[rid]['annotated_subset_recovery_rate']==dev_summary[chosen]['annotated_subset_recovery_rate']],
                   'selected_before_heldout_execution':True,'selection_protocol':plan['selection_protocol']}
        write_json(destination/'development-selection.json',selection)
        print('Frozen uniform choice',chosen,'development recoveries',{r:v['annotated_subset_recovery_rate'] for r,v in dev_summary.items()},flush=True)
        active_labels=test_labels
        for query in test_queries:
            for name in ('uniform','heterogeneous'):
                request=RunRequest(scenario_id='grounded-analytics',operation='search',level='workflow',
                                   recipe_ids=[chosen] if name=='uniform' else list(RECIPES),query=query['query'],
                                   evaluation_query_id=query['id'],k=k,policy='fixed' if name=='uniform' else 'task_aware',budget_ms=budget)
                try:run=engine.submit(request,wait=True,force=True)
                except Exception as exc:run={'results':[],'status':'failed','errors':[str(exc)]}
                case=score_case(query,run,k)
                if name=='heterogeneous' and run.get('selection',{}).get('fallback'):
                    raise RuntimeError('Heterogeneous plan used fallback instead of frozen measured calibration.')
                if name=='heterogeneous' and run.get('selection',{}).get('operator_plan'):
                    observed_plan={operator['level']:operator['recipe_ids'][0] for operator in run['selection']['operator_plan']}
                    if observed_plan!=heterogeneous_plan:
                        raise RuntimeError('The observed operator plan differs from the frozen development plan.')
                heldout[name].append(case)
                write_json(destination/'heldout-cases.json',heldout)
                print('heldout',name,query['id'],run.get('status'),run.get('id'),flush=True)
        summaries={name:aggregate(cases,k) for name,cases in heldout.items()}
        paired={'uniform_only':0,'heterogeneous_only':0,'both_recovered':0,'neither_recovered':0}
        for a,b in zip(heldout['uniform'],heldout['heterogeneous']):
            assert a['query_id']==b['query_id']
            key='both_recovered' if a['annotated_subset_recovered'] and b['annotated_subset_recovered'] else 'uniform_only' if a['annotated_subset_recovered'] else 'heterogeneous_only' if b['annotated_subset_recovered'] else 'neither_recovered'
            paired[key]+=1
        report={**plan,**selection,'elapsed_seconds':time.perf_counter()-started,'heldout_summary':summaries,
                'paired_annotated_recovery':paired,'trace_ids':{'development':list(dict.fromkeys(c['run_id'] for cases in dev_cases.values() for c in cases if c['run_id'])),
                'heldout':{name:[c['run_id'] for c in cases if c['run_id']] for name,cases in heldout.items()}},
                'reproduce':'.venv/bin/python scripts/evaluate_workflow.py'}
        write_json(destination/'evaluation.json',report)
        print(json.dumps({'artifact':str(destination/'evaluation.json'),'uniform_recipe':chosen,'heldout_summary':summaries,'paired':paired},indent=2),flush=True)
    finally:engine.close()


if __name__=='__main__':main()
