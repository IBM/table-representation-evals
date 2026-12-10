#!/usr/bin/env python3
"""Measure bounded structural triplets on frozen, authentic BIRD table samples.

python scripts/evaluate_structure.py
"""

from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
import math
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEEDS = (19, 42, 73)
CONDITIONS = ('rows', 'columns')
RECIPES = ('exact', 'tfidf', 'minilm', 'tarte')


def freeze_selection(payload):
    """Select by source identity and exact eligibility, never model outcomes."""
    from api import transforms
    from api.retrieval import digest
    selections=[]
    domains=sorted({table['database'] for table in payload['tables']})
    for domain in domains:
        skipped=[];chosen=None
        for table in sorted((t for t in payload['tables'] if t['database']==domain),key=lambda t:t['id']):
            anchor=transforms.frozen_sample(table)
            if len(anchor['rows'])<2 or len(anchor['columns'])<2:
                skipped.append({'table_id':table['id'],'reason':'Fewer than two sampled rows or columns.'})
                continue
            for column in sorted((c['id'] for c in anchor['columns'])):
                values={json.dumps(transforms.typed(r['values'].get(column)),sort_keys=True) for r in anchor['rows']}
                if len(values)<2:
                    continue
                verified=[]
                try:
                    for seed in SEEDS:
                        negative,info=transforms.apply(anchor,'shuffle',seed,column)
                        if transforms.canonical(anchor)==transforms.canonical(negative):
                            raise ValueError('Shuffle did not change the typed relation.')
                        if transforms.column_multisets(anchor)!=transforms.column_multisets(negative):
                            raise ValueError('Shuffle changed a column value collection.')
                        positives={}
                        for condition in CONDITIONS:
                            positive,positive_info=transforms.apply(anchor,condition,seed,column)
                            if transforms.canonical(anchor)!=transforms.canonical(positive):
                                raise ValueError('Benign permutation changed the typed relation.')
                            positives[condition]={'table_hash':digest(positive),'transformation':positive_info}
                        verified.append({'seed':seed,'negative_hash':digest(negative),'negative_transformation':info,
                                         'negative_witness':transforms.witness_comparison(anchor,negative,None),
                                         'positive_conditions':positives})
                except ValueError:
                    continue
                chosen={'domain':domain,'table_id':table['id'],'column_id':column,
                        'sample_row_ids':anchor['sample_row_ids'],'row_count':len(anchor['rows']),
                        'column_count':len(anchor['columns']),'source_table':table.get('selection'),
                        'anchor_hash':digest(anchor),'verified_seeds':verified,'skipped_tables':skipped}
                break
            if chosen:
                break
            skipped.append({'table_id':table['id'],'reason':'No varying column with a verified relation-changing shuffle for every fixed seed.'})
        if not chosen:
            raise ValueError(f'No eligible authentic table in domain {domain}')
        selections.append(chosen)
    return selections


def summarize(cases, recipe_ids):
    report={}
    for condition in CONDITIONS:
        report[condition]={}
        for rid in recipe_ids:
            rows=[c for c in cases if c['condition']==condition and c['recipe_id']==rid]
            completed=[c for c in rows if c['status']=='completed']
            margins=[c['triplet_margin'] for c in completed]
            passed=sum(c['triplet_pass'] for c in completed)
            report[condition][rid]={'attempted':len(rows),'completed':len(completed),'failed':len(rows)-len(completed),
                'strict_triplet_accuracy':passed/len(rows) if rows else None,
                'strict_triplet_accuracy_completed':passed/len(completed) if completed else None,
                'positive_margin_count':passed,'exact_tie_count':sum(c['tie'] for c in completed),
                'margin_above_1e_minus_6_count':sum(m>1e-6 for m in margins),
                'margin':{'mean':statistics.mean(margins),'median':statistics.median(margins),'minimum':min(margins),'maximum':max(margins)} if margins else None,
                'failed_cases':[{'table_id':c['table_id'],'seed':c['seed'],'reason':c.get('reason')} for c in rows if c['status']!='completed'],
                'denominator':'All attempted table/seed cases for this condition; execution failures count as unsuccessful. Completed-only accuracy is separate.'}
    return report


def main():
    from api import data, retrieval
    from api.engine import Engine, ROOT
    from api.models import RunRequest
    from studio_data.store import write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipes',nargs='+',choices=RECIPES,default=list(RECIPES))
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    if len(set(args.recipes))!=len(args.recipes):parser.error('Recipes must be unique.')
    payload=data.load_scenario('grounded-analytics')
    selections=freeze_selection(payload)
    created=datetime.now(timezone.utc)
    destination=args.output or ROOT/'artifacts/evidence'/f"structural-{created.strftime('%Y%m%dT%H%M%S%fZ')}"
    destination.mkdir(parents=True,exist_ok=False)
    engine=Engine()
    plan={'schema_version':'1.0','created_at':created.isoformat(),'scenario_id':'grounded-analytics',
          'selection_rule':'For each domain, choose the first stable table ID and then first stable varying column ID whose shuffle changes the typed relation for every declared seed. Eligibility uses source values and exact controls only; no model outcomes.',
          'seeds':list(SEEDS),'conditions':list(CONDITIONS),'recipes':args.recipes,'selections':selections,
          'data_hash':retrieval.digest({'tables':payload['tables'],'metadata':payload.get('metadata',{})}),
          'data_provenance':payload['metadata'],'source':engine._code,'benchmark':engine._benchmark,
          'metric_definition':'For rows or columns separately, selected benign similarity minus same-seed shuffled-negative similarity. Strict margin >0 passes; exact ties fail. All attempted cases are in the accuracy denominator.',
          'comparison_protocol':'Actual Engine compare outputs. Its four inputs are anchor, combined row+column positive, shuffled negative, and selected condition positive. The built-in combined triplet is retained only as auxiliary evidence, never substituted for condition scores.',
          'witness_policy':'Default first-row/first-two-column count chosen without model scores. An unchanged count for a negative is retained; eligibility uses exact typed relational inequality.',
          'limitations':['Three deterministically selected source tables; three fixed seeds; two benign conditions. No full TARGET or paper rerun.','Selections are purposive eligibility samples, not random table estimates. Seeds and conditions on the same table are correlated; no confidence intervals or statistical significance claim.','Scores and margins are compared within each recipe; binary exact equality and cosine similarities are not a common calibrated scale.','TARTE graph inputs and text-encoder serializations differ by their declared adapters. Token truncation and input traces remain in actual engine run evidence.']}
    write_json(destination/'selection.json',plan)
    selection_hash=retrieval.digest(plan)
    print(json.dumps({'frozen_selection':str(destination/'selection.json'),'selection_hash':selection_hash,'tables':[(s['table_id'],s['column_id']) for s in selections]}),flush=True)
    cases=[];trace_ids=[];started=time.perf_counter()
    try:
        for selection in selections:
            for seed in SEEDS:
                for condition in CONDITIONS:
                    request=RunRequest(scenario_id='grounded-analytics',operation='compare',recipe_ids=args.recipes,
                                       table_id=selection['table_id'],column_id=selection['column_id'],seed=seed,transformation=condition)
                    try:
                        run=engine.submit(request,wait=True,force=True)
                        trace_ids.append(run['id'])
                        by_recipe={r['recipe_id']:r for r in run['results']}
                        run_cases=[]
                        for rid in args.recipes:
                            case={'table_id':selection['table_id'],'domain':selection['domain'],'column_id':selection['column_id'],
                                  'seed':seed,'condition':condition,'recipe_id':rid,'run_id':run['id'],
                                  'run_content_hash':run['provenance']['content_hash'],'recipe_identity':run['provenance']['recipe_identity'].get(rid)}
                            result=by_recipe.get(rid)
                            if not result or result.get('status')!='completed':
                                case.update(status='failed',reason=run.get('errors') or 'No completed recipe result.')
                            else:
                                positive=float(result['selected_similarity']);negative=float(result['similarities']['shuffled'])
                                margin=positive-negative
                                if not all(math.isfinite(v) for v in (positive,negative,margin)):
                                    raise RuntimeError('Non-finite structural similarity or margin.')
                                if not result['exact']['relation_equal'] or not result['exact']['column_multisets_equal']:
                                    raise RuntimeError('A declared benign comparison failed its exact control.')
                                case.update(status='completed',positive_similarity=positive,negative_similarity=negative,
                                            triplet_margin=margin,triplet_pass=margin>0,tie=margin==0,
                                            duration_ms=result['duration_ms'],witness=result['witness'],
                                            engine_combined_triplet_auxiliary={'margin':result['triplet_margin'],'pass':result['triplet_pass']})
                            run_cases.append(case)
                        cases.extend(run_cases)
                        print(f"{selection['table_id']} seed={seed} condition={condition}: {run['status']} {run['id']}",flush=True)
                    except Exception as exc:
                        for rid in args.recipes:
                            cases.append({'table_id':selection['table_id'],'domain':selection['domain'],'column_id':selection['column_id'],
                                          'seed':seed,'condition':condition,'recipe_id':rid,'run_id':None,'status':'failed','reason':str(exc)})
                        print(f"{selection['table_id']} seed={seed} condition={condition}: failed {exc}",flush=True)
                    write_json(destination/'cases.json',cases)
        evidence={**plan,'selection_hash':selection_hash,'elapsed_seconds':time.perf_counter()-started,
                  'attempted':len(cases),'completed':sum(c['status']=='completed' for c in cases),
                  'failed':sum(c['status']!='completed' for c in cases),'trace_ids':trace_ids,
                  'results_by_condition':summarize(cases,args.recipes),
                  'reproduce':'.venv/bin/python scripts/evaluate_structure.py --recipes '+' '.join(args.recipes)}
        write_json(destination/'evaluation.json',evidence)
        print(json.dumps({'artifact':str(destination/'evaluation.json'),'attempted':evidence['attempted'],'completed':evidence['completed'],'failed':evidence['failed'],'results_by_condition':evidence['results_by_condition']},indent=2),flush=True)
    finally:
        engine.close()


if __name__=='__main__':main()
