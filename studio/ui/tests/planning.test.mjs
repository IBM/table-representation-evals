import assert from 'node:assert/strict';
import { test } from 'node:test';
import { catalogReadiness, initialPlan, planCanLaunch, scenarioSlug } from '../src/planning.ts';

const recordUseCase = { id: 'match-records', task_id: 'record-retrieval', support: 'interactive', operation: 'search', level: 'row' };

test('a new use case preserves unresolved task and truth choices for server review', () => {
  const plan = initialPlan();
  plan.goal.description = 'Find duplicate products in a supplier catalog';
  assert.equal(plan.goal.intent_id, null);
  assert.equal(plan.goal.record_relation, 'unsure');
  assert.equal(plan.truth.labels, 'unknown');
  assert.equal(plan.inputs.dataset_id, null);
  const chosen = initialPlan(recordUseCase);
  assert.equal(chosen.goal.intent_id, 'match-records');
  assert.equal(chosen.inputs.source_count, 2);
  assert.equal(chosen.goal.record_relation, 'unsure');
});

test('a changed or failed preview cannot launch a stale experiment', () => {
  const preview = { run_request: { scenario_id: 'a', evaluation_mode: 'exploration' } };
  assert.equal(planCanLaunch(preview, 'old', 'new'), false);
  assert.equal(planCanLaunch(null, 'current', 'current'), false);
  assert.equal(planCanLaunch({ run_request: null }, 'current', 'current'), false);
  assert.equal(planCanLaunch(preview, 'current', 'current'), true);
  assert.equal(preview.run_request.evaluation_mode, 'exploration');
});

test('catalog readiness separates task support, prepared data, compatible models, and unreviewed evidence', () => {
  const scenarios = [{ task_id: 'record-retrieval', data_status: 'ready' }];
  const recipes = [
    { id: 'row-model', operations: ['search'], levels: ['row'], available: true },
    { id: 'table-model', operations: ['search'], levels: ['table'], available: true },
    { id: 'unavailable', operations: ['search'], levels: ['row'], available: false },
  ];
  assert.deepEqual(catalogReadiness(recordUseCase, scenarios, recipes), {
    task: 'Interactive', data: 'Example ready', models: '1 available', evidence: 'Review in plan',
  });
  assert.deepEqual(catalogReadiness({ ...recordUseCase, support: 'upstream_only' }, [], recipes), {
    task: 'Upstream only', data: 'No prepared example', models: 'Task adapter needed', evidence: 'Review in plan',
  });
});

test('scenario names become bounded portable identifiers', () => {
  assert.equal(scenarioSlug('Café: Supplier Reconciliation'), 'cafe-supplier-reconciliation');
  assert.equal(scenarioSlug('   '), 'my-scenario');
  assert.equal(scenarioSlug('a'.repeat(250)).length, 110);
});
