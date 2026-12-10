import assert from 'node:assert/strict';
import { test } from 'node:test';
import { initialSuite, metricValue, suiteBound, suiteCanRun, suiteTerminal } from '../src/experiments.ts';

const request = { scenario_id: 'source-example', operation: 'search', level: 'row', recipe_ids: ['tfidf', 'minilm'], evaluation_mode: 'exploration', serialization: 'values', candidate_scope: 'cross_source', k: 7, transformation: 'none', seed: 31 };

test('suite creation preserves the reviewed dataset mode, candidate protocol, and seed', () => {
  const suite = initialSuite(request, { id: 'imported-records' });
  assert.equal(suite.scenario_id, 'imported-records');
  assert.equal(suite.split, 'exploration');
  assert.equal(suite.evaluation_mode, 'exploration');
  assert.equal(suite.seed, 31);
  assert.deepEqual(suite.variants[0], { id: 'baseline', serialization: 'values', candidate_scope: 'cross_source', k: 7, transformation: 'none', column_id: null });
  assert.equal(suiteBound(suite), 8);
  suite.recipe_ids.push('e5');
  assert.equal(request.recipe_ids.length, 2);
});

test('prediction defaults to supported held-out evaluation and structural variants carry their transformation', () => {
  assert.equal(initialSuite({ ...request, operation: 'predict', evaluation_mode: 'annotated' }, { id: 'numeric-data' }).split, 'evaluation');
  const structural = initialSuite({ ...request, operation: 'compare', transformation: 'shuffle', column_id: 'region' }, { id: 'tables' });
  assert.equal(structural.variants[0].transformation, 'shuffle');
  assert.equal(structural.variants[0].column_id, 'region');
});

test('stale suite review cannot start and cancellation remains in progress until final status', () => {
  assert.equal(suiteCanRun({ preview_id: 'checked' }, 'old', 'changed'), false);
  assert.equal(suiteCanRun(null, 'same', 'same'), false);
  assert.equal(suiteCanRun({ preview_id: 'checked' }, 'same', 'same'), true);
  assert.equal(suiteTerminal('cancelling'), false);
  assert.equal(suiteTerminal('running'), false);
  assert.equal(suiteTerminal('cancelled'), true);
  assert.equal(suiteTerminal('completed'), true);
});

test('reopening a scored case retains its recorded split while exploration stays unscored', () => {
  assert.equal(initialSuite({ ...request, evaluation_mode: 'annotated', evaluation_split: 'evaluation' }, { id: 'records' }).split, 'evaluation');
  assert.equal(initialSuite({ ...request, evaluation_mode: 'annotated', evaluation_split: 'development' }, { id: 'records' }).split, 'development');
  assert.equal(initialSuite({ ...request, evaluation_split: 'evaluation' }, { id: 'records' }).split, 'exploration');
});

test('unscored quality remains distinct from an observed zero', () => {
  assert.equal(metricValue(null), 'Not scored');
  assert.equal(metricValue(undefined), 'Not scored');
  assert.equal(metricValue(0), '0');
});
