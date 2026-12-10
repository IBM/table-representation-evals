import assert from 'node:assert/strict';
import { test } from 'node:test';
import { rankingCheck, workflowScope } from '../src/workflow.ts';

const ranking = (table, recipe = 'granite') => ({ recipe_id: recipe, level: 'table', status: 'completed', ranked_items: [{ table_id: table, rank: 1 }], metrics: { relevant_count: 1 } });
const run = (results, request = {}) => ({ results, request });

test('workflow scope describes recorded discovery and explicit bindings separately', () => {
  assert.match(workflowScope(run([ranking('flights')])), /Discovered table: flights/);
  assert.match(workflowScope(run([ranking('flights')], { table_id: 'airports' })), /Bound table: airports/);
  assert.match(workflowScope(run([ranking('flights'), ranking('airports', 'tfidf')])), /own downstream search scope/);
});

test('failed or absent discovery does not invent a downstream binding', () => {
  assert.match(workflowScope(run([])), /No discovered table/);
  assert.match(workflowScope(run([{ ...ranking('flights'), status: 'failed' }])), /No discovered table/);
});

test('quality feedback distinguishes a target hit, a miss, and absent judgments', () => {
  const result = { ...ranking('flights'), ranked_items: [{ rank: 1, annotation: 'unknown' }, { rank: 3, annotation: 'positive' }] };
  assert.equal(rankingCheck(result), 'First annotated target: rank 3');
  assert.equal(rankingCheck({ ...result, ranked_items: [{ rank: 1, annotation: 'unknown' }] }), 'No annotated target in the returned list');
  assert.equal(rankingCheck({ ...result, metrics: {} }), 'Quality not evaluated for this ranking');
  assert.equal(rankingCheck(result, true), 'Quality not evaluated for this ranking');
  assert.equal(rankingCheck({ ...result, status: 'failed' }), 'No completed ranking recorded');
});
