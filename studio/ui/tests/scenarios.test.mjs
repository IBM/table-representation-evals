import assert from 'node:assert/strict';
import { test } from 'node:test';
import { baseRequest, scenarioPresentation, taskFamily } from '../src/scenarios.ts';

test('a newly registered scenario uses its task defaults and its own scenario identity', () => {
  const scenario = {
    id: 'supplier-records', title: 'Reconcile supplier records', data_status: 'ready',
    dataset_id: 'supplier-package-v1', task_family: 'record_retrieval', renderer: 'record_retrieval',
    operations: ['search'], levels: ['row'],
    default_request: { scenario_id: 'underlying-example', level: 'row', candidate_scope: 'cross_source', recipe_ids: ['tfidf'] },
  };
  const request = baseRequest(scenario.id, scenario);
  assert.equal(request.scenario_id, scenario.id);
  assert.equal(request.operation, 'search');
  assert.equal(request.level, 'row');
  assert.equal(request.candidate_scope, 'cross_source');
  assert.deepEqual(request.recipe_ids, ['tfidf']);
  assert.equal(scenarioPresentation(scenario, request).title, scenario.title);
  assert.equal(scenarioPresentation(scenario, request).family, 'record_retrieval');
});

test('rendering follows the descriptor even when an identifier resembles a different task', () => {
  const scenario = {
    id: 'catalog-matching', title: 'Forecast a numeric outcome', data_status: 'unavailable',
    renderer: 'regression', operations: ['predict'], levels: ['row'],
  };
  const request = baseRequest(scenario.id, scenario);
  assert.equal(request.operation, 'predict');
  assert.equal(scenarioPresentation(scenario, request).family, 'regression');
  assert.equal(scenarioPresentation(scenario, request).icon, 'chart');
});

test('metadata-only scenarios retain their authored guidance and primer', () => {
  const guide = [{ title: 'Inspect sources', body: 'Check the source-specific attributes.' }];
  const scenario = {
    id: 'new-record-use-case', title: 'Find corresponding records', task_family: 'record_retrieval',
    data_status: 'ready', guide, primer_url: '/docs/primers/lab.html#identity',
  };
  const presentation = scenarioPresentation(scenario);
  assert.deepEqual(presentation.guide, guide);
  assert.equal(presentation.primer, 'identity');
  assert.equal(presentation.icon, 'link');
});

test('historical traces can choose a renderer without a current scenario descriptor', () => {
  assert.equal(taskFamily(undefined, { operation: 'predict', level: 'row' }), 'regression');
  assert.equal(taskFamily(undefined, { operation: 'search', level: 'row' }), 'record_retrieval');
  assert.equal(taskFamily(undefined, { operation: 'compare', level: 'table' }), 'analytics');
  assert.equal(scenarioPresentation(undefined, { operation: 'predict' }).title, 'Saved experiment');
});

test('structural guidance follows the selected operation rather than the scenario name', () => {
  const scenario = { id: 'another-table-collection', title: 'Relationships', renderer: 'analytics', data_status: 'ready' };
  const search = scenarioPresentation(scenario, { operation: 'search' });
  const compare = scenarioPresentation(scenario, { operation: 'compare' });
  assert.notEqual(search.firstStep, compare.firstStep);
  assert.match(compare.firstStep, /Reorder rows/);
  assert.match(compare.observation, /facts change/);
});

test('record exploration replaces identity guidance without changing the dataset descriptor', () => {
  const descriptor = {
    id: 'product-pairs', title: 'Match the same product', renderer: 'record_retrieval', data_status: 'ready',
    question: 'Which record is the same product?', primer_url: '/docs/primers/lab.html#identity',
    guide: [{ title: 'Find the counterpart', body: 'Inspect the annotated identity match.' }],
    default_request: { evaluation_mode: 'annotated' },
  };
  const original = structuredClone(descriptor);
  const exploration = scenarioPresentation(descriptor, { operation: 'search', evaluation_mode: 'exploration' });
  assert.equal(exploration.family, 'record_retrieval');
  assert.equal(exploration.title, 'Explore record candidates');
  assert.match(exploration.question, /useful for your goal/);
  assert.match(exploration.limit, /Quality is not evaluated/);
  assert.match(exploration.firstStep, /candidate relevance/);
  assert.match(exploration.observation, /criteria/);
  assert.equal(exploration.guide.length, 3);
  assert.doesNotMatch(JSON.stringify({ ...exploration, primer: undefined }), /same product|counterpart|annotated identity match/i);
  assert.deepEqual(descriptor, original);
  assert.equal(exploration.primer, 'identity');
  const annotated = scenarioPresentation(descriptor, { operation: 'search', evaluation_mode: 'annotated' });
  assert.equal(annotated.title, descriptor.title);
  assert.equal(annotated.question, descriptor.question);
  assert.deepEqual(annotated.guide, descriptor.guide);
});
