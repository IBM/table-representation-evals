import assert from 'node:assert/strict';
import { test } from 'node:test';
import { controlledBound, controlledComparisonAvailable, generationCanPublish, interventionText, originEvidence, originLabel } from '../src/generation.ts';

test('identity robustness cannot turn an exploration goal into scored evidence', () => {
  const scenario = { metadata: { origin: 'synthetic_constructed', generation: { label_policy: 'preserves' } } };
  assert.equal(controlledComparisonAvailable(scenario, { evaluation_mode: 'exploration' }), false);
  assert.equal(controlledComparisonAvailable(scenario, { evaluation_mode: 'annotated' }), true);
  assert.equal(controlledComparisonAvailable({ origin: 'real_acquired' }, { evaluation_mode: 'annotated' }), false);
  assert.equal(controlledComparisonAvailable({ origin: 'synthetic_constructed', generation: { label_policy: 'invalidates' } }, { evaluation_mode: 'annotated' }), false);
});

test('invalid or changed generation previews cannot publish an earlier package', () => {
  assert.equal(generationCanPublish({ valid: true, fingerprint: 'reviewed' }, 'current', 'current'), true);
  assert.equal(generationCanPublish({ valid: true, fingerprint: 'reviewed' }, 'earlier', 'changed'), false);
  assert.equal(generationCanPublish({ valid: false, fingerprint: 'reviewed' }, 'current', 'current'), false);
  assert.equal(generationCanPublish(null, 'current', 'current'), false);
});

test('saved-run origin comes from recorded data and retains invalidated label provenance', () => {
  const generation = { origin: 'synthetic_constructed', label_origin: 'unknown', label_policy: 'invalidates', family_id: 'fixed-family', spec: { seed: 19 } };
  const evidence = originEvidence({ provenance: { data: { origin: 'synthetic_constructed', label_origin: 'unknown', generation } } });
  assert.equal(evidence.origin, 'synthetic_constructed');
  assert.equal(evidence.labelOrigin, 'unknown');
  assert.deepEqual(evidence.lineage, generation);
  assert.equal(originLabel(evidence.origin), 'Constructed synthetic');
  assert.equal(originEvidence({ title: 'synthetic records', id: 'synthetic-abc' }).origin, undefined);
  assert.equal(originEvidence({ dataset: { origin: 'real_imported' } }).origin, 'real_imported');
});

test('controlled workloads include baseline cells and describe label invalidation without a numerical effect', () => {
  assert.equal(controlledBound({ limit: 8, recipe_ids: ['tfidf', 'minilm'], variants: [{ control: 'missing_brand_rate' }, { control: 'label_policy' }] }), 48);
  assert.match(interventionText({ missing_brand_rate: { before: .15, after: 1 } }), /15% → 100%/);
  assert.equal(interventionText({}), 'Unchanged baseline');
  assert.match(interventionText({ label_policy: { before: 'preserves', after: 'invalidates' } }), /labels invalidated/);
  assert.doesNotMatch(interventionText({ label_policy: { before: 'preserves', after: 'invalidates' } }), /NaN|%/);
});
