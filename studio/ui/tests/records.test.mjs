import test from 'node:test';
import assert from 'node:assert/strict';
import { recordScopeKey, sourceRecordSelection } from '../src/records.ts';

const preview = [{ id: 'A_1', label: 'First preview record', table_id: 'left', values: { title: 'First preview record' } }];
const saved = { id: 'A_1013', label: 'Saved source title', table_id: 'left', values: { title: 'Saved source title' } };
const scope = { scenarioId: 'dblp-acm', recordId: saved.id, tableId: 'left' };

test('saved records beyond the preview remain the selected option without replacing the preview', () => {
  assert.equal(sourceRecordSelection(preview, scope).selected, undefined);
  const resolved = sourceRecordSelection(preview, scope, { scope: recordScopeKey(scope), record: saved });
  assert.equal(resolved.selected, saved);
  assert.deepEqual(resolved.options.map(record => record.id), ['A_1', 'A_1013']);
  assert.equal(preview.length, 1);
});

test('late records from another selection, scenario or table never become the displayed source', () => {
  const loaded = { scope: recordScopeKey(scope), record: saved };
  const changed = sourceRecordSelection(preview, { ...scope, recordId: 'A_1' }, loaded);
  assert.equal(changed.selected, preview[0]);
  assert.deepEqual(changed.options, preview);
  for (const next of [{ ...scope, scenarioId: 'other' }, { ...scope, tableId: 'right' }, { ...scope, recordId: null }]) {
    assert.equal(sourceRecordSelection(preview, next, loaded).selected, undefined);
  }
  assert.equal(sourceRecordSelection(preview, scope, { ...loaded, record: { ...saved, id: 'wrong' } }).selected, undefined);
});
