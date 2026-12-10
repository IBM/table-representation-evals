import assert from 'node:assert/strict';
import { test } from 'node:test';
import { excludeIdentifiers, importCanCommit, suggestedFields, suggestedId } from '../src/importing.ts';

test('CSV mappings suggest only exact shared headers and always exclude chosen identifiers', () => {
  assert.equal(suggestedId(['external_key', 'title']), '');
  assert.equal(suggestedId(['title', 'record_id']), 'record_id');
  const fields = suggestedFields(['id', 'name', 'title', 'price'], ['id', 'product_name', 'title', 'price'], 'id', 'id');
  assert.deepEqual(fields.map(field => [field.left_column, field.right_column]), [['title', 'title'], ['price', 'price']]);
  assert.deepEqual(suggestedFields(['sku', 'name'], ['id', 'title'], 'sku', 'id'), []);
});

test('canonical feature identifiers stay unique after normalization', () => {
  const fields = suggestedFields(['Title!', 'Title?', 'Título'], ['Title!', 'Title?', 'Título'], 'id', 'id');
  assert.deepEqual(fields.map(field => field.id), ['title', 'title-2', 'titulo']);
});

test('changing ID columns invalidates their prior feature mappings on the correct source only', () => {
  const fields = [{ id: 'name', name: 'Name', left_column: 'sku', right_column: 'title' }];
  assert.deepEqual(excludeIdentifiers(fields, 'sku', 'id'), [{ id: 'name', name: 'Name', left_column: null, right_column: 'title' }]);
  assert.equal(fields[0].left_column, 'sku');
});

test('invalid or stale previews cannot commit an imported package', () => {
  assert.equal(importCanCommit({ valid: true, fingerprint: 'reviewed' }, 'same', 'same'), true);
  assert.equal(importCanCommit({ valid: true, fingerprint: 'reviewed' }, 'old', 'new'), false);
  assert.equal(importCanCommit({ valid: false, fingerprint: 'reviewed' }, 'same', 'same'), false);
  assert.equal(importCanCommit(null, 'same', 'same'), false);
});
