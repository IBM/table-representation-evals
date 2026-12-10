import assert from 'node:assert/strict';
import { test } from 'node:test';
import { stringValue } from '../src/api.ts';

test('source numbers round-trip without rounding tiny values to zero or losing significant digits', () => {
  const values = [5e-12, -5e-12, Number.MIN_VALUE, 1.2345678901234567, 12345.678901234567, 1.2345678901234568e99, Number.MAX_SAFE_INTEGER, 0, -0];
  for (const value of values) {
    const rendered = stringValue(value);
    assert.ok(Object.is(Number(rendered), value), `${value} rendered as ${rendered}`);
  }
  assert.equal(stringValue(5e-12), '5e-12');
  assert.equal(stringValue(1.2345678901234567), '1.2345678901234567');
});

test('adjacent representable features remain distinguishable and text is not reformatted', () => {
  assert.notEqual(stringValue(1.0000000000000002), stringValue(1.0000000000000004));
  assert.equal(stringValue('0.000000000005000'), '0.000000000005000');
  assert.equal(stringValue(null), '—');
  assert.equal(stringValue(true), 'Yes');
});
