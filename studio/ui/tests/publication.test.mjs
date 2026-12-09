import test from 'node:test';
import assert from 'node:assert/strict';
import { publicationRoute, readPublished, resourceUrl } from '../src/publication.ts';

test('published downloads resolve only through the manifest allowlist', () => {
  assert.equal(resourceUrl('/api/runs/example/export'), '/api/runs/example/export');
  const manifest = { routes: { '/api/runs/example': 'runs/example.json' }, files: { 'runs/example.json': {} } };
  assert.equal(publicationRoute(manifest, '/runs/example'), 'runs/example.json');
  assert.equal(publicationRoute(manifest, '/api/runs/example'), 'runs/example.json');
  assert.throws(() => publicationRoute(manifest, '/runs/missing'), /not included/);
  const unsafe = { routes: { '/api/runs/example': '../private.json' }, files: { '../private.json': {} } };
  assert.throws(() => publicationRoute(unsafe, '/runs/example'), /not included/);
});

test('published evidence rejects corruption, retries, and keeps cached results immutable', async () => {
  const original = globalThis.fetch;
  const content = JSON.stringify({ id: 'example', scores: [0.123456789] });
  const digest = Buffer.from(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(content))).toString('hex');
  const manifest = { schema_version: '1.0', mode: 'precomputed', runs: [{ id: 'example' }], scenarios: [{ id: 'example' }],
    routes: { '/api/runs/example': 'runs/example.json' }, files: { 'runs/example.json': { bytes: content.length, sha256: digest } } };
  let reads = 0;
  globalThis.fetch = async path => {
    if (path.endsWith('/manifest.json')) return Response.json(manifest);
    reads++;
    return new Response(reads === 1 ? content.replace('0.123456789', '0.987654321') : content);
  };
  try {
    await assert.rejects(readPublished('/runs/example'), /checksum/);
    const result = await readPublished('/runs/example');
    result.scores[0] = 999;
    assert.deepEqual((await readPublished('/runs/example')).scores, [0.123456789]);
    assert.equal(reads, 2);
  } finally { globalThis.fetch = original; }
});

test('static execution and mutations fail before making any network request', async () => {
  const original = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = async () => { calls++; throw new Error('Unexpected network call'); };
  try {
    for (const method of ['POST', 'PUT', 'PATCH', 'DELETE', 'post']) {
      await assert.rejects(readPublished('/runs', { method }), /precomputed results/);
    }
    assert.equal(calls, 0);
  } finally { globalThis.fetch = original; }
});
