import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { readTourHash, tourHash, starterConfig, durationLabel } from '../src/introduction/model.ts';
const decks = JSON.parse(readFileSync(new URL('../src/introduction/content.json', import.meta.url)));
test('introduction links resolve while unrelated app anchors remain untouched', () => {
  for (const mode of ['essentials', 'complete']) {
    for (const s of decks[mode]) assert.deepEqual(readTourHash(tourHash(mode, s.id), decks), { mode, id: s.id });
    assert.deepEqual(readTourHash(`#introduction/${mode}/removed-slide`, decks), { mode, id: decks[mode][0].id });
  }
  for (const hash of ['', '#workspace', '#introduction-not-a-tour']) assert.equal(readTourHash(hash, decks), null);
  assert.deepEqual(readTourHash('#introduction/unknown/%bad', decks), { mode: 'essentials', id: 'decisions' });
});
test('essentials pacing covers five minutes without exceeding readable narration speed', () => {
  assert.equal(decks.essentials.reduce((n, s) => n + s.seconds, 0), 300);
  for (const slides of Object.values(decks)) {
    assert.equal(new Set(slides.map(s => s.id)).size, slides.length);
    for (const s of slides) assert.ok(s.narration.join(' ').split(/\s+/).length / s.seconds * 60 <= 165, s.id);
  }
  assert.equal(durationLabel(300), '5:00');
});
test('downloaded benchmark configuration matches the documented example', () => {
  assert.equal(starterConfig, readFileSync(new URL('../../docs/examples/studio_first_run.yaml', import.meta.url), 'utf8'));
});
