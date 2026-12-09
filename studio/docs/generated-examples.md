# Controlled examples

Create a constructed two-source product catalog when you want to try identity retrieval or measure sensitivity to a declared change. The result is a normal Studio dataset and scenario: use the existing search, comparison reports, traces and portable export workflow.

These examples describe a simulated setting. They do not establish which model suits an unknown real dataset, reproduce a business population, or provide a privacy guarantee. Keep constructed and real-data evidence separate.

## Optional installation

From the TEmBed repository root:

```sh
python3 studio/scripts/studio.py setup --generation
```

This adds `studio/.venv-generation` using Python 3.12 and the hash-locked `requirements-generation.lock`. [Mimesis 22.2.0](https://pypi.org/project/mimesis/22.2.0/) is MIT-licensed and has no core dependencies. It is not added to the main model environment. The ordinary setup also verifies/builds the existing Studio installation. An equivalent isolated interpreter can be selected with `TEMBED_GENERATION_PYTHON`.

Generation runs locally after installation and requires no model downloads or remote provider. Without the optional environment, capabilities report an unavailable generator and the setup command; ordinary Studio features remain usable.

## Template and controls

The `product-identity-v1` template creates latent entities, then renders independent source records. Some entities occur in both sources; roughly ten percent are unique to each source (rounded down, with a minimum of two). Shared brands, model names, capacities and near-duplicate descriptions create overlapping attributes. Some distinct entities have indistinguishable visible records. Identity comes from the construction oracle, not a unique visible field.

| Control | Range | Meaning |
| --- | --- | --- |
| Entity count | 20–200 | Total latent entities, including source-specific unmatched entities. |
| Seed | 0–2,147,483,647 | Named deterministic streams for entities, IDs, partitions, order and each intervention. |
| Missing brand rate | 0–1 | Per-record probability of removing the brand field and brand prefix from a source B record. |
| Format variation | 0–1 | Per-record probability of changing source B case, separators, quantity and currency formatting. |
| Typo rate | 0–0.5 | Per-record probability of one adjacent-character transposition in a source B title. |

The left query records, source-local opaque IDs, source order, partitions and base case lists remain stable across changes to the three rendering controls. The generator uses separate seed streams, so changing one rate does not redraw entities. A title change changes package identity but not the underlying generated family.

These rates are seeded probabilities, not exact quotas in a finite sample. A transposition of equal adjacent characters can leave a title unchanged. Inspect the generated records and recorded intervention rather than assuming every draw produces a visibly different value.

Latent entities are split 60/20/20 into training, development and evaluation partitions before rendering, stratified by source membership. Both query and candidate records must be in the same partition, and candidates must come from the other source. Combined-corpus and free-text search are unsupported for this template. The partition is protocol metadata outside model-visible feature values; latent IDs and oracle membership never enter the serializer.

These are identity-disjoint partitions, not independent templates or populations. Near-match groups and repeated descriptions can cross partitions; the shared construction rules remain the same. Changing the seed does not establish transfer to an independent semantic distribution.

## Truth and unmatched cases

Every eligible cross-source pair within each partition has an explicit positive or negative label. Cross-partition pairs are excluded from the declared candidate protocol, rather than silently treated as negative. At the 200-entity bound the package contains 360 records and 14,256 eligible pair judgments, within the ordinary record-intake limits.

Unmatched queries remain in the data and fixed comparison cases when present in the selected partition. Their candidate pairs are known negatives, but recall and reciprocal rank are unscored because no relevant candidate exists. A forced nearest-neighbor ranking is not a no-match classifier. Reports retain those cases and show the scored denominator separately. Small packages can have no unmatched evaluation query; inspect the actual partition counts rather than assuming every split has one.

The rendering controls preserve identity under the template's assumptions. The separate robustness negative control, `label_policy: "invalidates"`, reassigns source B feature records within each partition. It preserves case IDs for pairing but removes all pair annotations, marks label origin unknown, and supports exploration without quality claims. It does not carry base labels onto an unsupported correspondence.

## Preview, publish and compare

`GET /api/generation/capabilities` reports availability, the exact provider/runtime, template defaults, bounds and limitations. `POST /api/generation/preview` accepts this versioned specification:

```json
{
  "schema_version": "1.0",
  "template_id": "product-identity-v1",
  "title": "Controlled product matching",
  "entity_count": 100,
  "seed": 19,
  "missing_brand_rate": 0.15,
  "format_variation": 0.3,
  "typo_rate": 0.05,
  "label_policy": "preserves"
}
```

The preview returns a fingerprint, resolved specification, stable dataset ID, source previews, counts, complete protocol coverage, split audit, generation lineage and measured generation/validation time. Publish exactly the reviewed controls with `POST /api/generation/publish`, body `{"spec": <resolved specification>, "expected_fingerprint": "<preview fingerprint>"}`. Publication re-generates and validates the result; code or control drift requires a new preview. Identical publication retries are idempotent. Existing immutable package files are never overwritten.

The package records `origin: "synthetic_constructed"` and `label_origin: "oracle"` or `"unknown"`. Generation lineage includes the library/runtime, dependency lock, worker and validator hashes, specification/output hashes, label policy, candidate protocol, family ID and base cases. These facts travel with serving metadata and run provenance. Model input contains only the declared product attributes.

Use `POST /api/generation/robustness/preview` and `/start` for a baseline plus at most three one-factor changes. The normal comparison runner keeps the same cases, recipe, serialization, cutoff and candidate scope, while recording each variant's independent data/annotation identity. It retains unmatched, invalidated and failed cells and reports paired common-scored denominators. A controlled comparison is bounded to 128 cells; its per-cell deadline is cooperative, as described in [comparison reports](comparisons.md).

## Storage, bounds and reproduction

The optional worker accepts only the reviewed template and scalar controls. There is no uploaded code, expression, generator module or model execution field. One generation can run at a time; each worker is limited to 30 seconds and 4 MB of output. Cancellation or application shutdown stops active generation. Publication validates normal record payloads, writes completed files in a temporary directory, and atomically publishes the immutable package before registering it.

Generated packages are ignored local state under `artifacts/data/prepared/`; private oracle membership is stored separately from serving JSON. Ordinary included-data portable bundles carry the exact serving JSON and effective evaluation annotations, not the private oracle or generator executable. Fixed retrieval runs can be reproduced in a fresh process without the original run database. Reproduction of included data does not require regenerating it or installing Mimesis; it still requires the recorded Studio source, protocols and recipe dependencies. See [portable experiments](benchmark-bridge.md).

Generator code or lock changes produce new package fingerprints. Existing bytes retain their original identities. Do not relabel an old package as produced by a new implementation. Fitted synthesis and language-assisted generation are not part of this adapter.
