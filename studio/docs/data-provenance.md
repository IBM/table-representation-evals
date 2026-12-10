# Data provenance

Acquisition URLs, versions, checksums, and source terms are recorded in [sources.lock.json](../studio_data/sources.lock.json). [Scenario specifications](../scenarios/README.md) describe each authored protocol. Preparation checks downloaded bytes before use and writes runtime manifests under `studio/artifacts/data/prepared/<scenario>/manifest.json`, recording serving data, labels, split definitions, and fitted artifact identities. The authored specifications use schema version 2. Generated manifests record the current benchmark revision and source hash, authored-specification and acquisition-lock identities, a preparation-code fingerprint, and artifact paths relative to the manifest directory. Loaders reject changed preparation code/specifications or benchmark source; fitted prediction evidence also verifies the benchmark source hash before loading a model. `TEMBED_DATA_ROOT` can relocate the generated `prepared/<scenario>/` tree. These generated records do not modify the tracked specifications.

| Scenario | Declared source and scope |
| --- | --- |
| Discovery and relationships | BIRD airline, book publishing, and shipping databases; 19 tables and 390 bounded sample rows. A pinned mirror supplies individual databases from the original distribution. |
| Product identity | DeepMatcher's Amazon–Google structured dataset, with 4,589 records and original train/validation/test pair labels. The default query has 4,588 nonself candidates. Unannotated pairs stay unknown. |
| Bibliographic identity | DeepMatcher's DBLP–ACM experimental archive, with 2,616 left and 2,294 right records and 12,363 supplied pair judgments. Original pair splits remain intact; known records/groups can overlap splits. Cross-source candidates are the scenario default. |
| Prediction | OpenML diamonds dataset 46923 version 9, task 363631 repeat 0/fold 0; 2,048 fitting, 256 development, and 512 held-out rows. Targets and record IDs are excluded from model features. |
| Numeric prediction generalization | UCI Airfoil Self-Noise: 1,503 rows, five numeric inputs, target scaled sound pressure in dB. A seeded Studio split holds out groups defined by angle, chord, velocity, and displacement thickness: 887 training, 303 development, and 313 test rows. This is not an upstream OpenML/TabArena split. |

Imported record and numeric CSV packages retain source bytes, explicit mappings, label/split rules, and content hashes in local immutable packages. Registration does not establish quality or fitted model readiness. Numeric fitting uses a dataset-specific contract covering target, units, ordered features, stable row IDs, split, preparation, implementation, and model identity; see [regression data](regression-data.md).

The original BIRD train archive nests these databases in a much larger download. The byte-pinned mirror is an acquisition route, not a replacement dataset. Source coordinates and typed values remain inspectable.

The direct OpenML split endpoint was unavailable during preparation. The exact repeat-0/fold-0 indices were recovered from the published TabArena experiment artifact, and all 53,940 recorded targets were checked against the OpenML rows. Studio does not use TabArena's model predictions. The recovery mechanism and archive identity are encoded in the acquisition code and lock.

Catalog evaluation measures known-positive retrieval under partial annotations, not nonmatch detection. Analytics labels cover subsets of fields, and a one-table discovery decision can exclude columns needed by a multi-table question.

Dataset and model terms are separate from Studio's Apache 2.0 source license; see [third-party attribution](../THIRD_PARTY_NOTICES.md). Raw data, weights, fitted models, and local history are acquired or generated in ignored `artifacts/` and excluded from the source release.
