# Import two record collections

The record importer adds a local dataset and scenario to the existing record-retrieval task. Supply two UTF-8 CSVs, choose a unique ID column in each, and map corresponding descriptive fields. An optional CSV supplies known matching and nonmatching pairs. Imported data stays in the configured local data directory; registration does not upload it or establish model quality.

In the expert workspace, choose **Import record CSVs**. From the planner, choose **Inputs → Use my own data → Import two record CSVs**. The four steps are Sources, Fields, Judgments, and Review. Review the diagnostics and the exact preview before importing. The expert path opens the new scenario; the planner path selects the imported dataset while preserving the use-case goal.

The same task also supports the acquired DBLP–ACM package. Dataset identifiers, source field names, and the number of records do not require new execution or result-rendering branches.

## Inspect, preview, import

`POST /api/datasets/records/inspect` takes `{ "csv_text": "...", "filename": "left.csv" }`. It returns parsed `headers`, up to five `rows`, `row_count`, `valid`, and `diagnostics`. The parser supports quoted commas and multiline cells. Use its headers for mapping rather than splitting CSV text in the browser.

`POST /api/datasets/records/preview` validates a `RecordImportSpec` without writing data. For example:

```json
{
  "schema_version": "1.0",
  "title": "Match our product listings",
  "left": {
    "name": "Supplier catalog",
    "filename": "supplier.csv",
    "csv_text": "sku,product_name,capacity\nS1,Arc mini player,32 GB\nS2,Arc player,64 GB\n",
    "id_column": "sku"
  },
  "right": {
    "name": "Store catalog",
    "filename": "store.csv",
    "csv_text": "id,title,size\nT1,Arc player mini,32 GB\nT2,Arc player,64 GB\n",
    "id_column": "id"
  },
  "fields": [
    { "id": "title", "name": "Title", "left_column": "product_name", "right_column": "title" },
    { "id": "capacity", "name": "Capacity", "left_column": "capacity", "right_column": "size" }
  ],
  "labels": {
    "filename": "judgments.csv",
    "csv_text": "left_id,right_id,label,split\nS1,T1,1,valid\nS2,T2,1,test\n",
    "left_id_column": "left_id",
    "right_id_column": "right_id",
    "label_column": "label",
    "split_column": "split"
  },
  "require_entity_disjoint": false
}
```

This small example describes the intake format; it is not benchmark evidence. Omit `labels` for exploration. A missing field on one side can use a null mapping; every canonical field must map on at least one side, and both sources need at least one feature. Source ID columns cannot also be representation features. Empty feature values remain missing; a record with no nonempty mapped feature is rejected.

The preview returns:

- `valid`, `fingerprint`, and the proposed `dataset_id`.
- `counts`, canonical `fields`, and up to five mapped records per source.
- `label_coverage`, including known and unknown cross-source pairs and split counts.
- `split_audit`, including known-component and positive-component overlap between splits.
- At most 40 detailed `diagnostics`, a truncation notice when needed, and total `diagnostic_counts`.

An optional `dataset_id` must match `[a-z0-9][a-z0-9._-]{0,127}`. Otherwise the importer derives an ID from the content fingerprint. Mapping, source contents, source metadata, and the record task contract contribute to that fingerprint.

`POST /api/datasets/records/import` takes `{ "spec": <the same specification>, "expected_fingerprint": "<preview fingerprint>" }`. It repeats validation and rejects changes since preview. Its response includes `dataset_id`, `scenario_id`, `already_exists`, and the counts, coverage, split audit, and diagnostics in `summary`.

Malformed request contracts produce validation errors. Data problems produce diagnostics at preview; an invalid preview cannot be imported. A different request under an existing dataset ID is rejected. Repeating an identical import returns the same package without rewriting its files.

## Identity, judgments, and splits

Source IDs must be unique within their own CSV, nonempty, at most 200 characters, and free of surrounding whitespace. The importer retains them in `source.original_id` and creates serving IDs `A_<original>` and `B_<original>`. The two sources can therefore reuse a raw ID without collision. Labels refer to the original IDs, not the prefixed serving IDs. Identical descriptive rows under different IDs are retained and reported.

Known labels must be exactly `0` or `1`. Omit unknown pairs; missing judgments never become negatives. Duplicate pairs, conflicting labels, missing record references, and repeated pairs across splits are rejected. A negative judgment inside a connected component of positive matches is also rejected because it contradicts the identity task.

If no split column is mapped, all judgments use `default_split`, which defaults to `test`. Accepted split values are `train`, `valid`, and `test`; `development` maps to `valid`, and `evaluation` maps to `test`. The importer preserves these supplied splits. It does not infer or invent a random split.

The split audit connects records using known positive matches and checks which groups appear in each split's labeled pairs, including negative pairs. Shared groups produce a warning, or an error when `require_entity_disjoint` is true. The audit concerns observed judgments; it cannot prove separation of identities for which no positive relationship is known. The serving candidate corpus is recorded separately and remains the declared source records.

The imported scenario defaults to cross-source retrieval. With no labels it defaults to exploration, which withholds annotation-based quality claims. With labels, only those sparse judgments support metrics. Source record previews use file order without selecting examples from positive labels; they are not additional held-out splits. Providing only test labels does not supply development evidence for model selection.

## Bounds and local artifacts

Each source is limited to 5,000,000 UTF-8 bytes and 10,000 records. Labels are limited to 3,000,000 bytes and 100,000 pairs. Inputs may contain at most 128 columns, with unique nonempty header names of at most 128 characters. Cells are limited to 4,096 characters. A package maps between one and 32 canonical features. Invalid UTF-8 text, replacement characters, NUL characters, malformed CSVs, and inconsistent row widths are rejected.

An imported package contains `serving.json`, `evaluation.json`, `import_spec.json`, and a generated `manifest.json` under `<data_root>/prepared/<dataset_id>/`. `import_spec.json` retains the submitted CSV contents and mappings for reproducibility. The manifest records checksums, content fingerprint, preparation identity, and benchmark source identity. Serving data and evaluation judgments remain separate.

The importer validates before writing, completes a temporary package directory before publishing it, then registers the dataset and scenario in one local registry replacement. A retry can finish registration after a publication interruption. Existing incomplete, changed, or incompatible packages are not overwritten. Use a new dataset ID when intentionally creating a new version; restore the original files when recovering a damaged package.

Imported data rights remain with the source owners. Dataset files and the local registry are runtime state, not public source files. Keep original source attribution with any separately shared data.

## Acquire DBLP–ACM

Prepare this package independently of the other datasets and model environments:

```sh
python3 scripts/studio.py prepare --dataset dblp-acm
```

After the pinned archive is cached, verify and prepare without network access:

```sh
python3 scripts/studio.py prepare --offline --dataset dblp-acm
```

The source lock pins the dedicated [DeepMatcher structured DBLP–ACM archive](https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/dblp_acm_exp_data.zip) to 269,298 bytes and SHA-256 `a15b752ffc318a714690cf13286d31c2012f686525803ca803c392ceff4aa4f3`. Preparation reads its `exp_data/tableA.csv`, `tableB.csv`, and three pair files through the shared record validator. It preserves the title, authors, venue, and year attributes, all 2,616 left and 2,294 right records, and 12,363 supplied pairs, including 2,220 positives. Train/validation/test pair counts are 7,417/2,473/2,473.

The released split holds out pairs; records and known positive components participate across splits. This is not an entity-disjoint generalization benchmark. Sparse labels, repeated attribute tuples, and missing authors remain visible. Counts describe the pinned experimental release rather than the different original Leipzig exports. The [DeepMatcher dataset index](https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md) describes the compact source tables, candidate blocking, and provided split.

The [Leipzig source page](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) identifies the original binary entity-resolution datasets as CC BY 4.0 and requests source attribution and the citation below. The inspected experimental ZIP has no separate license statement. Studio preserves the original source terms and experimental preprocessing attribution; it does not substitute DeepMatcher's software license for dataset terms.

Hanna Köpcke, Andreas Thor, and Erhard Rahm. [Evaluation of Entity Resolution Approaches on Real-World Match Problems](https://www.vldb.org/pvldb/vol3/E04.pdf). *Proceedings of the VLDB Endowment* 3(1), 2010, 484–493.
