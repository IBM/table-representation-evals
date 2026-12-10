# Find the right data

**Question:** Can I find the records that answer my question—and notice when their relationships change?

This scenario combines data discovery with controlled structural comparisons. Search tables, fields, and stored values, then test whether a representation distinguishes whole-record reordering from changed associations. The bounded corpus contains 19 BIRD tables across airline, book publishing, and shipping. Data and generated evidence are prepared locally. See the authored [scenario specification](manifest.json).

## Data and scope

Acquisition pins source bytes, schemas, and preparation rules. Bounded row samples and projections define the serving corpus. These are Studio slices, not a full BIRD or TARGET evaluation, and the shared application has no airline-specific assumptions.

Source annotations cover only subsets of the fields needed for some questions. For example, the Philadelphia-to-Harrisburg question includes date and aircraft constraints beyond its annotated column subset. Recovering that subset does not establish complete query grounding. A one-table discovery decision can also exclude columns needed by a multi-table question.

Search returns ranked tables, columns, or actual stored values with source coordinates. Structural comparison reports a relation diff, within-model similarities, and an optional user-confirmed read-only count. General text-to-SQL is outside scope.

## Try it

1. Execute a supplied question and inspect the table results. Select a table and explore a phrase such as “from Philadelphia” at column/value level.
2. Inspect the stored value and its source cells. Table, column, and value search answer different parts of the question; see [What is an embedding?](../../docs/primers/01-representations.md).
3. Open **Challenge**, reorder whole rows, then shuffle a varying column. Compare the before/after records and a read-only count witness.
4. Compare available exact, semantic, and optional TARTE recipes on the same bounded sample. Export the configuration and trace.

**Takeaway:** moving a whole row keeps its facts together; moving individual values can change what the row says. One unchanged query answer does not prove the whole table is unchanged. The [Relationships and structure primer](../../docs/primers/02-structure.md) provides smaller teaching examples.

## Inspect the evidence

Inspect stagewise candidate restrictions, ranks, actual value occurrences, and annotation coverage. Compare lexical retrieval and exact controls with semantic recipes. Structural transformations occur after sampling so different samples do not masquerade as structural sensitivity. Inspect actual serialized inputs and token coverage separately from the table preview.

Canonical typed relation equality includes duplicate multiplicity. Column-value multisets, changed cells, permutation maps, triplet margins, ties/failures, and witness-query results provide distinct evidence. A positive triplet margin is anchor-relative behavior, not a universal integrity guarantee. Raw scores from different models are not a shared calibrated scale.

MiniLM, E5, and Granite provide semantic recipes; TARTE is an optional structural worker. Structural capability does not imply natural-language query alignment. Inspect task-specific retrieval metrics and label coverage, structural outcomes by transformation, and per-phase latency separately. Partial annotations do not support full-query recovery claims, and these measures do not combine into a universal score.

**Source references:** [BIRD annotations](../../../benchmark_src/dataset_creation/bird/semantic_fuzzy_matching.json), [value linking](../../../benchmark_src/tasks/run_value_linking_benchmark.py), and [perturbation generators](../../../benchmark_src/dataset_creation/table_structure_datasets/generate_triplet_datasets.py). See [data provenance](../../docs/data-provenance.md) for acquisition details and terms.
