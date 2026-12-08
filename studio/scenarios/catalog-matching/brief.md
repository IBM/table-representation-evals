# Match the same product

**Question:** Are these two listings the same product, or just similar?

This scenario explores catalog entity matching with 4,589 Amazon–Google records and the original pair annotations. A catalog curator can compare retrieval recipes, inspect attribute conflicts, and distinguish labeled matches from uncertain candidates. Data and generated evidence are prepared locally. See the authored [scenario specification](manifest.json).

## Data and scope

The pinned DeepMatcher structured archive supplies titles, manufacturers, prices, source IDs, and train/validation/test pair labels. It does not contain the long descriptions of the full product listings. Missing attributes remain missing evidence.

The reference row-search task searches the combined source tables with self-match exclusion. Studio's default scope therefore has 4,588 candidates per query. A cross-source filter changes that candidate universe and must be interpreted separately. Original source IDs remain available alongside Studio IDs.

Annotations are revealed separately from retrieval. An unannotated pair is unknown, not a proven nonmatch. Known-positive retrieval metrics do not measure exhaustive identity classification or automatic merge precision. The workbench inspects evidence; it does not modify a production catalog.

## Try it

1. Select a product and retrieve candidate rows.
2. Compare the listings' titles, manufacturers, and prices where present. Inspect a labeled match and a conflicting or uncertain candidate.
3. Compare another available recipe or change header/value serialization while keeping the underlying records unchanged.
4. Inspect how the labeled match moves in the ranking, then export the recipe and trace.

**Takeaway:** differently worded listings can identify one product, while similar listings can identify different products. A high similarity score is neither a probability of identity nor a substitute for verified evidence. The [Similarity and identity primer](../../docs/primers/03-similarity-and-identity.md) illustrates this distinction.

## Inspect the evidence

Examine candidate IDs, ranks, within-model scores, self-match exclusion, serialization, token coverage, source side, and label provenance. Keep annotated positive, annotated negative, and unannotated pairs distinct. A metric's treatment of unannotated candidates is an evaluation convention, not an exhaustive factual judgment about those pairs.

Compare the lexical baseline and available semantic row representations under the same candidate scope. Check whether ranking changes follow attribute omission, truncation, or a source filter. Recipe selection uses development evidence; held-out outcomes remain separate.

Interpret MAP and Recall@k using their declared reference definitions, candidate counts, and label coverage. Inspect encode/search timings separately from worker startup. Scores from different recipes are not a common calibrated scale, and a claimed false positive requires a negative annotation or independent adjudication.

**Source references:** [dataset preparation](../../../benchmark_src/dataset_creation/em_datasets/dataset_creation_src/em_datasets/deepmatcher_datasets.py), [Amazon–Google configuration](../../../benchmark_src/dataset_creation/em_datasets/config/dataset/amazon-google.yaml), and [reference row search](../../../benchmark_src/tasks/run_row_similarity_benchmark.py). See [data provenance](../../docs/data-provenance.md) for acquisition details and terms.
