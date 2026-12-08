# Research background

TEmBed Studio explores which information a tabular representation preserves for discovery, matching, and prediction. It builds on *Towards Universal Tabular Embeddings: A Benchmark Across Data Tasks* ([versioned paper](https://arxiv.org/abs/2604.21696v3)) and the [TEmBed benchmark](https://github.com/IBM/table-representation-evals).

Studio shares the enclosing TEmBed source checkout. [benchmark-source.json](../benchmark-source.json) declares the source boundary; runs record the repository revision and separate content identities for benchmark and Studio runtime code. The [integration notes](../integration/tembed/README.md) describe shared serializers, reference metrics, and model adapters. See [migration](migration.md) for compatibility with historical traces.

Application scenarios use acquired data and actual model outputs, with serving inputs separated from evaluation labels. The [data provenance](data-provenance.md) documentation records source and split identities, while the [scenario briefs](../scenarios/README.md) explain each task's candidate scope and interpretation limits. The [primer lab](primers/lab.html) uses separately labeled synthetic teaching examples.

Studio experiments cover bounded data slices and local execution costs; they do not reproduce the full benchmark. Retrieval quality, structural sensitivity, and prediction error measure different properties. Partial annotations cannot establish exhaustive relevance, similarity scores are not identity probabilities, and a native predictor's accuracy is not an embedding-quality measurement. See [validation](validation.md) for reproducibility checks and the [bibliography](references.bib) for source references.
