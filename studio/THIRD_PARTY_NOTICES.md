# Third-party attribution and artifact terms

Copyright 2026 TEmBed Studio contributors

Studio's original code and documentation are covered by the repository's [Apache 2.0 license](../LICENSE). It does not replace the terms of the components below. Existing copyright/license notices in dependency source remain intact. This map identifies sources and recorded terms; it is informational and does not alter any component's license terms or grant redistribution rights.

## Bundled third-party source

TARTE-AI, © 2024–2025 The TARTE-AI developers, is bundled within the benchmark at `approaches/benchmark_approaches_src/tarte/tarte-ai`. Its [BSD 3-Clause license](../approaches/benchmark_approaches_src/tarte/tarte-ai/LICENSE.txt) and copyright notice remain authoritative for that code.

Python and frontend packages are installed separately from the locks; each keeps its own license. This source release does not redistribute a Python environment or `node_modules`. A binary/environment distribution must collect notices for the packages it actually contains.

The optional constructed-data environment pins [Mimesis 22.2.0](https://pypi.org/project/mimesis/22.2.0/), MIT License, copyright © 2016–Present Isaak Uchakaev (Likid Geimfari). Its installed wheel retains the upstream `licenses/LICENSE` notice. The dependency is installed separately from `requirements-generation.lock`; Studio defines the task template and oracle. Preserve the full upstream license when redistributing that environment.

## Downloaded checkpoints and pretrained vectors

The exact revisions, files, and SHA-256 values are in [models.json](manifests/models.json), [native-predictor.json](manifests/native-predictor.json), and [structural-model.json](manifests/structural-model.json). These files are downloaded during preparation and excluded from source Git.

| Artifact | Recorded source terms |
| --- | --- |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache 2.0, as recorded in its model card/manifest |
| [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2) | MIT, as recorded in its model card/manifest |
| [Granite embedding English R2](https://huggingface.co/ibm-granite/granite-embedding-english-r2) | Apache 2.0, as recorded in its model card/manifest |
| [TabDPT](https://huggingface.co/Layer6/TabDPT) | Apache 2.0, as recorded in its model card/manifest |
| [TARTE checkpoint/configuration](https://huggingface.co/inria-soda/tarte) | MIT in the model card; distinct from the BSD-licensed implementation |
| FastText `cc.en.300.bin` | Original pretrained-vector terms are **CC BY-SA 3.0**, according to the [official FastText distribution](https://fasttext.cc/docs/en/crawl-vectors.html). Studio downloads a byte-pinned `hi-paris/fastText` mirror; the mirror's MIT card does not replace the original vector terms. |

FastText attribution: Edouard Grave, Piotr Bojanowski, Prakhar Gupta, Armand Joulin, and Tomas Mikolov, *Learning Word Vectors for 157 Languages*, LREC 2018. Keep source attribution and applicable notices if distributing vectors or derived artifacts.


## Downloaded data and evaluation provenance

Exact acquisition URLs, hashes, and terms references are in [sources.lock.json](studio_data/sources.lock.json); authored scenario specifications describe protocols and generated runtime manifests record preparation and splits. Downloading data for a local run is separate from publishing a data bundle.

| Data | Source and recorded terms |
| --- | --- |
| BIRD airline, book publishing, shipping databases | [BIRD project](https://bird-bench.github.io/) distribution is CC BY-SA 4.0; Studio uses the pinned `prem-research/birdbench` mirror. Retain original project/source attribution and examine individual-source terms when redistributing. |
| Amazon–Google matching records and labels | [Leipzig entity-resolution datasets](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) publish Amazon–GoogleProducts under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Studio acquires the [DeepMatcher structured distribution](https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md), which removes the description field and constructs blocked candidate pairs and train/validation/test splits. Retain both source attributions and these modifications. Citation: Hanna Köpcke, Andreas Thor, Erhard Rahm, *Evaluation of Entity Resolution Approaches on Real-World Match Problems*, PVLDB 3(1), 2010, 484–493. Historical preparation manifests record the terms known at preparation; the original-source license was verified for the static publication. The DeepMatcher software license is distinct from the dataset terms. |
| DBLP–ACM bibliographic records and labels | [Leipzig entity-resolution datasets](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) record CC BY 4.0 for the source collection. Studio acquires the [DeepMatcher experimental distribution](https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md); its inspected archive has no separate license statement. Retain both source attributions and the preprocessing/split limitations in the authored manifest. Citation: Hanna Köpcke, Andreas Thor, Erhard Rahm, *Evaluation of Entity Resolution Approaches on Real-World Match Problems*, PVLDB 3(1), 2010, 484–493. |
| Airfoil Self-Noise | [UCI dataset 291](https://archive.ics.uci.edu/dataset/291/airfoil%2Bself-noise), CC BY 4.0. Citation: Brooks, T., Pope, D., and Marcolini, M. (1989), *Airfoil Self-Noise*, UCI Machine Learning Repository, [DOI:10.24432/C5VW2C](https://doi.org/10.24432/C5VW2C). Studio creates a declared grouped settings split; it does not redistribute or claim an OpenML/TabArena split for this package. |
| Diamonds, OpenML dataset 46923 version 9 | [OpenML metadata](https://www.openml.org/d/46923) records **MIT License**, identifies the original ggplot2 data, and credits curation to the TabArena team. The byte-pinned metadata is acquired with the data. Retain the original source/citation; metadata is not a Studio-issued grant. |
| Diamonds repeat 0/fold 0 split | Published [TabArena](https://github.com/autogluon/tabarena) task 363631 artifact, used only for split IDs and target cross-checking. Studio does not use its model predictions. See [data provenance](docs/data-provenance.md) for recovery and verification after the original OpenML split endpoint failed. |

Diamonds citation: Hadley Wickham, *ggplot2: Elegant Graphics for Data Analysis*, Springer, 2016. BIRD, DeepMatcher, TabArena, and model research citations are collected in the [research bibliography](docs/references.bib).

## Static demo distribution

The static site includes bounded data slices, recorded model inputs, annotations, and experiment outputs. Source manifests describe the selection, normalization, and splits; traces record further transformations. BIRD-derived data retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) terms. Other datasets retain the terms above. Studio's software license does not replace these data licenses. Model weights and fitted pipelines are not included.

The compiled frontend includes React, React DOM, Scheduler, and Vite's module-preload helper. The build copies their copyright and license notices into `frontend-licenses.txt`, linked from **About this collection**.
