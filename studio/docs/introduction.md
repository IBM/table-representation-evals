# Meet TEmBed and Studio

Choose **Meet TEmBed · 5-minute tour** on the Studio home page. The introduction works in the local application and the precomputed public demo. It needs no model downloads or new experiment to read.

- **Essentials:** ten slides, five minutes of optional timed playback. Covers the problem, representations, reusable library components, an airline retrieval workflow, structural evidence, and adoption.
- **Full story:** twenty slides, about seventeen minutes. Adds the research motivation, intermediate results, source inspection, broader comparison, and other use cases.

Use Previous/Next, the contents menu, or the arrow/Page Up/Page Down keys while the slide heading is focused. Home and End jump to the beginning and end. Escape returns to Studio outside fullscreen. Each slide has a shareable URL. Switching versions keeps the current topic when it exists in both versions. The explanation can be hidden for a presentation and reopened for reading.

Playback is text only; it does not generate speech or inference. Interacting with a diagram, opening contents, or changing slides manually pauses playback. Switching to another browser tab also pauses it. On narrow screens, scroll to read the explanation. Playback is optional; reading at your own pace is the default.

## What you can reuse from TEmBed

TEmBed is both an evaluation framework and reusable Python software in the enclosing repository. Its installed packages are `benchmark_src` and `benchmark_approaches_src`. The benchmark's selected-environment setup installs these from source; follow the [benchmark installation instructions](../../README.md#section-2-installation).

| Your need | TEmBed component | Concrete use |
|---|---|---|
| Prepare table inputs | [Text serializers](../../approaches/benchmark_approaches_src/sentence_transformer/approach_utils.py) | Express rows, columns, or tables in a consistent format for supported text methods. |
| Connect a new model | [Component interfaces](../../benchmark_src/approach_interfaces/) | Implement the capabilities a model supports; for example, return one embedding per row. |
| Choose what to evaluate | [Task, dataset, approach, and run configurations](../../configs/README.md) | Select a task/dataset and compare compatible approaches under a declared protocol. |
| Execute and measure | [Experiment runner](../../run_experiments.py), [retrieval metrics](../../benchmark_src/utils/retrieval_metrics.py) | Dispatch configured jobs, evaluate their outcomes, and retain results and resolved configurations. |

For example, after setting up the benchmark environment, the shared row serializer can be used directly:

```python
import pandas as pd
from benchmark_approaches_src.sentence_transformer.approach_utils import convert_row_to_string

record = pd.Series({"TAIL_NUM": "N627AE", "ORIGIN": "PHL", "DEST": "MDT"})
print(convert_row_to_string(record))
# TAIL_NUM: N627AE; ORIGIN: PHL; DEST: MDT
```

This prepares input text; it does not itself compute an embedding. Other representation components determine how that text or structured input reaches a particular model.

## What Studio reuses and adds

Studio calls the shared row, column, and table serializers, resolves reference retrieval metrics and BIRD annotations through its source integration, and calls the shared TARTE and native TabDPT adapters. It adds interactive task composition, bounded search, source and model-input views, comparisons, and recorded traces. Standalone header/value text and bounded search are Studio adaptations; an interactive example is not automatically protocol-equivalent to a full benchmark run. See the [integration boundary](../integration/tembed/README.md).

## Run your first configured benchmark

1. Follow [benchmark setup](../../README.md#section-2-installation), select the approaches you need, and prepare the supported dataset using the [entity-matching dataset preparation script](../../benchmark_src/dataset_creation/em_datasets/create_benchmark.sh).
2. Download the YAML from the introduction, or copy [this starter configuration](examples/studio_first_run.yaml) to `configs/runs/studio_first_run.yaml` in that checkout.
3. From the repository root, run:

```sh
bash run.sh studio_first_run
```

The example selects the existing sentence-transformer approach, MiniLM, Amazon–Google, and row similarity search with top-k 10. It runs the full selected benchmark dataset, not a ten-query sample or a Studio replay. The runner writes results and resolved configurations under `results/studio_first_run/`. Existing completed results can be skipped; use a new output directory for a fresh attempt. See [run configuration](../../configs/README.md) for overrides and output behavior.

To add your own model, follow [How to Add Your Approach](../../README.md#section-3-how-to-add-your-approach). Implement the component interfaces for its capabilities, register the approach YAML, and select it in a run configuration. For example, a row embedding component implements `setup_model_for_task` and `create_row_embeddings_for_table`; the latter returns an array shaped `[number_of_rows, embedding_dimension]`. New models do not automatically become available in Studio's reviewed runtime catalog.

For an interactive first step, follow [Studio installation](installation.md). The benchmark and Studio have separate setup paths within the same repository. Use [benchmark export and portable experiments](benchmark-bridge.md) to understand the supported paths from an interactive investigation into a broader run or a reproducible bundle.

## Recorded evidence

The airline team is illustrative. The flight records and outcomes are drawn from the saved public collection; interacting with a slide does not recompute a model result.

- Linked workflow `d09f6efb8f3149cbb80f2cccead88ab1`: Granite table discovery determines the scope for independent E5 column and TF-IDF value searches. The annotated targets have ranks 1, 3, and absent respectively. Partial labels do not certify a complete answer.
- Source record `airline.Airlines:275314`: aircraft N627AE, date 2018/8/13, PHL → MDT, scheduled departure 1719 and actual departure 1722.
- Structural experiment `4f27b1b7f0f444149c5b61396cdee2f0`: destination movement preserves column multisets but changes relationships; the route count changes from 6 to 4. MiniLM fails the triplet comparison; TARTE passes with margin approximately 0.00000393. The recorded N627AE destination changes from MDT to BOS.
- Comparison `2617405e8d6e4cda92c0851cefcd23ee`: eight questions per method, four methods, 32 results. The chart reports mean average precision at 10 for this suite; it does not establish a universal model ranking.

The public app offers the actual rankings, source evidence, and downloadable traces. TEmBed's research contribution is described in *Towards Universal Tabular Embeddings: A Benchmark Across Data Tasks*, [PVLDB, 2026](https://doi.org/10.14778/3849423.3849436).
