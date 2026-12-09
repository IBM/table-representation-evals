# Getting Started

Studio asks: **does a representation preserve the information your task needs?** A representation turns a table, row, column, or value into something a search or prediction method can use. The best choice can change with the task.

Complete [installation](installation.md), run `python3 studio/scripts/studio.py run` from the TEmBed repository root, and open <http://127.0.0.1:8000/>. This tour needs no background in embeddings.

## Start with your situation

Choose a use case in the catalog, or define a new scenario. The planner asks about your goal, available data, what a correct result means, and practical constraints. You can save the plan at any point.

For example, choose **Find corresponding records** when reconciling two catalogs. Specify whether you mean the same entity, similar content, or suitable substitutes. Identity judgments do not establish similarity or substitution quality. Choose a prepared example, or import your own two CSV sources from the Inputs step. Review the proposed task and missing evidence before opening the workspace.

Without suitable labels, Studio opens exploration with quality metrics withheld. Use candidate results to inspect your problem and define judgments. A ready example and an available model do not establish that the model is suitable for your own workload.

Already know your benchmark? Use **Build a benchmark** to enter the shared workspace directly. Existing scenarios and your imported datasets use the same task controls.

## Learn the concepts

Open the primer lab from Studio, or open [the standalone primer](primers/lab.html) in a browser. Begin with how a table becomes a representation, then compare similarity with identity and relationships. The exercises use marked teaching examples and do not contribute benchmark measurements.

Return to the same experiment when ready. **Guide me** gives a short route; **Explain this** adds concepts; **Inspect evidence** exposes the experiment. Introductory and expert paths use the same data and outputs.

## Try the task families

| Task | First action | What to notice | Expert follow-up |
| --- | --- | --- | --- |
| Find the right data | Search a supplied example across real tables | Words can survive even when relationships change | Inspect table/column/value stages and model input; compare row reordering with value shuffling and inspect the count witness |
| Match the same product | Compare a catalog example with candidate listings | Similar names can describe different products | Inspect source restrictions, self-exclusion, rankings, and match/nonmatch/unknown annotations |
| Predict a value | Compare predictions for a held-out diamond | A prediction is an estimate with an observed error | Inspect train/development/test separation, features, raw-XGBoost/MiniLM-XGBoost/TabDPT, and error distributions |

DBLP–ACM adds a bibliographic record domain. Airfoil adds numeric prediction in dB with its own feature schema, grouped split, and fitted pipelines. Available predictors are specific to the selected dataset. For your own numeric data, the importer preserves target/unit/split choices and explains the separate fitting step.

Edit a prediction input and predict again. That combination has **unknown observed truth**, so Studio should not display a measured error. An unannotated product pair is **unknown**, not automatically a nonmatch. A count witness explains one relationship; it does not prove every relationship is preserved.

## Read the evidence

Inspect the actual model input before interpreting a score. Watch candidate scope, truncation, availability, and whether a result was recomputed or retrieved from a matching cache. Similarity is not identity probability; native TabDPT prediction is not an embedding-quality measurement.

Export/replay keeps the run configuration and provenance. Replay checks identity; drift means the inputs no longer describe the same experiment. For budget comparisons, run `python3 studio/scripts/studio.py evaluate` from that root first. See [scenario briefs](../scenarios/README.md) for deeper paths and the [runbook](demo-runbook.md) for a timed presentation.

## Compare and continue

Open **Compare a suite** to choose a small fixed case set, recipes, and variants. Preview the matrix before running it. Inspect scored/planned counts, unavailable or failed cells, paired differences, and cost. Variants with different candidate scopes remain separate protocols. A completed-case mean with missing outcomes does not establish an overall winner.

Open a case trace to inspect its inputs and judgments. Use the transfer tools to export a supported TEmBed configuration or a portable Studio run. Including data in a bundle is an explicit choice. Inspect its prerequisites, then reproduce a supported run in a fresh process. An exported report, a runnable configuration, and verified reproduced outputs are different states.

See [CSV import](data-import.md), [numeric data](regression-data.md), [comparisons](comparisons.md), and [benchmark/portable transfer](benchmark-bridge.md) for details and supported limits.

## Try a controlled example

With the optional generation environment installed, **Create a controlled example** makes a small two-source product catalog with declared identity truth. Preview the actual records and partitions before publishing. Use the normal comparison workbench to change missing fields, formatting, or typos while pairing the same cases. Reports keep unmatched cases and withhold quality where an intervention invalidates the labels. These constructed diagnostics do not establish suitability for a real population; see [controlled examples](generated-examples.md).
