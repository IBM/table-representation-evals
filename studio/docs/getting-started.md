# Getting Started

Studio asks: **does a representation preserve the information your task needs?** A representation turns a table, row, column, or value into something a search or prediction method can use. The best choice can change with the task.

Complete [installation](installation.md), run `python3 studio/scripts/studio.py run` from the TEmBed repository root, and open <http://127.0.0.1:8000/>. This tour needs no background in embeddings.

## Learn the concepts

Open the primer lab from Studio, or open [the standalone primer](primers/lab.html) in a browser. Begin with how a table becomes a representation, then compare similarity with identity and relationships. The exercises use marked teaching examples and do not contribute benchmark measurements.

Return to the same experiment when ready. **Guide me** gives a short route; **Explain this** adds concepts; **Inspect evidence** exposes the experiment. Introductory and expert paths use the same data and outputs.

## Try three questions

| Task | First action | What to notice | Expert follow-up |
| --- | --- | --- | --- |
| Find the right data | Search a supplied example across real tables | Words can survive even when relationships change | Inspect table/column/value stages and model input; compare row reordering with value shuffling and inspect the count witness |
| Match the same product | Compare a catalog example with candidate listings | Similar names can describe different products | Inspect source restrictions, self-exclusion, rankings, and match/nonmatch/unknown annotations |
| Predict a value | Compare predictions for a held-out diamond | A prediction is an estimate with an observed error | Inspect train/development/test separation, features, raw-XGBoost/MiniLM-XGBoost/TabDPT, and error distributions |

Edit a prediction input and predict again. That combination has **unknown observed truth**, so Studio should not display a measured error. An unannotated product pair is **unknown**, not automatically a nonmatch. A count witness explains one relationship; it does not prove every relationship is preserved.

## Read the evidence

Inspect the actual model input before interpreting a score. Watch candidate scope, truncation, availability, and whether a result was recomputed or retrieved from a matching cache. Similarity is not identity probability; native TabDPT prediction is not an embedding-quality measurement.

Export/replay keeps the run configuration and provenance. Replay checks identity; drift means the inputs no longer describe the same experiment. For budget comparisons, run `python3 studio/scripts/studio.py evaluate` from that root first. See [scenario briefs](../scenarios/README.md) for deeper paths and the [runbook](demo-runbook.md) for a timed presentation.
