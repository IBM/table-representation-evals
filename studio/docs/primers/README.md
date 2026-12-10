# Start with the table

You do not need to know about embeddings to use TEmBed Studio. Begin with a familiar question: **what information does my data task need to keep?** These primers explain the basics before you open a scenario, or provide a short detour from an experiment. Expert links lead directly to the relevant evidence and protocols.

**Try the [interactive learning lab](lab.html).** It runs offline in a browser with no installation. Its order, product, and prediction examples are synthetic; every displayed result is a deterministic calculation or an explicit fixture label, not a model result. Each lesson also has a text version below.

| Primer | What you will learn | Visual or interaction | Continue into the Studio |
| --- | --- | --- | --- |
| [1. What is a representation?](01-representations.md) | What embeddings do and what cells, rows, columns, and tables represent | Select a part of a table; inspect the input → representation → task diagram | Any scenario; inspect actual model input |
| [2. Same values, different relationships](02-structure.md) | Why whole-row reordering differs from moving individual values | Reorder records or shuffle item values, then compare a query result | [Find the right data](../../scenarios/grounded-analytics/brief.md) |
| [3. Similar is not the same](03-similarity-and-identity.md) | How ranking differs from identity and how missing labels limit conclusions | Compare differently worded product listings and distinct variants | [Match the same product](../../scenarios/catalog-matching/brief.md) |
| [4. From similarity to prediction](04-prediction-and-evaluation.md) | Why prediction needs a target and held-out evaluation | Reveal a target; compare one row's error with aggregate RMSE | [Predict a value](../../scenarios/prediction-readiness/brief.md) |

Read all four in roughly ten minutes, or choose only the concept you need. [The glossary](glossary.md) provides short definitions. The production UI exposes **Explain this**, **Guide me**, and an embedded learning lab; closing them returns to the same selected experiment. The standalone lab still works without the application or model downloads.

## Learning and accessibility

Every primer includes a concrete learning objective, a familiar example, a visualization with a text equivalent, a common misconception, a fresh-example check, and a path to an expert investigation. Do not require a compulsory tutorial or ask visitors to declare themselves beginners.

Keep source data visible alongside simplified pictures. Schematic vectors are illustrative numbers, never fabricated measured embeddings. A future two-dimensional projection must be labeled as a projection that can distort distances; it is optional exploration, not an explanation of model reasoning. Similarity, structural equivalence, identity, and prediction error remain distinct concepts.

Use keyboard controls, visible focus, semantic tables and captions, text alongside color, readable contrast, and reduced-motion support. Essential information cannot depend on hovering or animation. The HTML lab has no network dependencies; the Markdown diagrams have adjacent text explanations for renderers that do not support Mermaid.
