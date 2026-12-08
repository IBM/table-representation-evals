# Small glossary

| Term | Meaning in Studio |
| --- | --- |
| Representation | A form of the data used by a task; it can be raw features, serialized text, or a learned structure. |
| Embedding / encoder | A learned numerical representation / the model that produces it. |
| Granularity | The represented object: cell, row, column, or table. |
| Serialization | The exact text or structured input assembled from a table for a model. |
| Candidate universe | The objects eligible to appear in a search result; restrictions change the task. |
| Similarity score | A comparison within a declared representation space; not automatically a probability. |
| Grounding | Linking a phrase to actual tables, columns, or stored values with source coordinates. |
| Entity identity | Whether records refer to the same entity under the task's definition, such as the same product variant. |
| Ground truth / labels | Reference annotations or observed targets used for evaluation, with their source and coverage limits. |
| Structural equivalence | For the demonstrated relational task, equal typed records and duplicate counts under stable column identities despite display reordering. |
| Perturbation | A controlled input change whose realized effect and intended invariant are recorded. |
| Triplet margin | Within one model, similarity to a declared positive minus similarity to a declared negative, relative to the same anchor. |
| Recall@k / MAP | Task-specific ranking measures of annotated target recovery and ranking quality; exact definitions must be disclosed. |
| Target / residual | The value a predictor estimates / predicted minus observed value, using the declared sign convention. |
| RMSE / MAE | Aggregate prediction error measures; both require the target scale and unit. |
| Held-out evaluation | Assessment on records excluded from fitting and recipe selection. |
| Leakage | Evaluation information influencing training, input preparation, selection, or serving when the protocol should exclude it. |
| Recipe | A fully specified model, data preparation, input coverage, configuration, and revision for an operation. |
| Trace | The inspectable record of actual inputs, outputs, costs, failures, provenance, and evaluation scope. |
| Projection | A lower-dimensional picture of representations; it can distort original distances. |

Return to the [primers](README.md) or [scenarios](../../scenarios/README.md).
