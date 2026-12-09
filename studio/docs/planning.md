# Start with a use case

Studio offers two entrances to the same task workflow: describe a use case or
open a prepared benchmark workspace directly. The use-case catalog explains six
goals: finding tables, finding fields and values, finding corresponding records,
checking relationships, predicting a number, and discovering enrichment columns.
The enrichment goal currently identifies upstream support; it does not claim an
installed interactive task.

## Review the plan

The builder asks for five kinds of information:

1. **Goal:** the outcome you need. For record retrieval, distinguish the same
   entity, generally similar items, and substitutes.
2. **Inputs:** a prepared example, your registered data, or a proposal without
   data. Prediction also needs a declared numeric target.
3. **Correctness:** what makes a result correct, and which labels you have.
4. **Constraints:** available hardware, offline operation, preparation needs,
   and an optional latency budget.
5. **Review:** the proposed task, compatible dataset, starting recipes, label
   and split requirements, missing evidence, and any unresolved question.

Free text records your intent. It does not silently choose a task or model.
Ambiguous goals require a structured choice. A declared budget is a constraint
to measure; matching a task's capabilities does not prove that a recipe meets it.

## Evidence and exploration

Claiming to have complete labels does not manufacture them. The preview checks
the bound dataset's usable annotations and their task context. Partial record
judgments remain partial; unknown pairs do not become negatives.

When labels are absent or unreviewed, Studio proposes exploration. The resulting
request uses `evaluation_mode: exploration`, withholding quality scoring and
measured recipe selection. Similarity and substitution goals also use exploration
when the example only has entity-identity labels.

Structural comparison is different: a declared transformation and executable
witness can define a comparison without external relevance labels. Its exact
result remains a statement about that transformation and witness, not a general
representation-quality guarantee.

Example evidence is explicitly scoped to the prepared example. It does not
establish the best model for your data. The builder recommends starting
comparisons, including an appropriate baseline, and never presents a capability
match as a measured winner.

## Save and reuse

Save an incomplete plan as a local draft and resume it later. Drafts contain
the plan inputs; current data and model readiness are checked again when you
preview them. The default storage is `artifacts/plans`, or a `plans` subdirectory
of `TEMBED_ARTIFACT_ROOT`. `TEMBED_PLANS_ROOT` can override it. Drafts are bounded
local state and are ignored by Git.

After reviewing a compatible existing task and dataset, save a custom scenario.
It adds title, guidance, task/data bindings, and reviewed defaults to the local
catalog. Exploration mode remains explicit in its defaults. Creating a scenario
does not create labels, train a model, or add an executable task implementation.
See [catalog contracts](catalog.md) for contributor details.

## Service contracts

`GET /api/use-cases` returns authored use-case descriptors.
`POST /api/plans/preview` accepts version `1.0` with grouped `goal`, `inputs`,
`truth`, and `constraints` fields. The response includes questions, assumptions,
compatible datasets, annotation availability, starting recipes, and a bounded
`run_request` when execution is possible.

Draft endpoints list, save, retrieve, and delete local plans under
`/api/plans/drafts`. `POST /api/plans/scenarios` validates a reviewed plan and
registers its metadata-only scenario. The service models and deterministic rules
are in `api/planning.py`; catalog content is in `scenarios/use-cases.json`.
