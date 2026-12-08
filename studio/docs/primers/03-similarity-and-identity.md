# Similar is not the same

**Learn:** interpret a ranked candidate without treating similarity as proof of identity.

Imagine a synthetic portable music player listed as “ArcSound Mini 2, 32 GB, black.” Another seller might write “AS Mini2 black 32GB.” Different wording can describe the same product. “ArcSound Mini 2, 64 GB, black” is very similar text but a different capacity variant. A listing with no capacity may be impossible to resolve from the available evidence.

Try those three cases in the [product comparison lab](lab.html#identity). The invented example supplies labels for teaching; these are not real catalog annotations or model predictions. No similarity score is computed there.

```mermaid
flowchart LR
  Q[Selected product record] --> Retrieve[Rank candidate records]
  Retrieve --> Inspect[Inspect attributes and source evidence]
  Inspect --> Positive[Annotated match]
  Inspect --> Negative[Annotated nonmatch]
  Inspect --> Unknown[Unannotated or insufficient evidence]
```

**Diagram in words:** retrieval narrows what to inspect. Identity decisions need appropriate evidence. Known matches, known nonmatches, and unknown pairs are different states; missing annotation is not proof of a mismatch.

A ranking answers “which candidates should I inspect first?” A relevance protocol determines which candidates count as correct for evaluation. The same rows might be relevant under product recommendation but incorrect under exact product identity. That is why the task and labels must be visible.

**Recall@k** asks how many of the annotated relevant items appear in the first `k` results, relative to the number of annotated relevant items. **Average precision** also rewards placing relevant items earlier; **MAP** averages it over queries. Exact cutoff and denominator conventions vary, so Studio should expose the benchmark's actual definition. A ranking metric describes the declared annotations and candidate universe, not all possible real-world matches.

**Misconception:** “A score of 0.9 means a 90% chance of a match.” Cosine similarity has no such guarantee. It can be useful for ranking within a model, but needs a separately evaluated calibration procedure to support probability claims.

**Check your understanding:** two televisions have the same brand and series but different screen sizes. What additional attributes or labels would justify saying they are the same sellable product? What can you conclude if the pair is unannotated?

**Go deeper:** inspect original pair labels, model-visible attributes, candidate-source filters, self-match exclusion, ties, and query-specific ranks. Check whether a filter changes the search problem before comparing metrics. Never tune on the held-out examples used to report the final result.

Continue to [Match the same product](../../scenarios/catalog-matching/brief.md) and its [expert investigation](../../scenarios/catalog-matching/brief.md#expert-path--inspect-the-same-run).
