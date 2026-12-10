# From similarity to prediction

**Learn:** distinguish a prediction from its observed target, and one example's error from evidence across held-out records.

A prediction task uses known attributes to estimate a target, such as price. A representation that brings related descriptions close together may discard precise numeric information the predictor needs. Test prediction directly instead of assuming a good retrieval model will be a good prediction pipeline.

```mermaid
flowchart LR
  Train[Training features and targets] --> Fit[Fit preprocessing and predictor]
  Fit --> Frozen[Frozen fitted artifacts]
  Dev[Development records] --> Select[Choose recipe]
  Frozen --> Select
  Select --> Final[Selected fitted pipeline]
  Test[Held-out features only] --> Final
  Final --> Pred[Predictions]
  Truth[Held-out targets kept separate] --> Eval[Evaluate error]
  Pred --> Eval
```

**Diagram in words:** fit using training data, select a recipe using development data, and assess it on untouched test records. The predictor sees test features, not test targets. Fit learned preprocessing only on training data; repeat/fold and refitting choices must be explicit in a real protocol.

If a held-out target is 100 and the prediction is 110, the signed error is +10 and the absolute error is 10. **MAE** is the mean absolute error. **RMSE** squares each error, averages the squares, and takes the square root, so larger errors receive greater weight. Both need a stated target scale and unit.

In the [interactive lab](lab.html#prediction), illustrative pipeline A is exact on the first of four records but misses the other three by 50. Illustrative pipeline B misses each by 10. A wins on the first example, while B has lower aggregate error. These are chosen teaching numbers, not trained models or benchmark results.

The research scenario will compare three distinct pipelines: raw features into XGBoost, learned row embeddings into XGBoost, and a native tabular predictor. A native predictor's accuracy describes the complete prediction method; it does not establish the quality of extracted embeddings.

**Misconception:** “If I edit a row, I can immediately see whether the new prediction is correct.” An edited hypothetical record usually has no observed target. Show its prediction as a what-if result, with actual value and error marked unknown. Do not add it to held-out evaluation. A prediction change is not a causal effect.

**Check your understanding:** a method wins on your favorite example but loses on the held-out set. Which result supports its expected performance on the declared workload? What additional evidence might you inspect?

**Go deeper:** audit split IDs, target exclusion, fitted preprocessing, checkpoint/data/artifact hashes, tuning budget, native support/context data, failed predictions, and warm inference cost. Verify the aggregate metric from saved per-record outputs.

Continue to [Predict a value](../../scenarios/prediction-readiness/brief.md) and its [expert investigation](../../scenarios/prediction-readiness/brief.md#expert-path--inspect-the-same-run).
