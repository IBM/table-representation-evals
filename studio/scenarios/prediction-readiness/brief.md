# Predict a value

**Question:** Does this way of representing a record keep the information needed to predict its value?

This scenario compares raw-feature prediction, prediction from learned row representations, and a native tabular predictor on diamond prices. Offline preparation fits the pipelines; live interaction performs inference. Data, checkpoints, fitted models, and generated evidence stay outside source Git. See the authored [scenario specification](manifest.json).

## Data and scope

The source is OpenML diamonds dataset 46923 version 9, TabArena task 363631 repeat 0/fold 0, predicting price in USD. Studio uses 2,048 training, 256 development, and 512 held-out rows. The exact published split was recovered from a TabArena artifact and all target values cross-checked after the original OpenML endpoint failed; see [data provenance](../../docs/data-provenance.md). This is a bounded slice, not a full TabArena result.

Development rows come from the official training partition. Learned preprocessing is fitted on training data, then frozen for development selection and held-out evaluation. Targets and record IDs are excluded from model features and serialized encoder inputs.

A selected held-out record has an observed target for evaluating its prediction. A freely edited record has no observed truth: it can receive an exploratory prediction but has no measured error and does not enter held-out aggregates.

## Try it

1. Select a held-out diamond and inspect its features and the price unit.
2. Run a prediction, then compare it with the observed price and error. See [Prediction and evaluation](../../docs/primers/04-prediction-and-evaluation.md) for an introduction.
3. Compare the same row under raw-feature XGBoost, MiniLM embeddings plus XGBoost, and native TabDPT. Compare this individual result with aggregate held-out RMSE.
4. Edit carat or another feature and predict again. The result is a what-if estimate with unknown actual price. Export the recipe and trace to retain the inputs and provenance.

**Takeaway:** a representation useful for finding related records may not retain what a predictor needs. A good prediction on one example does not establish general accuracy or a causal explanation of price.

## Inspect the evidence

Compare the three pipelines under the same declared split. Native TabDPT is a complete prediction pipeline; its result does not by itself measure extracted embedding quality.

Inspect train/development/test identities, fitted preprocessing and model hashes, serialized encoder inputs, token coverage, hyperparameters, seeds, development selection, and held-out predictions. Native predictor metadata records context/support data where applicable. Dataset subsampling and prediction budgets apply beyond the currently visible record.

Read RMSE with its target scale and split identity. Individual errors can disagree with aggregate results. Inspect training/setup cost and warm inference latency separately; these costs depend on the local environment. Prediction errors cannot be numerically compared with retrieval MAP, and these experiments do not establish calibrated uncertainty intervals.

**Source references:** [TabArena task registry](../../../benchmark_src/tasks/tabarena_datasets.py), [dataset configuration](../../../configs/global_datasets.yaml), and the prediction methodology in the [source paper](https://arxiv.org/abs/2604.21696v3).
