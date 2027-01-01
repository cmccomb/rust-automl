# Model persistence

All built-in regression, classification, and clustering models support
`save(path)` and `load(path)`. Use the same model, numeric, and container types
when loading. Send raw features in the same column order used for training.

## Supervised models

A regression or classification artifact stores the selected estimator,
the fitted preprocessing pipeline, and the expected input column count.
It records the shared configuration, the selected estimator's parameters,
and the probability-column label order when the estimator supports
probabilities. The training leaderboard retains the full candidate configuration. Reloaded models can predict and save
again. To train again, construct a model with raw features and targets.

Use `train_with_algorithm` to evaluate and fit a specific configured estimator
for export. The `diabetes_regression` example runs a model comparison and
demonstrates regression save and load. The
[`classification_persistence` example](../examples/classification_persistence.rs)
fits a decision tree with nonconsecutive labels, saves and reloads it, and checks
that raw-feature predictions, probability columns, and column labels match. Read
the probability column labels from `predict_proba(..).classes`
(`ClassProbabilities::classes`); they are listed in ascending label order.

- **Regression** covers linear, ridge, lasso, elastic net, decision trees,
  random forests, extra trees, KNN, support vector regression, and XGBoost.
- **Classification** covers decision trees, random forests, Extra Trees, KNN, logistic
  regression, support vector classification, and Gaussian, Bernoulli,
  multinomial, and categorical naive Bayes.

Support vector models store fitted support vectors, coefficients, and their
kernel. The classifier stores each fitted pairwise decision and breaks voting
ties by choosing the smallest label. Naive Bayes state is encoded as CBOR
inside the JSON file so valid infinite log probabilities survive reload.

## Clustering models

A clustering artifact stores every algorithm fitted in the comparison, its
assignments in training row order, and evaluation scores when available.
Use `training_assignments(algorithm)` to recover the original labels after
loading. K-means and DBSCAN can assign new observations with the fitted model.
Agglomerative `predict_with` clusters the supplied batch independently.

A reloaded clustering model can predict, evaluate the saved assignments
against reference labels, and save again. Call `ClusteringModel::new` with
raw data before fitting again.

## Artifact format

AutoML 0.5 uses format version 3 and SmartCore 0.9.1. The loader requires
the current artifact format and backend version before decoding fitted state.
Train and save new artifacts with 0.5 to use this format.

Saves replace the destination atomically. The parent directory must exist.
On Unix, new files use mode 0600, and overwrites retain the destination's
existing permissions. Load files from trusted sources. An artifact may contain
training examples or training-derived data, including KNN or DBSCAN examples,
support vectors, and cluster assignments.

## Verification

`cargo test --test model_persistence` covers all 23 built-in algorithm families,
atomic save behavior, prediction and assignment parity, and malformed artifacts.
The suite loads the [current model snapshot](../tests/fixtures/model_snapshot.json),
checks its predictions, and verifies that saving it reproduces the current
format. For an incompatible format change, increment the format version and
replace this snapshot with one written by the current `save` implementation.
Tests generate invalid headers from the current snapshot. The public examples
run with `cargo test --doc`.
