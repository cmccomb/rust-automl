# Changelog

## 0.5.0

- Upgrade the SmartCore backend to 0.9.1.
- Add reproducible supervised validation and a programmatic model leaderboard.
- Add classification probabilities and additional selection metrics.

## 0.4.0

- Save and reload all 22 built-in estimators, including XGBoost, every
  classifier, and the full fitted clustering comparison.
- Preserve clustering assignments in training row order with
  `ClusteringModel::training_assignments`. Restored comparisons can evaluate
  those assignments and retain previously computed metrics.
- Add `SupervisedModel::train_with_algorithm` to fit and export a chosen
  estimator with the configured preprocessing and training options.
- Store fitted pairwise support vector classifiers with a deterministic
  voting tie break. Preserve non-finite naive Bayes log probabilities.
- Write artifact format 2 with SmartCore 0.4.10. The loader requires the
  current artifact format and backend version.

## 0.3.2

- Compare built-in regressors and classifiers on common cross-validation folds.
  Fit preprocessing on each fold's training rows, then refit the selected
  estimator and preprocessing on the full training set for inference.
- Add versioned JSON `save`/`load` for nine regression families and their fitted
  preprocessing. Loaded models predict and can be saved again without training data.
- Validate raw input column counts before prediction for both trained and loaded
  supervised models. Save the expected count in the artifact.
- Explain how to exclude XGBoost when training a model for export. An unsupported
  save returns an error before replacing an existing artifact.
- Save atomically and default new Unix artifacts to owner-only permissions.
- Preserve floating-point category values exactly across JSON decoding.
- Persist SVR support vectors, kernels, coefficients, bias, and input width,
  including valid constant models with no support vectors.
- Retain 0.3.1 retraining behavior and add round trips across kernels, KNN
  distance/search settings, preprocessing variants, and f32/f64 models.
- Add a runnable persistence API example and a version-1 compatibility fixture.

## 0.3.1

- Replace the supervised-model leaderboard on each successful `train()` call,
  so earlier models cannot override a newly selected algorithm.
- Preserve the last successful models, fitted preprocessing, and score labels
  when retraining fails. Failed initial training no longer exposes partial models.
- Return a parameter error when no algorithms are selected or the supervised
  fold count is outside `2..=number_of_training_rows`.
- Make regression `only(...)` replace previous `only(...)` and `skip(...)` choices.
- Shorten the README around a tested quickstart, move detailed preprocessing
  recipes into the cookbook, and remove obsolete feature and capability claims.
