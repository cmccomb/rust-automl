[![ci](https://github.com/cmccomb/rust-automl/actions/workflows/ci.yml/badge.svg)](https://github.com/cmccomb/rust-automl/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/automl.svg)](https://crates.io/crates/automl)
[![docs.rs](https://docs.rs/automl/badge.svg)](https://docs.rs/automl)

# `automl` with `smartcore`

Train, compare, and predict with machine-learning models in Rust, using
[SmartCore](https://docs.rs/smartcore/) estimators and configurable preprocessing.

## Install

Requires Rust 1.89 or later.

```toml
automl = "0.5.0"
```

## Quickstart

Compare classifiers with cross-validation, inspect their scores, and predict with
the best model:

```rust
use automl::{ClassificationModel, ClassificationSettings, DenseMatrix};
use automl::settings::Metric;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows: Vec<Vec<f64>> = (0..24).map(|i| vec![f64::from(i)]).collect();
    let features = DenseMatrix::from_2d_vec(&rows)?;
    let labels: Vec<u32> = (0..24).map(|i| u32::from(i >= 12)).collect();
    let settings = ClassificationSettings::default()
        .with_number_of_folds(3)
        .with_validation_seed(42)
        .sorted_by(Metric::LogLoss);
    let mut classifier = ClassificationModel::new(features, labels, settings);
    classifier.train()?;

    if let Some(report) = classifier.leaderboard() {
        for entry in &report.entries {
            println!("{} {:?} {:?}", entry.algorithm, entry.mean_validation_score(), entry.status);
        }
    }
    let predictions = classifier.predict_proba(DenseMatrix::from_2d_array(&[&[2.0], &[20.0]])?)?;
    println!("Probability columns for classes {:?}", predictions.classes);
    Ok(())
}
```

An individual candidate failure appears in the leaderboard. If the whole run
fails, the last successful model and its report remain available. Classification
stratifies folds by default. Use `train_with_splits` to supply row indices for
grouped, time-ordered, or holdout validation. See
[supervised validation](docs/preprocessing.md#cross-validation-and-model-selection)
for the scoring and refit rules.

## Models and preprocessing

- **Regression:** linear, ridge, lasso, elastic net, decision trees, random forests,
  extra trees, KNN, support vector regression, and `XGBoost`.
- **Classification:** decision trees, random forests, Extra Trees, logistic
  regression, KNN, support vector classifiers, and naive Bayes variants.
  Decision trees, KNN, and both forest classifiers provide class probabilities.
  Enable the Extra Trees classifier with `with_extra_trees_classifier_settings`.
- **Clustering:** K-means, DBSCAN, and agglomerative clustering.
- **Preprocessing:** scaling, imputation, categorical encoding, power transforms,
  column selection, PCA/SVD, interactions, and polynomial features.

Configure algorithms and pipelines through
[`settings`](https://docs.rs/automl/latest/automl/settings/index.html).
Fitted preprocessing is reused for inference. See the
[cookbook](https://docs.rs/automl/latest/automl/cookbook/index.html) for pipeline
recipes and [preprocessing documentation](docs/preprocessing.md) for how
preprocessing interacts with cross-validation.

## Examples and CSV input

```sh
cargo run --example breast_cancer_csv
cargo run --example diabetes_regression
```

CSV loading is available without feature flags through
[`load_csv_features`](https://docs.rs/automl/latest/automl/utils/fn.load_csv_features.html)
and [`load_labeled_csv`](https://docs.rs/automl/latest/automl/utils/fn.load_labeled_csv.html).

[API documentation](https://docs.rs/automl) · [Changelog](CHANGELOG.md)

## Save and reload a model

Call `save("model.json")` on a fitted regression, classification, or clustering
model. Call `load("model.json")` on the same model type with the same numeric
and container types. Use raw feature columns in the original training order.

Supervised artifacts include the selected estimator and fitted preprocessing.
Clustering artifacts include every fitted algorithm and the original cluster
assignments. All built-in estimators support save and load, including
`XGBoost` and support vector classifiers. The
[diabetes example](examples/diabetes_regression.rs) shows the regression round trip.
See the [persistence guide](docs/persistence.md) for model behavior and file compatibility.
