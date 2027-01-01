## Preprocessing pipelines

`automl` now supports composable preprocessing pipelines so you can build
feature engineering recipes similar to `AutoGluon` or `caret`. Pipelines are
defined with the [`PreprocessingStep`](https://docs.rs/automl/latest/automl/settings/enum.PreprocessingStep.html)
enum and attached via either the `add_step` builder or by passing a full
[`PreprocessingPipeline`](https://docs.rs/automl/latest/automl/settings/struct.PreprocessingPipeline.html).

```rust
use automl::settings::{
    ClassificationSettings, PreprocessingPipeline, PreprocessingStep, RegressionSettings,
    StandardizeParams,
};
use automl::DenseMatrix;

let regression = RegressionSettings::<f64, f64, DenseMatrix<f64>, Vec<f64>>::default()
    .add_step(PreprocessingStep::Standardize(StandardizeParams::default()))
    .add_step(PreprocessingStep::ReplaceWithPCA {
        number_of_components: 5,
    });

let classification = ClassificationSettings::default().with_preprocessing(
    PreprocessingPipeline::new()
        .add_step(PreprocessingStep::AddInteractions)
        .add_step(PreprocessingStep::ReplaceWithSVD {
            number_of_components: 4,
        }),
);
```

Pipelines preserve the order of steps. A `Preprocessor::fit_transform` call fits
the whole pipeline into a fresh state and installs it only after every step
succeeds. If a refit fails, the previously fitted state is left untouched and
`preprocess` keeps applying it; a successful refit replaces the previous state,
and an empty pipeline clears it.

During supervised cross-validation,
each fold fits steps such as imputation, scaling, and PCA on that fold's
training rows. Both its training and validation rows use those fitted
transformations. Every candidate uses the same folds, including when shuffling.

After comparison, `train` fits the selected estimator and its preprocessing on
all training rows. `predict` reuses those transformations. Reserve a separate
test set before training to evaluate the model chosen by cross-validation.

Validation rows must fall within the fitted transform's domain. For example, set
a log offset based on the expected feature range so every shifted value is positive,
including values smaller than the minimum observed in a training fold.

### Supported preprocessing steps

The pipeline is intentionally modular so you can mix and match steps to
mirror popular `AutoML` defaults:

- **Scaling** – standard, min–max, or robust scaling via `ScaleParams`.
- **Imputation** – mean, median, or most-frequent replacement with
  `ImputeParams`.
- **Categorical encoders** – ordinal or one-hot encoding with optional dummy
  drop.
- **Power transforms** – per-column log or Box-Cox transforms with automatic
  shifting for strictly positive domains.
- **Column filters** – select or exclude features using `ColumnSelector`
  helpers.

Each state stores the fitted statistics (e.g., medians, category mappings) so
that the same transformation can be applied consistently during inference.

### Imputing missing values from CSV

Represent missing feature values in a CSV with the literal `NaN`. The CSV
loaders parse `NaN` as a missing `f64` value, while a blank cell causes a parse
error, so normalize blank cells before loading. Imputation applies to feature
columns, not targets, and each selected feature must have at least one observed
value in every training fold so its statistic can be fitted.

```rust
use automl::settings::{
    ColumnSelector, ImputeParams, ImputeStrategy, PreprocessingPipeline, PreprocessingStep,
    RegressionSettings,
};
use automl::utils::load_labeled_csv;
use automl::{DenseMatrix, RegressionAlgorithm, RegressionModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The fixture has a header row with two features and a finite target.
    // Row 2 has a missing feature_b (`NaN`) and row 3 has a missing feature_a.
    let (features, targets) = load_labeled_csv("tests/fixtures/imputation_sample.csv", 2)?;

    let settings = RegressionSettings::default()
        .with_number_of_folds(2)
        .only(&RegressionAlgorithm::default_linear())
        .with_preprocessing(PreprocessingPipeline::new().add_step(
            PreprocessingStep::Impute(ImputeParams {
                strategy: ImputeStrategy::Median,
                selector: ColumnSelector::All,
            }),
        ));

    let mut model = RegressionModel::new(features, targets, settings);
    model.train()?;

    // Prediction accepts raw rows with missing features; the fitted imputer
    // fills them before the linear model scores the row.
    let raw_row = DenseMatrix::from_2d_array(&[&[f64::NAN, 6.0]])?;
    let prediction = model.predict(raw_row)?;
    assert!(prediction[0].is_finite());

    Ok(())
}
```

### Example: AutoGluon-style defaults

```rust, no_run
use automl::settings::{
    CategoricalEncoderParams, CategoricalEncoding, ColumnFilterParams, ColumnSelector,
    ImputeParams, ImputeStrategy, PowerTransform, PowerTransformParams, PreprocessingPipeline,
    PreprocessingStep, RobustScaleParams, ScaleParams, ScaleStrategy,
};

let pipeline = PreprocessingPipeline::new()
    // Fill numeric columns with the median before scaling.
    .add_step(PreprocessingStep::Impute(ImputeParams {
        strategy: ImputeStrategy::Median,
        selector: ColumnSelector::Include(vec![0, 1, 2]),
    }))
    // Apply a robust scaler to guard against outliers (similar to AutoGluon).
    .add_step(PreprocessingStep::Scale(ScaleParams {
        strategy: ScaleStrategy::Robust(RobustScaleParams::default()),
        selector: ColumnSelector::Include(vec![0, 1, 2]),
    }))
    // One-hot encode categorical columns and drop the reference level.
    .add_step(PreprocessingStep::EncodeCategorical(CategoricalEncoderParams {
        selector: ColumnSelector::Include(vec![3, 4]),
        encoding: CategoricalEncoding::one_hot(true),
    }))
    // Optionally keep only the engineered features.
    .add_step(PreprocessingStep::FilterColumns(ColumnFilterParams {
        selector: ColumnSelector::Include(vec![0, 1, 2, 5, 6]),
        retain_selected: true,
    }));
```

### Example: caret-style log + standardization recipe

```rust, no_run
use automl::settings::{
    ColumnSelector, PowerTransform, PowerTransformParams, PreprocessingPipeline,
    PreprocessingStep, ScaleParams, ScaleStrategy, StandardizeParams,
};

let caret_like = PreprocessingPipeline::new()
    .add_step(PreprocessingStep::PowerTransform(PowerTransformParams {
        selector: ColumnSelector::Include(vec![0]),
        transform: PowerTransform::Log { offset: 0.0 },
    }))
    .add_step(PreprocessingStep::Scale(ScaleParams {
        strategy: ScaleStrategy::Standard(StandardizeParams::default()),
        selector: ColumnSelector::All,
    }));
```

## Cross-validation and model selection

For configured preprocessing, use `ClassificationModel` or `RegressionModel`
and call `train` or `train_with_algorithm`. These model APIs keep the fitted
pipeline for predictions on raw features. Algorithm-level `cv` returns a fitted
estimator and requires the pipeline setting to be empty.

Classification uses stratified folds by default. `with_validation_seed(seed)`
shuffles reproducibly while retaining class proportions. Regression uses the
same seed setting for shuffled K-fold validation. Set each estimator's seed
independently to reproduce randomized fits.

Use `ValidationSplit { train, validation }` with `train_with_splits` to supply
indices into the training table. A split requires nonempty, disjoint row sets
and rejects duplicate or out-of-range indices. The same split applies to all
candidates. Supply only earlier observations in each training window for
forward validation, or keep every occurrence of a group on one side. The
selected estimator refits on all supplied rows. Keep any independent test set
outside those rows.

`leaderboard()` provides the actual shared splits, the metric and configuration,
each candidate's fold scores and cumulative fit time, and the selected row.
A candidate that fails stays visible with the fold or refit error. R² is
undefined on folds with constant targets. Such scores are absent from the
report, and candidates are ranked on the mean of their defined validation
scores. Ties and runs without a defined score use candidate order.

Classification can rank by accuracy, balanced accuracy, log loss, or binary
ROC AUC. Probability metrics skip estimators without probability predictions
and require every class in every training split. Binary ROC AUC also requires
both classes in every validation split and treats the larger label as
positive. Probability columns are ordered by ascending class label, including
after save and load.
