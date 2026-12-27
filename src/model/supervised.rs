//! Generic supervised model implementation.

use std::{
    cmp::Ordering,
    fmt::{Display, Formatter},
    path::Path,
    time::{Duration, Instant},
};

use crate::model::{
    CandidateStatus, FoldScore, Leaderboard, LeaderboardEntry, ValidationSplit,
    comparison::ComparisonEntry,
    error::{ModelError, ModelResult},
    persistence::{
        ArtifactHeader, PersistenceError, PersistenceResult, read_artifact, write_atomic,
    },
    preprocessing::Preprocessor,
    validation::validate_splits,
};
use crate::settings::{
    ClassificationSettings, FinalAlgorithm, Metric, RegressionSettings, SettingsError,
    SupervisedSettings,
};
use comfy_table::{
    Attribute, Cell, Table, modifiers::UTF8_SOLID_INNER_BORDERS, presets::UTF8_FULL,
};
use humantime::format_duration;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use smartcore::error::{Failed, FailedError};
use smartcore::linalg::{
    basic::{
        arrays::{Array, Array1, Array2, MutArrayView1},
        matrix::DenseMatrix,
    },
    traits::{
        cholesky::CholeskyDecomposable, evd::EVDDecomposable, qr::QRDecomposable,
        svd::SVDDecomposable,
    },
};
use smartcore::model_selection::{BaseKFold, CrossValidationResult};
use smartcore::numbers::{basenum::Number, floatnum::FloatNumber, realnum::RealNumber};

const MODEL_FORMAT: &str = "automl-supervised-model";

#[derive(Serialize)]
struct ModelArtifactRef<'a, A, P, O> {
    #[serde(flatten)]
    header: ArtifactHeader,
    input_columns: usize,
    settings: &'a serde_json::Value,
    #[serde(skip_serializing_if = "<[O]>::is_empty")]
    classes: &'a [O],
    algorithm: &'a A,
    preprocessor: &'a P,
}

#[derive(Deserialize)]
struct ModelArtifact<A, S, P, O> {
    input_columns: usize,
    settings: S,
    classes: Option<Vec<O>>,
    algorithm: A,
    preprocessor: P,
}

type Candidate<A> = (LeaderboardEntry, Option<A>);
type LabelMetric<Y> = fn(&Y, &Y) -> f64;

fn invalid(message: &str) -> Failed {
    Failed::because(FailedError::ParametersError, message)
}

fn rank_entries(a: &LeaderboardEntry, b: &LeaderboardEntry, metric: Metric) -> Ordering {
    match (a.mean_validation_score(), b.mean_validation_score()) {
        (Some(a), Some(b)) if metric.higher_is_better() => b.total_cmp(&a),
        (Some(a), Some(b)) => a.total_cmp(&b),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => {
            (b.status == CandidateStatus::Completed).cmp(&(a.status == CandidateStatus::Completed))
        }
    }
}

/// Trait representing a supervised learning algorithm.
pub trait Algorithm<ASettings>: Sized {
    /// Numeric type for features.
    type Input: RealNumber + FloatNumber;
    /// Numeric type for targets.
    type Output: Number;
    /// Feature matrix type.
    type InputArray: Clone
        + Array<Self::Input, (usize, usize)>
        + Array2<Self::Input>
        + EVDDecomposable<Self::Input>
        + SVDDecomposable<Self::Input>
        + CholeskyDecomposable<Self::Input>
        + QRDecomposable<Self::Input>;
    /// Target vector type.
    type OutputArray: Clone + MutArrayView1<Self::Output> + Array1<Self::Output>;

    /// Predict values for new data.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] if the underlying algorithm cannot produce predictions.
    fn predict(&self, x: &Self::InputArray) -> Result<Self::OutputArray, Failed>;

    /// Perform cross-validation on the supplied features and return a trained
    /// model entry.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] if model training or evaluation fails.
    fn cross_validate_model(
        self,
        x: &Self::InputArray,
        y: &Self::OutputArray,
        settings: &ASettings,
    ) -> Result<ComparisonEntry<Self>, Failed>;

    /// Supply the scoring function for shared cross-validation.
    ///
    /// Implement this together with [`Self::fit_for_cross_validation`] to
    /// compare all candidates on the same folds with fold-local preprocessing.
    /// The default delegates to [`Self::cross_validate_model`] for models without
    /// a preprocessing pipeline.
    ///
    /// # Errors
    ///
    /// Returns a settings error if the requested metric cannot be computed.
    #[allow(clippy::type_complexity)]
    fn cross_validation_metric(
        _settings: &ASettings,
    ) -> Result<Option<fn(&Self::OutputArray, &Self::OutputArray) -> f64>, SettingsError> {
        Ok(None)
    }

    /// Fit a fresh instance of this algorithm on a prepared feature matrix.
    ///
    /// [`SupervisedModel::train`] uses this method for each training fold and
    /// again for the selected algorithm on all training rows.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] if fitting fails or this algorithm does not implement
    /// shared cross-validation.
    fn fit_for_cross_validation(
        &self,
        _x: &Self::InputArray,
        _y: &Self::OutputArray,
        _settings: &ASettings,
    ) -> Result<Self, Failed> {
        Err(Failed::fit("algorithm does not support fold-local fitting"))
    }

    /// Retrieve all algorithm variants available for comparison.
    fn all_algorithms(settings: &ASettings) -> Vec<Self>;

    /// Name used in the public training report.
    fn candidate_name(&self) -> String {
        std::any::type_name::<Self>().to_string()
    }

    /// Field containing this candidate's parameters in serialized settings.
    fn parameter_key(&self) -> Option<&'static str> {
        None
    }

    /// Override the default K-fold split generator for this algorithm family.
    fn validation_splits(
        _targets: &Self::OutputArray,
        _settings: &SupervisedSettings,
    ) -> Option<Vec<ValidationSplit>> {
        None
    }

    /// Stable class labels in probability-column order.
    fn class_labels(_targets: &Self::OutputArray) -> Vec<Self::Output> {
        Vec::new()
    }

    /// Whether this estimator supplies class probabilities.
    fn supports_probabilities(&self) -> bool {
        false
    }

    /// Predict class probabilities on a prepared feature matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] if this estimator does not expose probabilities or cannot predict.
    fn predict_probabilities(&self, _x: &Self::InputArray) -> Result<DenseMatrix<f64>, Failed> {
        Err(Failed::predict(
            "this estimator does not expose class probabilities",
        ))
    }

    /// Score probability predictions for a validation split.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] for unsupported metrics or invalid predictions.
    fn score_probabilities(
        &self,
        _x: &Self::InputArray,
        _y: &Self::OutputArray,
        _classes: &[Self::Output],
        _metric: Metric,
    ) -> Result<f64, Failed> {
        Err(Failed::fit(
            "this estimator does not support probability metrics",
        ))
    }

    /// Explain why this trained algorithm cannot be persisted, if applicable.
    ///
    /// Algorithms are persistable by default when their type implements Serde's
    /// serialization traits. Implementations can override this method when an
    /// upstream model omits required state from its serialized representation.
    fn persistence_error(&self) -> Option<String> {
        None
    }

    /// Validate the stored probability-column labels against fitted model state.
    ///
    /// # Errors
    ///
    /// Returns a description when the probability labels are invalid.
    fn validate_probability_labels(
        _encoded: &serde_json::Value,
        _classes: Option<&serde_json::Value>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Validate inference state after it has been restored from an artifact.
    ///
    /// Implementations backed by upstream types with private fitted fields can
    /// inspect `encoded` at the versioned serialization boundary. The default
    /// accepts deserialized state without additional checks.
    ///
    /// # Errors
    /// Returns a description when the stored inference state is invalid.
    fn validate_persisted(_encoded: &serde_json::Value) -> Result<(), String> {
        Ok(())
    }
}

/// Accessor for common supervised settings.
pub trait SupervisedLearningSettings {
    /// Get the inner [`SupervisedSettings`].
    fn supervised(&self) -> &SupervisedSettings;

    /// Snapshot the configuration used by a training run for its report.
    fn training_settings(&self) -> Option<serde_json::Value> {
        None
    }
}

impl SupervisedLearningSettings for ClassificationSettings {
    fn supervised(&self) -> &SupervisedSettings {
        &self.supervised
    }

    fn training_settings(&self) -> Option<serde_json::Value> {
        serde_json::to_value(self).ok()
    }
}

impl<INPUT, OUTPUT, InputArray, OutputArray> SupervisedLearningSettings
    for RegressionSettings<INPUT, OUTPUT, InputArray, OutputArray>
where
    INPUT: FloatNumber + RealNumber,
    OUTPUT: FloatNumber,
    InputArray: CholeskyDecomposable<INPUT>
        + SVDDecomposable<INPUT>
        + EVDDecomposable<INPUT>
        + QRDecomposable<INPUT>
        + Array2<INPUT>
        + Clone,
    OutputArray: Array1<OUTPUT> + Clone,
{
    fn supervised(&self) -> &SupervisedSettings {
        &self.supervised
    }

    fn training_settings(&self) -> Option<serde_json::Value> {
        serde_json::to_value(self).ok()
    }
}

/// Generic model for supervised algorithms.
pub struct SupervisedModel<A, S, InputArray, OutputArray>
where
    A: Algorithm<S, InputArray = InputArray, OutputArray = OutputArray>,
    S: SupervisedLearningSettings,
    InputArray: Clone
        + Array<A::Input, (usize, usize)>
        + Array2<A::Input>
        + EVDDecomposable<A::Input>
        + SVDDecomposable<A::Input>
        + CholeskyDecomposable<A::Input>
        + QRDecomposable<A::Input>,
    OutputArray: Clone + MutArrayView1<A::Output> + Array1<A::Output>,
{
    /// Settings for the model.
    pub settings: S,
    /// Number of feature columns expected before preprocessing.
    input_columns: usize,
    /// Original training features used to recompute preprocessing steps.
    x_train_raw: InputArray,
    /// Training targets.
    y_train: OutputArray,
    leaderboard: Option<Leaderboard>,
    /// Preprocessor for feature engineering.
    preprocessor: Preprocessor<A::Input, InputArray>,
    fitted_algorithm: Option<A>,
    probability_classes: Vec<A::Output>,
    artifact_settings: Option<serde_json::Value>,
    /// Whether the model still owns the raw data required for training.
    has_training_data: bool,
}

impl<A, S, InputArray, OutputArray> SupervisedModel<A, S, InputArray, OutputArray>
where
    A: Algorithm<S, InputArray = InputArray, OutputArray = OutputArray>,
    S: SupervisedLearningSettings,
    InputArray: Clone
        + Array<A::Input, (usize, usize)>
        + Array2<A::Input>
        + EVDDecomposable<A::Input>
        + SVDDecomposable<A::Input>
        + CholeskyDecomposable<A::Input>
        + QRDecomposable<A::Input>,
    OutputArray: Clone + MutArrayView1<A::Output> + Array1<A::Output>,
{
    /// Create a new supervised model.
    pub fn new(x: InputArray, y: OutputArray, settings: S) -> Self {
        let input_columns = x.shape().1;
        Self {
            settings,
            input_columns,
            x_train_raw: x,
            y_train: y,
            leaderboard: None,
            preprocessor: Preprocessor::new(),
            fitted_algorithm: None,
            probability_classes: Vec::new(),
            artifact_settings: None,
            has_training_data: true,
        }
    }

    /// Train all available algorithms and record their performance.
    ///
    /// A successful call replaces the previous comparison and fitted preprocessing
    /// state. If training fails, the last successful model and its scores remain
    /// available; an initially untrained model remains untrained. Changes to
    /// [`Self::settings`] are not rolled back.
    ///
    /// Built-in algorithms are compared on the same folds. Each fold fits
    /// preprocessing on its training rows and applies the fitted transformation
    /// to its validation rows. The selected algorithm and its preprocessing are
    /// then fitted on the full training set for prediction.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] if feature and target row counts differ, no algorithms
    /// are selected, the fold count is outside `2..=number_of_training_rows`,
    /// preprocessing fails, every candidate fails, or the model was loaded
    /// without training data. Custom algorithms need shared cross-validation support to train
    /// with a preprocessing pipeline.
    pub fn train(&mut self) -> Result<(), Failed> {
        self.train_selected(None, None)
    }

    /// Evaluate and fit one explicitly selected algorithm with the model's settings.
    ///
    /// This supports exporting a particular estimator with [`Self::save`].
    /// Its algorithm-specific parameters must be configured in the settings.
    ///
    /// # Examples
    ///
    /// ```
    /// use automl::{ClassificationAlgorithm, ClassificationModel, ClassificationSettings, DenseMatrix};
    /// use automl::settings::{PreprocessingStep, StandardizeParams};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let features = DenseMatrix::from_2d_array(&[&[100.0], &[101.0], &[110.0], &[111.0]])?;
    /// let labels = vec![1_u32, 1, 2, 2];
    /// let settings = ClassificationSettings::default()
    ///     .with_number_of_folds(2)
    ///     .add_step(PreprocessingStep::Standardize(StandardizeParams::default()));
    /// let mut model = ClassificationModel::new(features, labels, settings);
    /// model.train_with_algorithm(ClassificationAlgorithm::default_decision_tree_classifier())?;
    /// let predictions = model.predict(DenseMatrix::from_2d_array(&[&[100.5], &[110.5]])?)?;
    /// assert_eq!(predictions, vec![1, 2]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] for the same data, preprocessing, and fitting errors as [`Self::train`].
    pub fn train_with_algorithm(&mut self, algorithm: A) -> Result<(), Failed> {
        self.train_selected(Some(algorithm), None)
    }

    /// Compare candidates on caller-supplied row indices.
    ///
    /// The selected estimator is refitted on all supplied rows when the
    /// settings request a final fit. Keep an independent test set outside
    /// the supplied data when evaluating the final estimator.
    ///
    /// # Examples
    ///
    /// ```
    /// use automl::{DenseMatrix, RegressionAlgorithm, RegressionModel, RegressionSettings, ValidationSplit};
    /// use automl::settings::Metric;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let x = DenseMatrix::from_2d_array(&[&[0.0], &[1.0], &[2.0], &[3.0]])?;
    /// let settings = RegressionSettings::default()
    ///     .only(&RegressionAlgorithm::default_linear())
    ///     .sorted_by(Metric::MeanAbsoluteError);
    /// let mut model = RegressionModel::new(x, vec![1.0, 3.0, 5.0, 7.0], settings);
    /// model.train_with_splits(&[ValidationSplit { train: vec![0, 1, 2], validation: vec![3] }])?;
    /// let report = model.leaderboard().unwrap();
    /// assert_eq!(report.entries[0].folds.len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] for invalid splits, unsupported custom algorithms,
    /// or the same training errors as [`Self::train`].
    pub fn train_with_splits(&mut self, splits: &[ValidationSplit]) -> Result<(), Failed> {
        self.train_selected(None, Some(splits))
    }

    /// Train one explicitly selected candidate on caller-supplied validation splits.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::train_with_splits`].
    pub fn train_with_algorithm_and_splits(
        &mut self,
        algorithm: A,
        splits: &[ValidationSplit],
    ) -> Result<(), Failed> {
        self.train_selected(Some(algorithm), Some(splits))
    }

    /// Return the report from the last successful training run.
    ///
    /// A failed retraining attempt preserves the previous report. A loaded
    /// artifact can run inference and has no training report.
    #[must_use]
    pub const fn leaderboard(&self) -> Option<&Leaderboard> {
        self.leaderboard.as_ref()
    }

    fn train_selected(
        &mut self,
        algorithm: Option<A>,
        explicit_splits: Option<&[ValidationSplit]>,
    ) -> Result<(), Failed> {
        let rows = self.x_train_raw.shape().0;
        if !self.has_training_data {
            return Err(Failed::fit(
                "a loaded model is inference-only and does not contain training data",
            ));
        }
        if rows != self.y_train.shape() {
            return Err(invalid("training feature and target row counts must match"));
        }
        let algorithms = algorithm.map_or_else(
            || A::all_algorithms(&self.settings),
            |candidate| vec![candidate],
        );
        if algorithms.is_empty() {
            return Err(invalid("no algorithms are selected for training"));
        }

        let sup = self.settings.supervised();
        let metric =
            A::cross_validation_metric(&self.settings).map_err(|err| invalid(&err.to_string()))?;
        let probability_metric = sup.sort_by.uses_probabilities();
        let shared = metric.is_some() || probability_metric;
        let splits = self.training_splits(shared, explicit_splits, rows)?;
        let settings = self.settings.training_settings();
        let mut candidates: Vec<_> = algorithms
            .into_iter()
            .map(|algorithm| {
                let parameters = algorithm
                    .parameter_key()
                    .and_then(|key| settings.as_ref()?.get(key))
                    .filter(|value| !value.is_null())
                    .cloned();
                let status = if probability_metric && !algorithm.supports_probabilities() {
                    CandidateStatus::Skipped("class probabilities are unavailable".to_string())
                } else {
                    CandidateStatus::Completed
                };
                let entry = LeaderboardEntry {
                    algorithm: algorithm.candidate_name(),
                    parameters,
                    fit_time: Duration::ZERO,
                    folds: Vec::new(),
                    status,
                };
                (entry, Some(algorithm))
            })
            .collect();
        if shared {
            self.compare_on_shared_folds(&mut candidates, &splits, metric)?;
        } else {
            self.compare_custom_candidates(&mut candidates);
        }
        candidates.sort_by(|(a, _), (b, _)| rank_entries(a, b, sup.sort_by));

        let mut preprocessor = Preprocessor::new();
        let fitted_algorithm = self.refit_candidate(&mut candidates, &mut preprocessor, shared)?;
        let fit_requested = matches!(sup.final_model_approach, FinalAlgorithm::Best);
        if fitted_algorithm.is_none()
            && (fit_requested
                || candidates
                    .iter()
                    .all(|(entry, _)| entry.status != CandidateStatus::Completed))
        {
            let reasons = candidates
                .iter()
                .filter_map(|(entry, _)| match &entry.status {
                    CandidateStatus::Completed => None,
                    CandidateStatus::Failed(reason) | CandidateStatus::Skipped(reason) => {
                        Some(format!("{}: {reason}", entry.algorithm))
                    }
                })
                .collect::<Vec<_>>()
                .join("; ");
            return Err(Failed::fit(&format!("no candidate succeeded: {reasons}")));
        }
        // A failed final fit can change the order of successful candidates.
        candidates.sort_by(|(a, _), (b, _)| rank_entries(a, b, sup.sort_by));
        let selected = fitted_algorithm.as_ref().map(|_| 0);

        self.probability_classes = fitted_algorithm
            .as_ref()
            .filter(|algorithm| algorithm.supports_probabilities())
            .map_or_else(Vec::new, |_| A::class_labels(&self.y_train));
        self.artifact_settings.clone_from(&settings);
        if let Some(key) = fitted_algorithm.as_ref().and_then(Algorithm::parameter_key)
            && let Some(configuration) = self
                .artifact_settings
                .as_mut()
                .and_then(serde_json::Value::as_object_mut)
        {
            // A rejected candidate can have invalid parameters. The inference
            // artifact only needs the configuration of the fitted estimator.
            configuration.retain(|field, _| !field.ends_with("_settings") || field == key);
        }
        self.preprocessor = preprocessor;
        self.fitted_algorithm = fitted_algorithm;
        self.leaderboard = Some(Leaderboard {
            metric: sup.sort_by,
            splits,
            entries: candidates.into_iter().map(|(entry, _)| entry).collect(),
            selected,
            settings,
        });
        Ok(())
    }

    fn training_splits(
        &self,
        shared: bool,
        explicit: Option<&[ValidationSplit]>,
        rows: usize,
    ) -> Result<Vec<ValidationSplit>, Failed> {
        let sup = self.settings.supervised();
        if !shared && (explicit.is_some() || !sup.preprocessing.is_empty()) {
            return Err(Failed::fit(
                "this algorithm must implement shared cross-validation to use custom splits or preprocessing",
            ));
        }
        if let Some(splits) = explicit {
            validate_splits(splits, rows)?;
            return Ok(splits.to_vec());
        }
        if sup.number_of_folds < 2 || sup.number_of_folds > rows {
            return Err(invalid(&format!(
                "number of folds must be between 2 and the number of training rows ({rows})"
            )));
        }
        if !shared {
            return Ok(Vec::new());
        }
        Ok(A::validation_splits(&self.y_train, sup).unwrap_or_else(|| {
            sup.get_kfolds()
                .split(&self.x_train_raw)
                .map(|(train, validation)| ValidationSplit { train, validation })
                .collect()
        }))
    }

    fn compare_on_shared_folds(
        &self,
        candidates: &mut [Candidate<A>],
        splits: &[ValidationSplit],
        label_metric: Option<LabelMetric<OutputArray>>,
    ) -> Result<(), Failed> {
        let sup = self.settings.supervised();
        let global_classes = A::class_labels(&self.y_train);
        if sup.sort_by == Metric::RocAuc && global_classes.len() != 2 {
            return Err(invalid("ROC AUC requires exactly two classes"));
        }
        for (index, split) in splits.iter().enumerate() {
            let fold = index + 1;
            let train_y = self.y_train.take(&split.train);
            let validation_y = self.y_train.take(&split.validation);
            let classes = A::class_labels(&train_y);
            if sup.sort_by.uses_probabilities() && classes.len() != global_classes.len() {
                return Err(invalid(&format!(
                    "split {fold} must include every class in training to score probabilities"
                )));
            }
            if sup.sort_by == Metric::RocAuc && A::class_labels(&validation_y).len() != 2 {
                return Err(invalid(&format!(
                    "split {fold} must include both classes in validation for ROC AUC; use fewer folds or supply explicit splits"
                )));
            }

            let mut preprocessor = Preprocessor::new();
            let train_x = preprocessor
                .fit_transform(self.x_train_raw.take(&split.train, 0), &sup.preprocessing)
                .map_err(|err| invalid(&format!("fold {fold} preprocessing fit: {err}")))?;
            let validation_x = preprocessor
                .preprocess(self.x_train_raw.take(&split.validation, 0))
                .map_err(|err| {
                    Failed::fit(&format!("fold {fold} validation preprocessing: {err}"))
                })?;
            for (entry, algorithm) in candidates
                .iter_mut()
                .filter(|(entry, _)| entry.status == CandidateStatus::Completed)
            {
                let algorithm = algorithm.as_ref().expect("unfitted candidate is available");
                let start = Instant::now();
                let fitted = algorithm.fit_for_cross_validation(&train_x, &train_y, &self.settings);
                entry.fit_time += start.elapsed();
                let result = fitted.and_then(|fitted| {
                    let score = |x: &InputArray, y: &OutputArray| {
                        if sup.sort_by == Metric::RSquared
                            && y.iterator(0).all(|label| label == y.get(0))
                        {
                            return Ok(None);
                        }
                        let score = label_metric.map_or_else(
                            || fitted.score_probabilities(x, y, &classes, sup.sort_by),
                            |metric| fitted.predict(x).map(|values| metric(y, &values)),
                        )?;
                        if !score.is_finite() {
                            return Err(Failed::fit("metric returned a non-finite score"));
                        }
                        Ok(Some(score))
                    };
                    Ok(FoldScore {
                        train: score(&train_x, &train_y)?,
                        validation: score(&validation_x, &validation_y)?,
                    })
                });
                match result {
                    Ok(score) => entry.folds.push(score),
                    Err(err) => {
                        entry.status = CandidateStatus::Failed(format!("fold {fold}: {err}"));
                    }
                }
            }
        }
        Ok(())
    }

    fn compare_custom_candidates(&self, candidates: &mut [Candidate<A>]) {
        for (entry, algorithm) in candidates {
            let unfitted = algorithm.take().expect("unfitted candidate is available");
            match unfitted.cross_validate_model(&self.x_train_raw, &self.y_train, &self.settings) {
                Ok(result) => {
                    entry.fit_time = result.duration;
                    entry.folds = result
                        .result
                        .train_score
                        .into_iter()
                        .zip(result.result.test_score)
                        .map(|(train, validation)| FoldScore {
                            train: train.is_finite().then_some(train),
                            validation: validation.is_finite().then_some(validation),
                        })
                        .collect();
                    if entry.folds.is_empty()
                        || !entry
                            .folds
                            .iter()
                            .all(|score| score.train.is_some() && score.validation.is_some())
                    {
                        entry.status = CandidateStatus::Failed(
                            "validation did not return finite scores".to_string(),
                        );
                    }
                    *algorithm = Some(result.algorithm);
                }
                Err(err) => entry.status = CandidateStatus::Failed(err.to_string()),
            }
        }
    }

    fn refit_candidate(
        &self,
        candidates: &mut [Candidate<A>],
        preprocessor: &mut Preprocessor<A::Input, InputArray>,
        shared: bool,
    ) -> Result<Option<A>, Failed> {
        let sup = self.settings.supervised();
        if !matches!(sup.final_model_approach, FinalAlgorithm::Best)
            || candidates
                .iter()
                .all(|(entry, _)| entry.status != CandidateStatus::Completed)
        {
            return Ok(None);
        }
        let x_train = if shared {
            Some(
                preprocessor
                    .fit_transform(self.x_train_raw.clone(), &sup.preprocessing)
                    .map_err(|err| invalid(&err.to_string()))?,
            )
        } else {
            None
        };
        for (entry, algorithm) in candidates
            .iter_mut()
            .filter(|(entry, _)| entry.status == CandidateStatus::Completed)
        {
            let candidate = algorithm.take().expect("completed candidate is available");
            let Some(x_train) = &x_train else {
                return Ok(Some(candidate));
            };
            let start = Instant::now();
            let fitted = candidate.fit_for_cross_validation(x_train, &self.y_train, &self.settings);
            entry.fit_time += start.elapsed();
            match fitted {
                Ok(fitted) => return Ok(Some(fitted)),
                Err(err) => entry.status = CandidateStatus::Failed(format!("final fit: {err}")),
            }
        }
        Ok(None)
    }

    pub(crate) fn into_validated_candidate(self) -> Result<(CrossValidationResult, A), Failed> {
        let fitted = self
            .fitted_algorithm
            .ok_or_else(|| Failed::fit("final estimator is unavailable"))?;
        let report = self
            .leaderboard
            .ok_or_else(|| Failed::fit("validation results are unavailable"))?;
        let result = CrossValidationResult {
            train_score: report.entries[0]
                .folds
                .iter()
                .map(|fold| fold.train.unwrap_or(f64::NAN))
                .collect(),
            test_score: report.entries[0]
                .folds
                .iter()
                .map(|fold| fold.validation.unwrap_or(f64::NAN))
                .collect(),
        };
        Ok((result, fitted))
    }

    /// Predict using the selected estimator and its fitted preprocessing.
    ///
    /// Pass raw features with the same column count and order used for training.
    /// The same input contract applies after loading a saved model.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::NotTrained`] if no final model is available, or
    /// [`ModelError::Inference`] if the column count differs or preprocessing or
    /// prediction fails.
    pub fn predict(&self, x: InputArray) -> ModelResult<OutputArray> {
        let algorithm = self.inference_algorithm()?;
        let x = self.prepare_inference(x)?;
        algorithm
            .predict(&x)
            .map_err(|err| ModelError::Inference(err.to_string()))
    }

    pub(super) fn prepare_inference(&self, x: InputArray) -> ModelResult<InputArray> {
        let actual = x.shape().1;
        let expected = self.input_columns;
        if actual != expected {
            return Err(ModelError::Inference(format!(
                "expected {expected} feature columns, received {actual}"
            )));
        }
        self.preprocessor.preprocess(x)
    }

    /// Save the selected estimator, fitted preprocessing, and input column count
    /// as a versioned JSON artifact.
    ///
    /// The artifact omits this model wrapper's separate training buffers and
    /// cross-validation leaderboard. It still stores all inference state owned
    /// by the winning estimator, which can include training-derived or original
    /// examples. KNN models retain training rows and targets, for example, and
    /// SVR models retain support vectors. Treat persisted artifacts as
    /// potentially sensitive. A model returned by [`Self::load`] can run
    /// inference and be saved again, but cannot be retrained. Writes use an
    /// atomic same-directory replacement. On Unix, new artifacts default to
    /// mode `0600` and overwrites retain the destination's existing mode.
    ///
    /// # Examples
    ///
    /// Save a trained regressor and use [`Self::load`] to restore its predictions.
    ///
    /// ```
    /// use std::{error::Error, path::Path};
    /// use automl::{DenseMatrix, RegressionAlgorithm, RegressionModel, RegressionSettings};
    ///
    /// fn train_and_reload(path: &Path) -> Result<(), Box<dyn Error>> {
    ///     type Regressor = RegressionModel<f64, f64, DenseMatrix<f64>, Vec<f64>>;
    ///     let features = DenseMatrix::from_2d_array(&[&[0.0], &[1.0], &[2.0], &[3.0]])?;
    ///     let targets = vec![1.0, 3.0, 5.0, 7.0];
    ///     let settings = RegressionSettings::default()
    ///         .with_number_of_folds(2)
    ///         .only(&RegressionAlgorithm::default_linear());
    ///     let mut model = Regressor::new(features, targets, settings);
    ///     model.train()?;
    ///
    ///     model.save(path)?;
    ///     let loaded = Regressor::load(path)?;
    ///     let input = DenseMatrix::from_2d_array(&[&[4.0]])?;
    ///     assert_eq!(loaded.predict(input.clone())?, model.predict(input)?);
    ///     Ok(())
    /// }
    /// # fn main() -> Result<(), Box<dyn Error>> {
    /// #     let directory = std::env::temp_dir().join(format!("automl-doctest-{}", std::process::id()));
    /// #     std::fs::create_dir(&directory)?;
    /// #     let path = directory.join("model.json");
    /// #     let result = train_and_reload(&path);
    /// #     let _ = std::fs::remove_file(&path);
    /// #     std::fs::remove_dir(&directory)?;
    /// #     result
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`PersistenceError::NotTrained`] when no final model is available,
    /// [`PersistenceError::UnsupportedAlgorithm`] when the winning algorithm does
    /// not expose serializable inference state, or a persistence error when the
    /// artifact cannot be encoded or written.
    pub fn save<P>(&self, path: P) -> PersistenceResult<()>
    where
        P: AsRef<Path>,
        A: Serialize,
        A::Output: Serialize,
        S: Serialize,
        Preprocessor<A::Input, InputArray>: Serialize,
    {
        let algorithm = self
            .inference_algorithm()
            .map_err(|_| PersistenceError::NotTrained)?;
        if let Some(reason) = algorithm.persistence_error() {
            return Err(PersistenceError::UnsupportedAlgorithm(reason));
        }

        let current;
        let settings = if let Some(settings) = &self.artifact_settings {
            settings
        } else {
            current = serde_json::to_value(&self.settings)
                .map_err(|err| PersistenceError::Encode(err.to_string()))?;
            &current
        };
        let artifact = ModelArtifactRef {
            header: ArtifactHeader::new(MODEL_FORMAT),
            input_columns: self.input_columns,
            settings,
            classes: &self.probability_classes,
            algorithm,
            preprocessor: &self.preprocessor,
        };
        let path = path.as_ref();
        write_atomic(path, &artifact)
    }

    /// Load a versioned JSON model artifact for inference.
    ///
    /// Use the same numeric and container types as the saved model. Pass raw
    /// features in training column order to [`Self::predict`]. A loaded model
    /// can be saved again with [`Self::save`], whose example shows the round trip.
    /// Construct a new model to train again. Only load files from a trusted source.
    ///
    /// # Errors
    ///
    /// Returns a persistence error when the file cannot be read or decoded,
    /// [`PersistenceError::InvalidFormat`] for incompatible metadata or fitted state,
    /// or [`PersistenceError::UnsupportedVersion`] for an incompatible artifact version.
    pub fn load<P>(path: P) -> PersistenceResult<Self>
    where
        P: AsRef<Path>,
        A: DeserializeOwned,
        A::Output: DeserializeOwned,
        S: DeserializeOwned,
        Preprocessor<A::Input, InputArray>: DeserializeOwned,
    {
        let encoded_value = read_artifact(path.as_ref(), MODEL_FORMAT)?;
        let algorithm_value = encoded_value.get("algorithm").ok_or_else(|| {
            PersistenceError::InvalidFormat("artifact is missing algorithm state".to_string())
        })?;
        let preprocessor_value = encoded_value.get("preprocessor").ok_or_else(|| {
            PersistenceError::InvalidFormat(
                "artifact is missing fitted preprocessing state".to_string(),
            )
        })?;
        A::validate_persisted(algorithm_value).map_err(PersistenceError::InvalidFormat)?;
        A::validate_probability_labels(algorithm_value, encoded_value.get("classes"))
            .map_err(PersistenceError::InvalidFormat)?;
        Preprocessor::<A::Input, InputArray>::validate_persisted(preprocessor_value)
            .map_err(PersistenceError::InvalidFormat)?;
        let artifact_settings = encoded_value.get("settings").cloned();
        let artifact: ModelArtifact<A, S, Preprocessor<A::Input, InputArray>, A::Output> =
            serde_json::from_value(encoded_value)
                .map_err(|err| PersistenceError::Decode(err.to_string()))?;
        let classes = artifact.classes.unwrap_or_default();
        if artifact.algorithm.supports_probabilities() && classes.is_empty() {
            return Err(PersistenceError::InvalidFormat(
                "invalid probability class order".to_string(),
            ));
        }
        let empty_features = InputArray::zeros(0, 0);
        Ok(Self {
            settings: artifact.settings,
            input_columns: artifact.input_columns,
            x_train_raw: empty_features,
            y_train: OutputArray::zeros(0),
            leaderboard: None,
            preprocessor: artifact.preprocessor,
            fitted_algorithm: Some(artifact.algorithm),
            probability_classes: classes,
            artifact_settings,
            has_training_data: false,
        })
    }

    pub(super) fn inference_algorithm(&self) -> ModelResult<&A> {
        self.fitted_algorithm.as_ref().ok_or(ModelError::NotTrained)
    }

    pub(super) fn probability_classes(&self) -> &[A::Output] {
        &self.probability_classes
    }
}

impl<A, S, InputArray, OutputArray> Display for SupervisedModel<A, S, InputArray, OutputArray>
where
    A: Algorithm<S, InputArray = InputArray, OutputArray = OutputArray>,
    S: SupervisedLearningSettings,
    InputArray: Clone
        + Array<A::Input, (usize, usize)>
        + Array2<A::Input>
        + EVDDecomposable<A::Input>
        + SVDDecomposable<A::Input>
        + CholeskyDecomposable<A::Input>
        + QRDecomposable<A::Input>,
    OutputArray: Clone + MutArrayView1<A::Output> + Array1<A::Output>,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let metric = self
            .leaderboard
            .as_ref()
            .map_or(self.settings.supervised().sort_by, |report| report.metric);
        let mut table = Table::new();
        table.load_preset(UTF8_FULL);
        table.apply_modifier(UTF8_SOLID_INNER_BORDERS);
        table.set_header(vec![
            Cell::new("Model").add_attribute(Attribute::Bold),
            Cell::new("Fit time").add_attribute(Attribute::Bold),
            Cell::new(format!("Training {metric}")).add_attribute(Attribute::Bold),
            Cell::new(format!("Testing {metric}")).add_attribute(Attribute::Bold),
            Cell::new("Status").add_attribute(Attribute::Bold),
        ]);

        for entry in self.leaderboard.iter().flat_map(|report| &report.entries) {
            let mut row = vec![
                entry.algorithm.clone(),
                format_duration(entry.fit_time).to_string(),
            ];
            for score in [entry.mean_training_score(), entry.mean_validation_score()] {
                row.push(score.map_or_else(String::new, |score| {
                    if (0.01..1000.0).contains(&score.abs()) {
                        format!("{score:.2}")
                    } else {
                        format!("{score:.3e}")
                    }
                }));
            }
            row.push(match &entry.status {
                CandidateStatus::Failed(reason) => format!("Failed: {reason}"),
                CandidateStatus::Skipped(reason) => format!("Skipped: {reason}"),
                CandidateStatus::Completed if entry.mean_validation_score().is_none() => {
                    "Score unavailable".to_string()
                }
                CandidateStatus::Completed => String::new(),
            });
            table.add_row(row);
        }

        write!(f, "{table}")
    }
}

#[cfg(test)]
mod tests {
    use crate::settings::{
        ColumnSelector, ImputeParams, ImputeStrategy, Metric, PreprocessingStep,
    };
    use crate::{DenseMatrix, RegressionAlgorithm, RegressionModel, RegressionSettings};

    #[test]
    fn validation_rows_do_not_influence_the_imputer() {
        let features =
            DenseMatrix::from_2d_array(&[&[f64::NAN], &[0.0], &[2.0], &[10.0], &[12.0], &[14.0]])
                .unwrap();
        let targets = vec![0.0_f64, 0.0, 2.0, 10.0, 12.0, 14.0];
        let settings = RegressionSettings::default()
            .with_number_of_folds(2)
            .sorted_by(Metric::MeanAbsoluteError)
            .only(&RegressionAlgorithm::default_linear())
            .add_step(PreprocessingStep::Impute(ImputeParams {
                selector: ColumnSelector::All,
                strategy: ImputeStrategy::Mean,
            }));
        let mut model = RegressionModel::new(features, targets, settings);
        model.train().unwrap();

        // The two training-fold means are 1 and 12. Imputing the held-out
        // NaN with 12 gives one error of 12 across three validation rows.
        let mut scores: Vec<_> = model.leaderboard().unwrap().entries[0]
            .folds
            .iter()
            .filter_map(|fold| fold.validation)
            .collect();
        scores.sort_by(f64::total_cmp);
        assert_eq!(scores.len(), 2);
        assert!((scores[0] - 1.0 / 3.0).abs() < 1e-10);
        assert!((scores[1] - 4.0).abs() < 1e-10);

        // Refitting on all rows imputes at the full feature mean. The
        // linear model's prediction there is the full target mean.
        let missing = DenseMatrix::from_2d_array(&[&[f64::NAN]]).unwrap();
        let prediction = model.predict(missing).unwrap()[0];
        assert!((prediction - 38.0 / 6.0).abs() < 1e-10);
    }

    #[test]
    fn candidates_use_the_same_shuffled_folds() {
        let features =
            DenseMatrix::from_2d_array(&[&[0.0], &[1.0], &[2.0], &[3.0], &[4.0], &[5.0]]).unwrap();
        let targets = vec![0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
        let settings = RegressionSettings::default()
            .with_number_of_folds(2)
            .shuffle_data(true)
            .sorted_by(Metric::MeanAbsoluteError);
        let metric = settings.get_metric().unwrap();
        let model = RegressionModel::new(features, targets, settings);
        let linear_candidate = || {
            (
                super::LeaderboardEntry {
                    algorithm: "Linear Regressor".to_string(),
                    parameters: None,
                    fit_time: super::Duration::ZERO,
                    folds: Vec::new(),
                    status: super::CandidateStatus::Completed,
                },
                Some(RegressionAlgorithm::default_linear()),
            )
        };
        let mut candidates = [linear_candidate(), linear_candidate()];
        let splits = model.training_splits(true, None, 6).unwrap();
        model
            .compare_on_shared_folds(&mut candidates, &splits, Some(metric))
            .unwrap();
        assert_eq!(candidates[0].0.folds, candidates[1].0.folds);
        assert_eq!(candidates[0].0.folds.len(), 2);
    }
}
