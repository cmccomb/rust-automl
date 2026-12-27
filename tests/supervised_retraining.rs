use automl::model::Algorithm;
use automl::settings::{LassoParameters, Metric, PreprocessingStep, StandardizeParams};
use automl::{
    ClassificationAlgorithm, ClassificationModel, ClassificationSettings, DenseMatrix, ModelError,
    RegressionAlgorithm, RegressionModel, RegressionSettings,
};
use smartcore::error::FailedError;

type Regressor = RegressionModel<f64, f64, DenseMatrix<f64>, Vec<f64>>;
type Settings = RegressionSettings<f64, f64, DenseMatrix<f64>, Vec<f64>>;

fn data() -> (DenseMatrix<f64>, Vec<f64>) {
    let rows: Vec<Vec<f64>> = (0..24).map(|i| vec![f64::from(i)]).collect();
    let targets = (0..24).map(|i| 2.0 * f64::from(i) + 1.0).collect();
    (DenseMatrix::from_2d_vec(&rows).unwrap(), targets)
}

fn query() -> DenseMatrix<f64> {
    DenseMatrix::from_2d_array(&[&[100.0]]).unwrap()
}

fn linear_settings() -> Settings {
    Settings::default().only(&RegressionAlgorithm::default_linear())
}

fn trained_linear() -> Regressor {
    let (x, y) = data();
    let mut model = Regressor::new(x, y, linear_settings());
    model.train().unwrap();
    model
}

#[test]
fn repeated_training_replaces_regression_leaderboard() {
    let mut model = trained_linear();
    model.train().unwrap();
    assert_eq!(format!("{model}").matches("Linear Regressor").count(), 1);
}

#[test]
fn retraining_uses_only_newly_selected_algorithm() {
    let mut model = trained_linear();
    model.settings = Settings::default().only(&RegressionAlgorithm::default_decision_tree());
    model.train().unwrap();

    let (x, y) = data();
    let mut fresh = Regressor::new(
        x,
        y,
        Settings::default().only(&RegressionAlgorithm::default_decision_tree()),
    );
    fresh.train().unwrap();

    assert_eq!(
        model.predict(query()).unwrap(),
        fresh.predict(query()).unwrap()
    );
    let table = format!("{model}");
    assert!(!table.contains("Linear Regressor"));
    assert_eq!(table.matches("Decision Tree Regressor").count(), 1);
}

#[test]
fn retraining_replaces_preprocessing_and_metric_together() {
    let mut model = trained_linear();
    model.settings = linear_settings()
        .add_step(PreprocessingStep::Standardize(StandardizeParams::default()))
        .sorted_by(Metric::MeanAbsoluteError);
    model.train().unwrap();

    assert!((model.predict(query()).unwrap()[0] - 201.0).abs() < 1e-8);
    let table = format!("{model}");
    assert_eq!(table.matches("Linear Regressor").count(), 1);
    assert!(table.contains("Testing MAE"));
    assert!(!table.contains("Testing R^2"));

    model.settings = linear_settings();
    model.train().unwrap();
    assert!((model.predict(query()).unwrap()[0] - 201.0).abs() < 1e-8);
    assert_eq!(format!("{model}").matches("Linear Regressor").count(), 1);
}

#[test]
fn preprocessing_failure_preserves_previous_model() {
    let mut model = trained_linear();
    let before_prediction = model.predict(query()).unwrap();
    let before_table = format!("{model}");
    model.settings = linear_settings()
        .add_step(PreprocessingStep::Standardize(StandardizeParams::default()))
        .add_step(PreprocessingStep::ReplaceWithPCA {
            number_of_components: 2,
        });

    assert!(model.train().is_err());
    assert_eq!(model.predict(query()).unwrap(), before_prediction);
    assert_eq!(format!("{model}"), before_table);
}

#[test]
fn failed_candidate_leaves_successful_candidates_available() {
    let mut model = trained_linear();
    model.settings = Settings::default()
        .with_lasso_settings(LassoParameters::default().with_alpha(-1.0))
        .add_step(PreprocessingStep::Standardize(StandardizeParams::default()))
        .sorted_by(Metric::MeanAbsoluteError);
    model.train().unwrap();
    let report = model.leaderboard().unwrap();
    assert_eq!(report.metric, Metric::MeanAbsoluteError);
    let selected = report.selected.unwrap();
    assert_eq!(
        report.entries[selected].status,
        automl::CandidateStatus::Completed
    );
    let lasso = report
        .entries
        .iter()
        .find(|entry| entry.algorithm.eq_ignore_ascii_case("lasso regressor"))
        .unwrap();
    assert!(matches!(lasso.status, automl::CandidateStatus::Failed(_)));
    assert!(model.predict(query()).is_ok());
}

#[test]
fn failed_retraining_with_only_failed_candidate_preserves_previous_run() {
    let mut model = trained_linear();
    let before_prediction = model.predict(query()).unwrap();
    let before_report = model.leaderboard().unwrap().clone();
    model.settings = Settings::default()
        .with_lasso_settings(LassoParameters::default().with_alpha(-1.0))
        .only(&RegressionAlgorithm::default_lasso());
    assert!(model.train().is_err());
    assert_eq!(model.predict(query()).unwrap(), before_prediction);
    assert_eq!(model.leaderboard(), Some(&before_report));
}

#[test]
fn failed_initial_training_does_not_expose_partial_models() {
    let (x, y) = data();
    let settings = Settings::default()
        .with_lasso_settings(LassoParameters::default().with_alpha(-1.0))
        .only(&RegressionAlgorithm::default_lasso());
    let mut model = Regressor::new(x, y, settings);
    assert!(model.train().is_err());
    assert_eq!(model.predict(query()).unwrap_err(), ModelError::NotTrained);
    assert!(model.leaderboard().is_none());
}

#[test]
fn repeated_training_replaces_classification_leaderboard() {
    let (x, _) = data();
    let y: Vec<u32> = (0..24).map(|i| u32::from(i >= 12)).collect();
    let mut model: ClassificationModel<f64, u32, DenseMatrix<f64>, Vec<u32>> =
        ClassificationModel::new(x, y, ClassificationSettings::default());
    model.train().unwrap();
    model.train().unwrap();

    let table = format!("{model}");
    assert_eq!(table.matches("Decision Tree Classifier").count(), 1);
    assert_eq!(table.matches("KNN Classifier").count(), 1);
}

#[test]
fn empty_algorithm_selection_returns_error_and_preserves_model() {
    let mut model = trained_linear();
    let before_table = format!("{model}");
    let before_prediction = model.predict(query()).unwrap();
    model.settings = linear_settings().skip(RegressionAlgorithm::default_linear());

    let err = model.train().unwrap_err();
    assert_eq!(err.error(), FailedError::ParametersError);
    assert!(err.to_string().contains("no algorithms"));
    assert_eq!(format!("{model}"), before_table);
    assert_eq!(model.predict(query()).unwrap(), before_prediction);
}

#[test]
fn invalid_fold_counts_return_errors_without_damaging_model() {
    let mut model = trained_linear();
    let before_table = format!("{model}");
    let before_prediction = model.predict(query()).unwrap();

    for folds in [0, 1, 25] {
        model.settings = linear_settings().with_number_of_folds(folds);
        let err = model.train().unwrap_err();
        assert_eq!(err.error(), FailedError::ParametersError);
        assert!(err.to_string().contains("folds"));
        assert_eq!(format!("{model}"), before_table);
        assert_eq!(model.predict(query()).unwrap(), before_prediction);
    }
}

#[test]
fn supplied_splits_are_shared_and_invalid_splits_preserve_the_report() {
    use automl::ValidationSplit;
    let mut model = trained_linear();
    let splits = [
        ValidationSplit {
            train: vec![0, 1, 2],
            validation: vec![3, 4],
        },
        ValidationSplit {
            train: vec![0, 1, 2, 3, 4],
            validation: vec![5],
        },
    ];
    model.settings = linear_settings()
        .with_number_of_folds(0)
        .sorted_by(Metric::MeanAbsoluteError);
    model.train_with_splits(&splits).unwrap();
    let report = model.leaderboard().unwrap().clone();
    assert_eq!(report.splits, splits);
    assert_eq!(report.entries[0].folds.len(), 2);
    assert_eq!(report.selected, Some(0));
    assert!(report.entries[0].parameters.is_some());

    for invalid in [
        ValidationSplit {
            train: vec![],
            validation: vec![0],
        },
        ValidationSplit {
            train: vec![0, 0],
            validation: vec![1],
        },
        ValidationSplit {
            train: vec![0, 1],
            validation: vec![1],
        },
        ValidationSplit {
            train: vec![0, 1],
            validation: vec![usize::MAX],
        },
    ] {
        let error = model.train_with_splits(&[invalid]).unwrap_err();
        assert_eq!(error.error(), FailedError::ParametersError);
        assert_eq!(model.leaderboard(), Some(&report));
    }
}

#[test]
fn stratified_classification_splits_are_seeded_and_balanced() {
    let rows: Vec<_> = (0_u32..24).map(|row| vec![f64::from(row)]).collect();
    let labels: Vec<_> = (0_u32..24)
        .map(|row| if row < 20 { 5 } else { 97 })
        .collect();
    let x = DenseMatrix::from_2d_vec(&rows).unwrap();
    let settings = ClassificationSettings::default()
        .with_number_of_folds(4)
        .with_validation_seed(17)
        .sorted_by(Metric::RocAuc);
    let mut model = ClassificationModel::new(x, labels.clone(), settings);
    let train = |model: &mut ClassificationModel<f64, u32, DenseMatrix<f64>, Vec<u32>>| {
        model
            .train_with_algorithm(ClassificationAlgorithm::default_decision_tree_classifier())
            .unwrap();
        model.leaderboard().unwrap().splits.clone()
    };
    let first = train(&mut model);
    assert_eq!(first, train(&mut model));
    for split in &first {
        assert_eq!(split.validation.len(), 6);
        assert_eq!(
            split
                .validation
                .iter()
                .filter(|&&row| labels[row] == 97)
                .count(),
            1
        );
    }
    model.settings = model.settings.clone().with_validation_seed(19);
    assert_ne!(first, train(&mut model));
}

#[test]
fn probability_comparison_skips_candidates_without_probabilities() {
    use automl::{CandidateStatus, ValidationSplit};
    let rows: Vec<_> = (0_u32..24).map(|row| vec![f64::from(row)]).collect();
    let labels: Vec<_> = (0_u32..24)
        .map(|row| if row < 12 { 4_u32 } else { 9 })
        .collect();
    let x = DenseMatrix::from_2d_vec(&rows).unwrap();
    let settings = ClassificationSettings::default()
        .with_number_of_folds(3)
        .sorted_by(Metric::LogLoss);
    let mut model = ClassificationModel::new(x.clone(), labels, settings);
    model.train().unwrap();
    let report = model.leaderboard().unwrap().clone();
    assert!(report.entries.iter().any(|entry| {
        entry.algorithm == "Logistic Regression"
            && matches!(entry.status, CandidateStatus::Skipped(_))
    }));
    let scores: Vec<_> = report
        .entries
        .iter()
        .filter_map(automl::LeaderboardEntry::mean_validation_score)
        .collect();
    assert!(scores.len() >= 2);
    assert!(scores.windows(2).all(|pair| pair[0] <= pair[1]));
    assert_eq!(model.predict_proba(x).unwrap().classes, [4, 9]);

    model.settings = model.settings.clone().sorted_by(Metric::RocAuc);
    let bad = ValidationSplit {
        train: vec![0, 1, 12, 13],
        validation: vec![2, 3],
    };
    let err = model
        .train_with_algorithm_and_splits(
            ClassificationAlgorithm::default_decision_tree_classifier(),
            &[bad],
        )
        .unwrap_err();
    assert!(err.to_string().contains("both classes in validation"));
    assert_eq!(model.leaderboard(), Some(&report));
}

#[test]
fn disabled_final_fit_still_exposes_validation_scores() {
    use automl::settings::FinalAlgorithm;
    let mut model = trained_linear();
    model.settings = linear_settings().with_final_model(FinalAlgorithm::None);
    model.train().unwrap();
    let report = model.leaderboard().unwrap();
    assert!(report.entries[0].mean_validation_score().is_some());
    assert_eq!(report.selected, None);
    assert_eq!(model.predict(query()), Err(ModelError::NotTrained));
}

#[test]
fn classifier_cv_rejects_preprocessing_and_refits_on_untransformed_features() {
    let x = DenseMatrix::from_2d_array(&[&[100.0], &[101.0], &[110.0], &[111.0]]).unwrap();
    let y = vec![2_u32, 2, 7, 7];
    let settings = ClassificationSettings::default().with_number_of_folds(2);
    let with_pipeline = settings
        .clone()
        .add_step(PreprocessingStep::Standardize(StandardizeParams::default()));
    let error = ClassificationAlgorithm::default_decision_tree_classifier()
        .cv(&x, &y, &with_pipeline)
        .err()
        .expect("standalone classifier CV must reject preprocessing");
    assert_eq!(error.error(), FailedError::ParametersError);
    assert!(error.to_string().contains("train_with_algorithm"));

    let (scores, fitted) = ClassificationAlgorithm::default_decision_tree_classifier()
        .cv(&x, &y, &settings)
        .unwrap();
    assert_eq!(scores.test_score, vec![1.0, 1.0]);
    assert_eq!(fitted.predict(&x).unwrap(), y);
}

#[test]
fn regressor_cv_rejects_preprocessing_and_refits_on_untransformed_features() {
    let (x, y) = data();
    let with_pipeline =
        linear_settings().add_step(PreprocessingStep::Standardize(StandardizeParams::default()));
    let error = RegressionAlgorithm::default_linear()
        .cv(&x, &y, &with_pipeline)
        .err()
        .expect("standalone regressor CV must reject preprocessing");
    assert_eq!(error.error(), FailedError::ParametersError);
    assert!(error.to_string().contains("train_with_algorithm"));

    let (scores, fitted) = RegressionAlgorithm::default_linear()
        .cv(&x, &y, &linear_settings())
        .unwrap();
    assert!(scores.mean_test_score() > 0.99);
    assert!((fitted.predict(&query()).unwrap()[0] - 201.0).abs() < 1e-8);
}
