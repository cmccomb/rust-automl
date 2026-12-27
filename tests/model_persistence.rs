#[path = "fixtures/clustering_data.rs"]
mod clustering_data;
#[path = "fixtures/regression_data.rs"]
mod regression_data;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use automl::algorithms::RegressionAlgorithm;
use automl::settings::{
    BernoulliNBParameters, CategoricalNBParameters, ClusteringAlgorithmName, ClusteringSettings,
    ColumnSelector, ExtraTreesClassifierParameters, ImputeParams, ImputeStrategy, KNNParameters,
    Kernel, MultinomialNBParameters, PreprocessingPipeline, PreprocessingStep,
    RandomForestClassifierParameters, RegressionSettings, SVCParameters, SVRParameters,
    ScaleParams, ScaleStrategy, StandardizeParams,
};
use automl::{
    ClassificationAlgorithm, ClassificationModel, ClassificationSettings, ClusteringModel,
    DenseMatrix, ModelError, PersistenceError, RegressionModel,
};
use regression_data::regression_testing_data;

type Algorithm = RegressionAlgorithm<f64, f64, DenseMatrix<f64>, Vec<f64>>;
type Model = RegressionModel<f64, f64, DenseMatrix<f64>, Vec<f64>>;
type Settings = RegressionSettings<f64, f64, DenseMatrix<f64>, Vec<f64>>;
type Classifier = ClassificationModel<f64, u32, DenseMatrix<f64>, Vec<u32>>;
type ClassifierAlgorithm = ClassificationAlgorithm<f64, u32, DenseMatrix<f64>, Vec<u32>>;

const MODEL_SNAPSHOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/model_snapshot.json"
);
static NEXT_TEMP_FILE: AtomicU64 = AtomicU64::new(0);

struct TempModelFile(PathBuf);

impl TempModelFile {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("automl-{label}-{}-{id}.json", std::process::id())))
    }
}

impl Drop for TempModelFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn read_model_snapshot() -> serde_json::Value {
    serde_json::from_slice(&fs::read(MODEL_SNAPSHOT).unwrap()).unwrap()
}

fn inference_rows() -> DenseMatrix<f64> {
    DenseMatrix::from_2d_array(&[
        &[234.289, 235.6, 159.0, 107.608, 1947.0, 60.323],
        &[259.426, 232.5, 145.6, 108.632, 1948.0, 61.122],
    ])
    .unwrap()
}

fn assert_predictions_match(expected: &[f64], actual: &[f64]) {
    assert_eq!(expected.len(), actual.len());
    for (expected, actual) in expected.iter().zip(actual) {
        assert!(
            (expected - actual).abs() <= 1e-10,
            "expected {expected}, got {actual}"
        );
    }
}

fn json_contains_number(value: &serde_json::Value, expected: f64) -> bool {
    match value {
        serde_json::Value::Number(number) => number
            .as_f64()
            .is_some_and(|actual| (actual - expected).abs() <= f64::EPSILON),
        serde_json::Value::Array(values) => values
            .iter()
            .any(|value| json_contains_number(value, expected)),
        serde_json::Value::Object(entries) => entries
            .values()
            .any(|value| json_contains_number(value, expected)),
        _ => false,
    }
}

fn assert_algorithm_round_trip(name: &str, algorithm: &Algorithm) {
    let (features, targets) = regression_testing_data();
    let settings = Settings::default().with_number_of_folds(4).only(algorithm);
    let mut model = Model::new(features, targets, settings);
    model.train().unwrap();

    let expected = model.predict(inference_rows()).unwrap();
    let artifact = TempModelFile::new(name);
    model.save(&artifact.0).unwrap();
    let loaded = Model::load(&artifact.0).unwrap();
    let actual = loaded.predict(inference_rows()).unwrap();
    assert_predictions_match(&expected, &actual);
    let resaved = TempModelFile::new("resaved-family");
    loaded.save(&resaved.0).unwrap();
    let reloaded = Model::load(&resaved.0).unwrap();
    assert_predictions_match(&expected, &reloaded.predict(inference_rows()).unwrap());
    assert_invalid_fitted_state_rejected(name, &artifact.0);
}

fn small_data() -> (DenseMatrix<f64>, Vec<f64>) {
    let rows: Vec<Vec<f64>> = (0..24)
        .map(|i| {
            let x = f64::from(i) / 24.0;
            vec![x, x * x + 0.1, f64::from(i % 3)]
        })
        .collect();
    let targets = rows.iter().map(|r| 2.0 * r[0] - r[1] + r[2]).collect();
    (DenseMatrix::from_2d_vec(&rows).unwrap(), targets)
}

fn round_trip_settings(settings: Settings) {
    let (features, targets) = small_data();
    let mut model = Model::new(features.clone(), targets, settings.with_number_of_folds(3));
    model.train().unwrap();
    let expected = model.predict(features.clone()).unwrap();
    let artifact = TempModelFile::new("configured-roundtrip");
    model.save(&artifact.0).unwrap();
    let loaded = Model::load(&artifact.0).unwrap();
    assert_predictions_match(&expected, &loaded.predict(features.clone()).unwrap());
    loaded.save(&artifact.0).unwrap();
    assert_predictions_match(
        &expected,
        &Model::load(&artifact.0).unwrap().predict(features).unwrap(),
    );
}

#[test]
fn trained_and_loaded_models_validate_raw_input_columns() {
    let (features, targets) = small_data();
    let settings = Settings::default()
        .with_number_of_folds(3)
        .only(&Algorithm::default_decision_tree())
        .add_step(PreprocessingStep::AddInteractions);
    let mut model = Model::new(features.clone(), targets, settings);
    model.train().unwrap();
    let artifact = TempModelFile::new("input-columns");
    model.save(&artifact.0).unwrap();
    let loaded = Model::load(&artifact.0).unwrap();

    let expected = model.predict(features.clone()).unwrap();
    assert_predictions_match(&expected, &loaded.predict(features).unwrap());
    for row in [&[0.5, 0.25][..], &[0.5, 0.25, 1.0, 0.125][..]] {
        let input = DenseMatrix::from_2d_array(&[row]).unwrap();
        let error = ModelError::Inference(format!(
            "expected 3 feature columns, received {}",
            row.len()
        ));
        assert_eq!(model.predict(input.clone()), Err(error.clone()));
        assert_eq!(loaded.predict(input), Err(error));
    }
}

#[test]
fn current_snapshot_preserves_predictions_and_wire_format() {
    let model = Model::load(MODEL_SNAPSHOT).unwrap();
    let input = DenseMatrix::from_2d_array(&[&[4.0, 2.0], &[2.0, 1.0]]).unwrap();
    assert_predictions_match(&[3.0, 2.0], &model.predict(input).unwrap());

    let artifact = TempModelFile::new("current-snapshot");
    model.save(&artifact.0).unwrap();
    let mut expected = read_model_snapshot();
    expected["crate_version"] = serde_json::json!(env!("CARGO_PKG_VERSION"));
    let saved: serde_json::Value = serde_json::from_slice(&fs::read(&artifact.0).unwrap()).unwrap();
    assert_eq!(saved, expected);
}

#[test]
fn every_svr_kernel_round_trips() {
    for kernel in [
        Kernel::Linear,
        Kernel::RBF(0.25),
        Kernel::Polynomial(2.0, 0.25, 1.0),
        Kernel::Sigmoid(0.1, 0.0),
    ] {
        round_trip_settings(
            Settings::default()
                .with_svr_settings(SVRParameters::default().with_kernel(kernel))
                .only(&Algorithm::default_support_vector_regressor()),
        );
    }
}

#[test]
fn knn_distances_and_search_algorithms_round_trip() {
    use automl::settings::KNNAlgorithmName;
    use automl::utils::distance::Distance;
    for distance in [
        Distance::Euclidean,
        Distance::Manhattan,
        Distance::Minkowski(3),
        Distance::Hamming,
    ] {
        for search in [KNNAlgorithmName::LinearSearch, KNNAlgorithmName::CoverTree] {
            round_trip_settings(
                Settings::default()
                    .with_knn_regressor_settings(
                        KNNParameters::default()
                            .with_distance(distance)
                            .with_algorithm(search),
                    )
                    .only(&Algorithm::default_knn_regressor()),
            );
        }
    }
}

#[test]
fn preprocessing_variants_round_trip() {
    use automl::settings::{
        CategoricalEncoderParams, CategoricalEncoding, ColumnFilterParams, PowerTransform,
        PowerTransformParams,
    };
    for step in [
        PreprocessingStep::AddInteractions,
        PreprocessingStep::AddPolynomial { order: 2 },
        PreprocessingStep::ReplaceWithPCA {
            number_of_components: 2,
        },
        PreprocessingStep::ReplaceWithSVD {
            number_of_components: 2,
        },
        PreprocessingStep::Standardize(StandardizeParams::default()),
        PreprocessingStep::Scale(ScaleParams::default()),
        PreprocessingStep::Impute(ImputeParams::default()),
        PreprocessingStep::EncodeCategorical(CategoricalEncoderParams::default()),
        PreprocessingStep::EncodeCategorical(CategoricalEncoderParams {
            encoding: CategoricalEncoding::one_hot(false),
            selector: ColumnSelector::Include(vec![2]),
        }),
        PreprocessingStep::PowerTransform(PowerTransformParams {
            selector: ColumnSelector::All,
            transform: PowerTransform::Log { offset: 1.0 },
        }),
        PreprocessingStep::FilterColumns(ColumnFilterParams::default()),
    ] {
        round_trip_settings(
            Settings::default()
                .with_preprocessing(PreprocessingPipeline::new().add_step(step))
                .only(&Algorithm::default_ridge()),
        );
    }
}

#[test]
fn f32_models_round_trip() {
    type SmallModel = RegressionModel<f32, f32, DenseMatrix<f32>, Vec<f32>>;
    type SmallAlgorithm = RegressionAlgorithm<f32, f32, DenseMatrix<f32>, Vec<f32>>;
    let rows: Vec<Vec<f32>> = (0_u16..16)
        .map(|i| vec![f32::from(i) / 16.0, f32::from(i % 3)])
        .collect();
    let targets: Vec<f32> = rows.iter().map(|r| r[0] + 2.0 * r[1]).collect();
    let features = DenseMatrix::from_2d_vec(&rows).unwrap();
    for algorithm in [
        SmallAlgorithm::default_ridge(),
        SmallAlgorithm::default_support_vector_regressor(),
    ] {
        let settings = RegressionSettings::default()
            .with_number_of_folds(3)
            .only(&algorithm);
        let mut model = SmallModel::new(features.clone(), targets.clone(), settings);
        model.train().unwrap();
        let expected = model.predict(features.clone()).unwrap();
        let artifact = TempModelFile::new("float32");
        model.save(&artifact.0).unwrap();
        let actual = SmallModel::load(&artifact.0)
            .unwrap()
            .predict(features.clone())
            .unwrap();
        for (a, b) in expected.iter().zip(actual) {
            assert!((*a - b).abs() < 1e-5);
        }
    }
}

#[test]
fn saving_after_failed_retraining_preserves_last_predictions() {
    let (features, targets) = small_data();
    let mut model = Model::new(
        features.clone(),
        targets,
        Settings::default()
            .with_number_of_folds(3)
            .only(&Algorithm::default_ridge()),
    );
    model.train().unwrap();
    let expected = model.predict(features.clone()).unwrap();
    model.settings = Settings::default()
        .with_number_of_folds(1)
        .only(&Algorithm::default_linear());
    assert!(model.train().is_err());
    let artifact = TempModelFile::new("failed-retrain");
    model.save(&artifact.0).unwrap();
    let mut loaded = Model::load(&artifact.0).unwrap();
    assert_predictions_match(&expected, &loaded.predict(features.clone()).unwrap());
    assert!(loaded.train().is_err());
    loaded.save(&artifact.0).unwrap();
    assert_predictions_match(
        &expected,
        &Model::load(&artifact.0).unwrap().predict(features).unwrap(),
    );
}

#[test]
fn constant_svr_without_support_vectors_round_trips() {
    let (features, _) = small_data();
    let settings = Settings::default()
        .with_number_of_folds(3)
        .with_svr_settings(SVRParameters::default().with_eps(100.0))
        .only(&Algorithm::default_support_vector_regressor());
    let mut model = Model::new(features.clone(), vec![3.0; 24], settings);
    model.train().unwrap();
    let expected = model.predict(features.clone()).unwrap();
    let artifact = TempModelFile::new("constant-svr");
    model.save(&artifact.0).unwrap();
    let loaded = Model::load(&artifact.0).unwrap();
    assert_predictions_match(&expected, &loaded.predict(features).unwrap());
    assert!(
        loaded
            .predict(DenseMatrix::from_2d_array(&[&[1.0]]).unwrap())
            .is_err()
    );
}

fn assert_invalid_fitted_state_rejected(name: &str, artifact: &Path) {
    let mut encoded: serde_json::Value =
        serde_json::from_slice(&fs::read(artifact).unwrap()).unwrap();
    let algorithm = encoded["algorithm"]["algorithm"].as_str().unwrap();
    match algorithm {
        "linear" | "ridge" | "lasso" | "elastic_net" => {
            encoded["algorithm"]["model"]["coefficients"] = serde_json::Value::Null;
        }
        "decision_tree_regressor" => {
            encoded["algorithm"]["model"]["tree_regressor"] = serde_json::Value::Null;
        }
        "random_forest_regressor" | "extra_trees_regressor" => {
            encoded["algorithm"]["model"]["forest_regressor"] = serde_json::Value::Null;
        }
        "k_n_n_regressor" => {
            encoded["algorithm"]["model"]["y"] = serde_json::Value::Null;
        }
        "support_vector_regressor" => {
            encoded["algorithm"]["model"] = serde_json::Value::Null;
        }
        "x_g_boost_regressor" => {
            encoded["algorithm"]["model"]["regressors"] = serde_json::Value::Null;
        }
        other => panic!("unexpected persisted algorithm {other}"),
    }
    fs::write(artifact, serde_json::to_vec_pretty(&encoded).unwrap()).unwrap();

    let error = Model::load(artifact)
        .err()
        .expect("invalid fitted state should be rejected during load");
    assert!(
        matches!(error, PersistenceError::InvalidFormat(_)),
        "unexpected error for {name}: {error}"
    );
}

#[test]
fn supported_regressors_round_trip_through_files() {
    for (name, algorithm) in [
        ("linear", Algorithm::default_linear()),
        ("ridge", Algorithm::default_ridge()),
        ("lasso", Algorithm::default_lasso()),
        ("elastic-net", Algorithm::default_elastic_net()),
        ("random-forest", Algorithm::default_random_forest()),
        ("extra-trees", Algorithm::default_extra_trees_regressor()),
        ("decision-tree", Algorithm::default_decision_tree()),
        ("knn", Algorithm::default_knn_regressor()),
        ("svr", Algorithm::default_support_vector_regressor()),
        ("xgboost", Algorithm::default_xgboost_regressor()),
    ] {
        assert_algorithm_round_trip(name, &algorithm);
    }
}

#[test]
fn interceptless_lasso_round_trips() {
    use automl::settings::LassoParameters;
    round_trip_settings(
        Settings::default()
            .with_lasso_settings(LassoParameters::default().with_fit_intercept(false))
            .only(&Algorithm::default_lasso()),
    );
}

#[test]
fn save_atomically_replaces_an_existing_artifact() {
    let (features, targets) = regression_testing_data();
    let settings = Settings::default()
        .with_number_of_folds(4)
        .only(&Algorithm::default_ridge());
    let mut first = Model::new(features.clone(), targets.clone(), settings);
    first.train().unwrap();

    let artifact = TempModelFile::new("atomic-overwrite");
    first.save(&artifact.0).unwrap();
    let first_bytes = fs::read(&artifact.0).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        assert_eq!(
            fs::metadata(&artifact.0).unwrap().permissions().mode() & 0o777,
            0o600
        );
        fs::set_permissions(&artifact.0, fs::Permissions::from_mode(0o640)).unwrap();
    }

    let shifted_targets = targets.into_iter().map(|target| target + 500.0).collect();
    let settings = Settings::default()
        .with_number_of_folds(4)
        .only(&Algorithm::default_ridge());
    let mut replacement = Model::new(features, shifted_targets, settings);
    replacement.train().unwrap();
    let expected = replacement.predict(inference_rows()).unwrap();
    replacement.save(&artifact.0).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        assert_eq!(
            fs::metadata(&artifact.0).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }

    assert_ne!(fs::read(&artifact.0).unwrap(), first_bytes);
    let loaded = Model::load(&artifact.0).unwrap();
    assert_predictions_match(&expected, &loaded.predict(inference_rows()).unwrap());
}

#[test]
fn knn_artifact_retains_training_examples_needed_for_inference() {
    const DISTINCTIVE_FEATURE: f64 = 91_234.567_89;
    const DISTINCTIVE_TARGET: f64 = -76_543.210_98;

    let features = DenseMatrix::from_2d_array(&[
        &[DISTINCTIVE_FEATURE, 1.0],
        &[2.0, 2.0],
        &[3.0, 3.0],
        &[4.0, 4.0],
    ])
    .unwrap();
    let targets = vec![DISTINCTIVE_TARGET, 20.0, 30.0, 40.0];
    let settings = Settings::default()
        .with_number_of_folds(2)
        .with_knn_regressor_settings(KNNParameters::default().with_k(1))
        .only(&Algorithm::default_knn_regressor());
    let mut model = Model::new(features, targets, settings);
    model.train().unwrap();

    let inference =
        DenseMatrix::from_2d_array(&[&[DISTINCTIVE_FEATURE, 1.0], &[3.0, 3.0]]).unwrap();
    let expected = model.predict(inference.clone()).unwrap();
    let artifact = TempModelFile::new("knn-sensitive-state");
    model.save(&artifact.0).unwrap();

    let encoded: serde_json::Value =
        serde_json::from_slice(&fs::read(&artifact.0).unwrap()).unwrap();
    assert!(
        json_contains_number(&encoded["algorithm"], DISTINCTIVE_FEATURE),
        "KNN artifact should retain a distinctive training feature"
    );
    assert!(
        json_contains_number(&encoded["algorithm"], DISTINCTIVE_TARGET),
        "KNN artifact should retain a distinctive training target"
    );

    let loaded = Model::load(&artifact.0).unwrap();
    let actual = loaded.predict(inference).unwrap();
    assert_predictions_match(&expected, &actual);
}

#[test]
fn svr_and_fitted_preprocessing_round_trip_together() {
    let (features, targets) = regression_testing_data();
    let pipeline = PreprocessingPipeline::new()
        .add_step(PreprocessingStep::Impute(ImputeParams {
            strategy: ImputeStrategy::Median,
            selector: ColumnSelector::All,
        }))
        .add_step(PreprocessingStep::Scale(ScaleParams {
            selector: ColumnSelector::All,
            strategy: ScaleStrategy::Standard(StandardizeParams::default()),
        }))
        .add_step(PreprocessingStep::ReplaceWithPCA {
            number_of_components: 3,
        });
    let settings = Settings::default()
        .with_number_of_folds(4)
        .with_preprocessing(pipeline)
        .with_svr_settings(
            SVRParameters::default()
                .with_c(1.2)
                .with_eps(0.2)
                .with_kernel(Kernel::RBF(0.25)),
        )
        .only(&Algorithm::default_support_vector_regressor());
    let mut model = Model::new(features, targets, settings);
    model.train().unwrap();

    let inference = DenseMatrix::from_2d_array(&[
        &[f64::NAN, 235.6, 159.0, 107.608, 1947.0, 60.323],
        &[259.426, 232.5, 145.6, 108.632, 1948.0, 61.122],
    ])
    .unwrap();
    let expected = model.predict(inference.clone()).unwrap();
    let artifact = TempModelFile::new("svr-preprocessing");
    model.save(&artifact.0).unwrap();

    let mut loaded = Model::load(&artifact.0).unwrap();
    let actual = loaded.predict(inference.clone()).unwrap();
    assert_predictions_match(&expected, &actual);

    let resaved_artifact = TempModelFile::new("svr-preprocessing-resaved");
    loaded.save(&resaved_artifact.0).unwrap();
    let reloaded = Model::load(&resaved_artifact.0).unwrap();
    let reloaded_predictions = reloaded.predict(inference).unwrap();
    assert_predictions_match(&expected, &reloaded_predictions);
    assert_invalid_fitted_state_rejected("svr", &resaved_artifact.0);

    let mut encoded: serde_json::Value =
        serde_json::from_slice(&fs::read(&artifact.0).unwrap()).unwrap();
    let snapshot = read_model_snapshot();
    for field in ["format", "version", "smartcore_version"] {
        assert_eq!(encoded[field], snapshot[field]);
    }
    assert!(encoded.get("x_train_raw").is_none());
    assert!(encoded.get("comparison").is_none());

    encoded["preprocessor"]["trained_steps"][0]["Impute"]["values"] =
        serde_json::Value::Array(Vec::new());
    let invalid_preprocessor = TempModelFile::new("invalid-preprocessing");
    fs::write(
        &invalid_preprocessor.0,
        serde_json::to_vec_pretty(&encoded).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        Model::load(&invalid_preprocessor.0),
        Err(PersistenceError::InvalidFormat(_))
    ));

    let error = loaded.train().unwrap_err();
    assert!(error.to_string().contains("inference-only"));
}

#[test]
fn untrained_save_preserves_an_existing_artifact() {
    let (features, targets) = regression_testing_data();
    let artifact = TempModelFile::new("untrained");
    let untrained = Model::new(features.clone(), targets.clone(), Settings::default());
    assert_eq!(
        untrained.save(&artifact.0),
        Err(PersistenceError::NotTrained)
    );

    let good_settings = Settings::default()
        .with_number_of_folds(4)
        .only(&Algorithm::default_ridge());
    let mut good_model = Model::new(features.clone(), targets.clone(), good_settings);
    good_model.train().unwrap();
    good_model.save(&artifact.0).unwrap();
    let good_artifact = fs::read(&artifact.0).unwrap();

    assert_eq!(
        untrained.save(&artifact.0),
        Err(PersistenceError::NotTrained)
    );
    assert_eq!(fs::read(&artifact.0).unwrap(), good_artifact);
    Model::load(&artifact.0).unwrap();
}

#[test]
fn load_validates_artifact_kind_and_version_before_model_data() {
    let snapshot = read_model_snapshot();
    let artifact = TempModelFile::new("invalid-header");
    let mut header = serde_json::json!({
        "format": snapshot["format"],
        "version": snapshot["version"],
        "smartcore_version": snapshot["smartcore_version"],
    });
    header["format"] = serde_json::json!("other");
    fs::write(&artifact.0, serde_json::to_vec(&header).unwrap()).unwrap();
    assert!(matches!(
        Model::load(&artifact.0),
        Err(PersistenceError::InvalidFormat(_))
    ));

    header["format"] = snapshot["format"].clone();
    let supported = u32::try_from(snapshot["version"].as_u64().unwrap()).unwrap();
    for found in [supported - 1, supported + 1] {
        header["version"] = serde_json::json!(found);
        fs::write(&artifact.0, serde_json::to_vec(&header).unwrap()).unwrap();
        let error = Model::load(&artifact.0)
            .err()
            .expect("a foreign model version should fail");
        assert_eq!(
            error,
            PersistenceError::UnsupportedVersion { supported, found }
        );
    }

    header["version"] = snapshot["version"].clone();
    header["smartcore_version"] = serde_json::json!("0.0.0");
    fs::write(&artifact.0, serde_json::to_vec(&header).unwrap()).unwrap();
    assert!(matches!(
        Model::load(&artifact.0),
        Err(PersistenceError::InvalidFormat(_))
    ));
}

#[test]
fn clustering_round_trips_the_full_comparison_and_fitted_assignments() {
    type Clusters = ClusteringModel<f64, u8, DenseMatrix<f64>, Vec<u8>>;
    let features = clustering_data::clustering_testing_data();
    let settings = ClusteringSettings::default().with_k(2).with_min_samples(2);
    let mut model = Clusters::new(features, settings);
    let path = TempModelFile::new("clusters");
    assert_eq!(model.save(&path.0), Err(PersistenceError::NotTrained));
    model.try_train().unwrap();
    let truth = vec![1, 1, 2, 2];
    model.evaluate(&truth);
    model.save(&path.0).unwrap();

    let mut loaded = Clusters::load(&path.0).unwrap();
    assert_eq!(
        loaded.trained_algorithm_names(),
        model.trained_algorithm_names()
    );
    assert_eq!(format!("{model}"), format!("{loaded}"));
    let queries = DenseMatrix::from_2d_array(&[&[0.0, 0.1], &[8.9, 9.0], &[100.0, 100.0]]).unwrap();
    for name in model.trained_algorithm_names() {
        assert_eq!(
            model.predict_with(name, &queries),
            loaded.predict_with(name, &queries)
        );
        assert_eq!(
            model.training_assignments(name),
            loaded.training_assignments(name)
        );
    }
    assert_eq!(model.predict(&queries), loaded.predict(&queries));
    let wrong_width = DenseMatrix::from_2d_array(&[&[0.0]]).unwrap();
    assert_eq!(model.predict(&wrong_width), loaded.predict(&wrong_width));
    assert!(matches!(
        loaded.predict(&wrong_width),
        Err(ModelError::Inference(_))
    ));
    assert!(loaded.try_train().is_err());
    loaded.evaluate(&truth);
    assert_eq!(format!("{model}"), format!("{loaded}"));
    loaded.save(&path.0).unwrap();
    let reloaded = Clusters::load(&path.0).unwrap();
    assert_eq!(
        reloaded.training_assignments(ClusteringAlgorithmName::Agglomerative),
        model.training_assignments(ClusteringAlgorithmName::Agglomerative)
    );
    assert!(matches!(
        Model::load(&path.0),
        Err(PersistenceError::InvalidFormat(_))
    ));

    let mut encoded: serde_json::Value =
        serde_json::from_slice(&fs::read(&path.0).unwrap()).unwrap();
    encoded["entries"][0]["assignments"] = serde_json::json!([0]);
    fs::write(&path.0, serde_json::to_vec(&encoded).unwrap()).unwrap();
    assert!(matches!(
        Clusters::load(&path.0),
        Err(PersistenceError::InvalidFormat(_))
    ));
}

#[test]
fn clustering_round_trips_undefined_scores() {
    type Clusters = ClusteringModel<f64, u8, DenseMatrix<f64>, Vec<u8>>;
    let features = clustering_data::clustering_testing_data();
    let mut model = Clusters::new(features, ClusteringSettings::default());
    model.try_train().unwrap();
    model.evaluate(&vec![0, 0, 0, 0]);
    let path = TempModelFile::new("undefined-cluster-scores");
    model.save(&path.0).unwrap();
    assert_eq!(
        format!("{model}"),
        format!("{}", Clusters::load(&path.0).unwrap())
    );
}

#[test]
fn f32_svc_round_trips_nonconsecutive_labels() {
    type Model32 = ClassificationModel<f32, u32, DenseMatrix<f32>, Vec<u32>>;
    let data =
        DenseMatrix::from_2d_array(&[&[0.0_f32], &[2.0], &[0.1], &[2.1], &[0.2], &[2.2]]).unwrap();
    let labels = vec![7, 40_000_001, 7, 40_000_001, 7, 40_000_001];
    let mut model = Model32::new(data, labels, classifier_settings());
    model
        .train_with_algorithm(ClassificationAlgorithm::default_support_vector_classifier())
        .unwrap();
    let input = DenseMatrix::from_2d_array(&[&[0.1], &[2.1]]).unwrap();
    let expected = model.predict(input.clone()).unwrap();
    assert_eq!(expected, vec![7, 40_000_001]);
    let path = TempModelFile::new("float32-svc");
    model.save(&path.0).unwrap();
    assert_eq!(
        expected,
        Model32::load(&path.0).unwrap().predict(input).unwrap()
    );
}

fn classifier_data() -> (DenseMatrix<f64>, Vec<u32>) {
    let labels = [11, 32, 77];
    let mut samples = Vec::new();
    let mut targets = Vec::new();
    for index in 0_u32..36 {
        let group = index % 3;
        let repeat = index / 3;
        samples.push(vec![
            f64::from(4 * group + repeat % 2),
            f64::from(1 + 4 * (2 - group) + (repeat / 2) % 2),
        ]);
        targets.push(labels[group as usize]);
    }
    (DenseMatrix::from_2d_vec(&samples).unwrap(), targets)
}

fn classifier_settings() -> ClassificationSettings {
    ClassificationSettings::default()
        .with_number_of_folds(3)
        .with_random_forest_classifier_settings(
            RandomForestClassifierParameters::default().with_n_trees(12),
        )
        .with_extra_trees_classifier_settings(
            ExtraTreesClassifierParameters::default().with_n_trees(12),
        )
        .with_bernoulli_nb_settings(
            BernoulliNBParameters::default()
                .with_alpha(0.0)
                .with_binarize(4.5),
        )
        .with_categorical_nb_settings(CategoricalNBParameters::default())
        .with_multinomial_nb_settings(MultinomialNBParameters::default())
        .with_svc_settings(SVCParameters::default())
}

fn assert_classifier_round_trip(
    algorithm: ClassifierAlgorithm,
    settings: ClassificationSettings,
) -> TempModelFile {
    let (features, labels) = classifier_data();
    let mut model = Classifier::new(features, labels, settings);
    let name = algorithm.to_string();
    model
        .train_with_algorithm(algorithm)
        .unwrap_or_else(|error| panic!("training {name}: {error}"));
    let queries = DenseMatrix::from_2d_array(&[&[0.0, 9.0], &[4.0, 5.0], &[8.0, 1.0]]).unwrap();
    let predictions = model.predict(queries.clone()).unwrap();
    let path = TempModelFile::new("classifier");
    model
        .save(&path.0)
        .unwrap_or_else(|error| panic!("saving {name}: {error}"));
    let mut loaded =
        Classifier::load(&path.0).unwrap_or_else(|error| panic!("loading {name}: {error}"));
    assert_eq!(
        predictions,
        loaded.predict(queries.clone()).unwrap(),
        "{name}"
    );
    let wrong_width = DenseMatrix::from_2d_array(&[&[0.0]]).unwrap();
    assert_eq!(
        model.predict(wrong_width.clone()),
        loaded.predict(wrong_width)
    );
    assert!(loaded.train().is_err());
    loaded.save(&path.0).unwrap();
    assert_eq!(
        predictions,
        Classifier::load(&path.0).unwrap().predict(queries).unwrap()
    );
    path
}

#[test]
fn every_classifier_round_trips_including_unsmoothed_bernoulli() {
    let algorithms = ClassifierAlgorithm::all_algorithms(&classifier_settings());
    assert_eq!(algorithms.len(), 10);
    for algorithm in algorithms {
        assert_classifier_round_trip(algorithm, classifier_settings());
    }
}

#[test]
fn class_probabilities_and_label_order_round_trip() {
    use automl::settings::Metric;
    for candidate in [
        ClassifierAlgorithm::default_decision_tree_classifier(),
        ClassifierAlgorithm::default_knn_classifier(),
        ClassifierAlgorithm::default_random_forest_classifier(),
        ClassifierAlgorithm::default_extra_trees_classifier(),
    ] {
        let (features, labels) = classifier_data();
        let settings = classifier_settings()
            .sorted_by(Metric::LogLoss)
            .add_step(PreprocessingStep::Standardize(StandardizeParams::default()));
        let mut model = Classifier::new(features.clone(), labels, settings);
        model.train_with_algorithm(candidate).unwrap();
        let expected = model.predict_proba(features.clone()).unwrap();
        assert_eq!(expected.classes, [11, 32, 77]);
        let path = TempModelFile::new("class-probabilities");
        model.settings = ClassificationSettings::default().sorted_by(Metric::Accuracy);
        model.save(&path.0).unwrap();
        let mut loaded = Classifier::load(&path.0).unwrap();
        assert_eq!(expected, loaded.predict_proba(features).unwrap());
        loaded.settings = ClassificationSettings::default().sorted_by(Metric::BalancedAccuracy);
        loaded.save(&path.0).unwrap();

        let mut artifact: serde_json::Value =
            serde_json::from_slice(&fs::read(&path.0).unwrap()).unwrap();
        assert_eq!(artifact["settings"]["supervised"]["sort_by"], "LogLoss");
        artifact["classes"] = serde_json::json!([11, 32, 78]);
        fs::write(&path.0, serde_json::to_vec(&artifact).unwrap()).unwrap();
        assert!(matches!(
            Classifier::load(&path.0),
            Err(PersistenceError::InvalidFormat(_))
        ));
    }
}

#[test]
fn a_classifier_can_be_saved_when_another_candidate_has_invalid_parameters() {
    use automl::settings::LogisticRegressionParameters;
    let (features, labels) = classifier_data();
    let settings = classifier_settings().with_logistic_regression_settings(
        LogisticRegressionParameters::default().with_alpha(f64::INFINITY),
    );
    let mut model = Classifier::new(features.clone(), labels, settings);
    model.train().unwrap();
    let report = model.leaderboard().unwrap();
    let logistic = report
        .entries
        .iter()
        .find(|entry| entry.algorithm == "Logistic Regression")
        .unwrap();
    assert!(matches!(
        logistic.status,
        automl::CandidateStatus::Failed(_)
    ));

    let path = TempModelFile::new("classifier-with-failed-candidate");
    model.save(&path.0).unwrap();
    let restored = Classifier::load(&path.0).unwrap();
    assert_eq!(
        model.predict(features.clone()).unwrap(),
        restored.predict(features).unwrap()
    );
}

#[test]
fn classifier_round_trips_with_fitted_preprocessing() {
    let settings = classifier_settings()
        .add_step(PreprocessingStep::Standardize(StandardizeParams::default()));
    assert_classifier_round_trip(ClassifierAlgorithm::default_logistic_regression(), settings);
}

#[test]
fn every_svc_kernel_round_trips_and_rejects_an_invalid_pair() {
    for kernel in [
        Kernel::Linear,
        Kernel::Polynomial(2.0, 0.25, 1.0),
        Kernel::RBF(0.25),
        Kernel::Sigmoid(0.1, 0.0),
    ] {
        let settings =
            classifier_settings().with_svc_settings(SVCParameters::default().with_kernel(kernel));
        let path = assert_classifier_round_trip(
            ClassifierAlgorithm::default_support_vector_classifier(),
            settings,
        );
        let mut encoded: serde_json::Value =
            serde_json::from_slice(&fs::read(&path.0).unwrap()).unwrap();
        encoded["algorithm"]["model"]["pairs"] = serde_json::json!([]);
        fs::write(&path.0, serde_json::to_vec(&encoded).unwrap()).unwrap();
        assert!(matches!(
            Classifier::load(&path.0),
            Err(PersistenceError::Decode(_))
        ));
    }
}
