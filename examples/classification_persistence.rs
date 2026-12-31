#![allow(clippy::needless_doctest_main)]
//! Classification persistence example.
//!
//! Fit a small decision tree with two nonconsecutive class labels, save the
//! probability-capable estimator, load it back, and run inference on raw
//! features. The reloaded model must return the same probability columns,
//! column labels, and predictions as the original.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example classification_persistence
//! ```

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use automl::settings::ClassificationSettings;
use automl::{ClassificationAlgorithm, ClassificationModel, DenseMatrix};

/// Temporary model file that is removed when the example exits.
struct TempModelFile(PathBuf);

impl TempModelFile {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "automl-classification-persistence-{}.json",
            std::process::id()
        )))
    }
}

impl Drop for TempModelFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // Two well-separated groups of one-dimensional raw features.
    let features = DenseMatrix::from_2d_array(&[&[0.0], &[0.1], &[0.2], &[9.0], &[9.1], &[9.2]])?;
    // Class labels need not be consecutive: this example uses 2 and 7.
    let labels = vec![2_u32, 2, 2, 7, 7, 7];

    let settings = ClassificationSettings::default().with_number_of_folds(2);
    let mut model = ClassificationModel::new(features, labels, settings);

    // Fit one explicit probability-capable estimator instead of comparing candidates.
    model.train_with_algorithm(ClassificationAlgorithm::default_decision_tree_classifier())?;

    let inference = DenseMatrix::from_2d_array(&[&[0.05], &[9.05]])?;
    let expected_probabilities = model.predict_proba(inference.clone())?;
    let expected_predictions = model.predict(inference.clone())?;
    // `ClassProbabilities::classes` holds the label for each probability column,
    // in ascending label order. Here it is [2, 7], so column 0 is P(label = 2)
    // and column 1 is P(label = 7).
    println!(
        "Probability column labels: {:?}",
        expected_probabilities.classes
    );
    println!(
        "Probabilities from the trained model:\n{}",
        expected_probabilities.probabilities
    );

    let artifact = TempModelFile::new();
    model.save(&artifact.0)?;
    let loaded: ClassificationModel<f64, u32, DenseMatrix<f64>, Vec<u32>> =
        ClassificationModel::load(&artifact.0)?;

    // Inference on raw features uses the reloaded estimator and preprocessing.
    let loaded_predictions = loaded.predict(inference.clone())?;
    let loaded_probabilities = loaded.predict_proba(inference)?;
    // Both the column labels and the probabilities match the original model.
    assert_eq!(loaded_predictions, expected_predictions);
    assert_eq!(loaded_probabilities.classes, expected_probabilities.classes);
    assert_eq!(
        loaded_probabilities.probabilities,
        expected_probabilities.probabilities
    );
    println!("Predictions from the loaded model: {loaded_predictions:?}");
    println!(
        "Probability column labels after reload: {:?}",
        loaded_probabilities.classes
    );
    println!(
        "Probabilities from the loaded model:\n{}",
        loaded_probabilities.probabilities
    );

    Ok(())
}
