#![allow(clippy::needless_doctest_main)]
//! Maximal classification example
//!
//! This example demonstrates the maximal steps required to run a model
//! comparison using the `ClassificationModel` API. It loads a small classification
//! fixture, builds custom classification settings, trains all configured
//! algorithms using cross-validation, and prints a comparison table.
//!
//! Supply non-negative integer count features and call
//! `with_multinomial_nb_settings` to include the Multinomial Naive Bayes
//! classifier in the comparison. The Extra Trees classifier is opt-in as well:
//! call `with_extra_trees_classifier_settings` to add it to the comparison.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example maximal_classification
//! ```

#[path = "../tests/fixtures/classification_data.rs"]
mod classification_data;

use automl::settings::ClassificationSettings;
use automl::settings::{
    DecisionTreeClassifierParameters, Distance, ExtraTreesClassifierParameters, FinalAlgorithm,
    KNNAlgorithmName, KNNParameters, KNNWeightFunction,
};
use automl::{ClassificationModel, DenseMatrix};
use classification_data::classification_testing_data;

fn main() {
    // Load some classification data
    let (x, y) = classification_testing_data();

    // Customize settings
    let settings = ClassificationSettings::default()
        .with_number_of_folds(3)
        .shuffle_data(true)
        .verbose(true)
        .with_final_model(FinalAlgorithm::Best)
        .with_knn_classifier_settings(
            KNNParameters::default()
                .with_algorithm(KNNAlgorithmName::CoverTree)
                .with_k(3)
                .with_distance(Distance::Euclidean)
                .with_weight(KNNWeightFunction::Uniform),
        )
        .with_decision_tree_classifier_settings(
            DecisionTreeClassifierParameters::default()
                .with_min_samples_split(2)
                .with_max_depth(15)
                .with_min_samples_leaf(1),
        )
        // Extra Trees is disabled by default, so opt in explicitly with a small
        // tree count for this example dataset.
        .with_extra_trees_classifier_settings(
            ExtraTreesClassifierParameters::default()
                .with_m(1)
                .with_max_depth(4)
                .with_min_samples_leaf(1)
                .with_min_samples_split(2)
                .with_n_trees(10)
                .with_seed(42),
        );

    // Load a dataset and add it to the classifier along with the customized settings
    let mut model = ClassificationModel::new(x, y, settings);

    // Run a model comparison with all models at customized settings
    model.train().unwrap();

    // Display comparison results
    println!("{model}");

    // Predict with the model, be sure to use a DenseMatrix
    let preds = model
        .predict(DenseMatrix::from_2d_vec(&vec![vec![0.5_f64, 0.5]; 5]).unwrap())
        .expect("prediction should succeed");
    println!("Predictions: {preds:?}");
}
