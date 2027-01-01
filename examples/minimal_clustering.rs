#![allow(clippy::needless_doctest_main)]
//! Minimal clustering example
//!
//! This example demonstrates the minimal steps required to run clustering
//! using the `ClusteringModel` API. It loads a small clustering fixture,
//! builds default clustering settings, trains every available algorithm,
//! prints the fitted cluster labels, and predicts clusters for new points.
//!
//! Cluster labels identify groups of similar rows rather than named categories.
//! Agglomerative clustering has no stored model for new data: each call to
//! `predict` or `predict_with` clusters the supplied batch independently. Read
//! the original fitted labels with `training_assignments`.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example minimal_clustering
//! ```
use automl::settings::{ClusteringAlgorithmName, ClusteringSettings};
use automl::utils::load_csv_features;
use automl::{ClusteringModel, DenseMatrix};

fn main() {
    // Load some sample data from CSV
    let x = load_csv_features("tests/fixtures/clustering_points.csv").unwrap();

    // Build default clustering settings
    let settings = ClusteringSettings::default().with_k(2);

    // Create and train the model
    let mut model = ClusteringModel::new(x, settings);
    model.train();

    // Evaluate clustering quality using the known ground-truth assignments
    // for this fixture dataset.
    let truth = vec![1_u8, 1, 2, 2];
    model.evaluate(&truth);

    // Print trained results
    println!("{model}");

    // Print the fitted labels for each trained algorithm in training row order
    for algorithm in model.trained_algorithm_names() {
        let labels: &Vec<u8> = model
            .training_assignments(algorithm)
            .expect("training assignments unavailable");
        println!("{algorithm} fitted labels: {labels:?}");
    }

    // Predict labels for new points separately with an explicit algorithm
    let new_points = DenseMatrix::from_2d_array(&[&[1.5_f64, 2.0], &[8.5, 9.0]]).unwrap();
    let predicted: Vec<u8> = model
        .predict_with(ClusteringAlgorithmName::KMeans, &new_points)
        .expect("prediction failed");
    println!("New point clusters (KMeans): {predicted:?}");
}
