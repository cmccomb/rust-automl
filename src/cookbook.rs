//! # A cookbook of common `AutoML` tasks
//!
//! This module collects short examples demonstrating common usage patterns.
//! The examples are embedded from the examples directory and shown in the
//! generated documentation.
//!
//! ## Basic Regression (minimal example)
//! ```rust,ignore
#![doc = include_str!("../examples/minimal_regression.rs")]
//! ```
//!
//! ## Advanced Regression (maximal example)
//! ```rust,ignore
#![doc = include_str!("../examples/maximal_regression.rs")]
//! ```
//!
//! ## Minimal Clustering
//!
//! Trains a clustering comparison, reads the fitted cluster labels with
//! `training_assignments`, and predicts labels for new points with an explicit
//! algorithm. Cluster labels identify groups, and agglomerative prediction
//! clusters each supplied batch independently.
//! ```rust,ignore
#![doc = include_str!("../examples/minimal_clustering.rs")]
//! ```
//!
//! ## Wisconsin Breast Cancer Classification
//!
//! Demonstrates loading data from `data/breast_cancer.csv`, standardizing every
//! feature, and customizing the random forest search space before running the
//! leaderboard comparison.
//! ```rust,ignore
#![doc = include_str!("../examples/breast_cancer_csv.rs")]
//! ```
//!
//! ## Diabetes Progression Regression
//!
//! Impute and standardize the bundled diabetes dataset, compare regressors, and
//! save and reload the selected estimator with its fitted preprocessing. For a
//! smaller runnable round trip, see [`SupervisedModel::save`](crate::SupervisedModel::save).
//! See [`ClusteringModel::save`](crate::ClusteringModel::save) for preserving cluster assignments.
//! ```rust,ignore
#![doc = include_str!("../examples/diabetes_regression.rs")]
//! ```

//! ## Classification Probability Persistence
//!
//! Fit a decision tree with two nonconsecutive class labels, save the
//! probability-capable estimator, and reload it to run inference on raw
//! features. The example checks that the probability columns, column labels,
//! and predictions match after loading; read the labels from
//! [`ClassProbabilities::classes`](crate::ClassProbabilities::classes).
//! ```rust,ignore
#![doc = include_str!("../examples/classification_persistence.rs")]
//! ```

#![doc = include_str!("../docs/preprocessing.md")]
