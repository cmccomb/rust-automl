//! Re-exported clustering metrics.
//!
//! This module exposes clustering evaluation helpers from `smartcore`.
//!
//! # Examples
//! ```
//! use automl::metrics::ClusterMetrics;
//! let y_true = vec![1_u8, 1, 2, 2];
//! let y_pred = vec![1_u8, 1, 2, 2];
//! let mut score = ClusterMetrics::<u8>::hcv_score();
//! score.compute(&y_true, &y_pred);
//! assert_eq!(score.v_measure().unwrap(), 1.0);
//! ```
pub use smartcore::metrics::cluster_hcv::HCVScore;
pub use smartcore::metrics::{
    ClusterMetrics, completeness_score, homogeneity_score, v_measure_score,
};

use std::collections::BTreeMap;

use smartcore::error::Failed;
use smartcore::linalg::basic::{
    arrays::{Array, Array1},
    matrix::DenseMatrix,
};
use smartcore::metrics::roc_auc_score;
use smartcore::numbers::basenum::Number;

use crate::settings::Metric;

/// Mean recall across the classes present in the expected labels.
///
/// Returns NaN when the input lengths differ or no rows are supplied.
///
/// # Examples
///
/// ```
/// let expected = vec![2_u32, 2, 2, 7];
/// let predicted = vec![2_u32, 2, 2, 2];
/// assert!((automl::metrics::balanced_accuracy(&expected, &predicted) - 0.5).abs() < 1e-12);
/// ```
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn balanced_accuracy<T: Number + Ord, Y: Array1<T>>(expected: &Y, predicted: &Y) -> f64 {
    if expected.shape() != predicted.shape() || expected.shape() == 0 {
        return f64::NAN;
    }
    let mut counts = BTreeMap::<T, (usize, usize)>::new();
    for (&label, &prediction) in expected.iterator(0).zip(predicted.iterator(0)) {
        let (total, correct) = counts.entry(label).or_default();
        *total += 1;
        *correct += usize::from(label == prediction);
    }
    let recall: f64 = counts
        .values()
        .map(|&(total, correct)| correct as f64 / total as f64)
        .sum();
    recall / counts.len() as f64
}

pub(crate) fn validate_probabilities(
    probabilities: &DenseMatrix<f64>,
    rows: usize,
    classes: usize,
) -> Result<(), Failed> {
    if classes == 0 || probabilities.shape() != (rows, classes) {
        return Err(Failed::predict(
            "probability dimensions do not match rows and classes",
        ));
    }
    for row in 0..rows {
        let mut total = 0.0;
        for col in 0..classes {
            let probability = *probabilities.get((row, col));
            if !(0.0..=1.0).contains(&probability) {
                return Err(Failed::predict("class probability is outside [0, 1]"));
            }
            total += probability;
        }
        if (total - 1.0).abs() > 1e-5 {
            return Err(Failed::predict("class probabilities must sum to one"));
        }
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn score_probabilities<T: Number + Ord, Y: Array1<T>>(
    probabilities: &DenseMatrix<f64>,
    expected: &Y,
    classes: &[T],
    metric: Metric,
) -> Result<f64, Failed> {
    let rows = expected.shape();
    validate_probabilities(probabilities, rows, classes.len())?;
    let indices = expected
        .iterator(0)
        .map(|label| {
            classes
                .binary_search(label)
                .map_err(|_| Failed::fit("evaluation label is absent from fitted classes"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    match metric {
        Metric::LogLoss => Ok(-indices
            .iter()
            .enumerate()
            .map(|(row, &col)| probabilities.get((row, col)).max(f64::EPSILON).ln())
            .sum::<f64>()
            / rows as f64),
        Metric::RocAuc if classes.len() == 2 && indices.contains(&0) && indices.contains(&1) => {
            let positive: Vec<_> = indices.into_iter().map(|col| f64::from(col == 1)).collect();
            let scores: Vec<_> = (0..rows).map(|row| *probabilities.get((row, 1))).collect();
            Ok(roc_auc_score(&positive, &scores))
        }
        Metric::RocAuc => Err(Failed::fit("ROC AUC requires both classes")),
        _ => Err(Failed::fit("metric does not use class probabilities")),
    }
}

#[cfg(test)]
mod tests {
    use super::{DenseMatrix, Metric, score_probabilities};

    #[test]
    fn probability_scores_use_label_order_and_average_auc_ties() {
        let classes = [3_u32, 19];
        let truth = vec![3, 19, 3, 19];
        let probabilities =
            DenseMatrix::from_2d_array(&[&[0.8, 0.2], &[0.5, 0.5], &[0.5, 0.5], &[0.1, 0.9]])
                .unwrap();
        let auc = score_probabilities(&probabilities, &truth, &classes, Metric::RocAuc).unwrap();
        assert!((auc - 0.875).abs() < 1e-12);
        let log_loss =
            score_probabilities(&probabilities, &truth, &classes, Metric::LogLoss).unwrap();
        assert!((log_loss + (0.8_f64 * 0.5 * 0.5 * 0.9).ln() / 4.0).abs() < 1e-12);
    }
}
