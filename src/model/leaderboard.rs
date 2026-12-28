//! Results of a supervised model comparison.

use std::time::Duration;

use super::ValidationSplit;
use crate::settings::Metric;

/// Candidate results from the most recent successful training run.
///
/// Candidates with a defined mean validation score appear in metric order.
/// Completed candidates with undefined scores come next, in configuration
/// order. Failed or skipped candidates appear last. A saved model carries its inference state. The
/// training report is available on the model that ran the comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct Leaderboard {
    /// Metric used to rank candidates.
    pub metric: Metric,
    /// Shared splits, in the order used to compute fold scores.
    pub splits: Vec<ValidationSplit>,
    /// Candidates in rank order, followed by unsuccessful candidates.
    pub entries: Vec<LeaderboardEntry>,
    /// Index of the candidate fitted for inference, if requested.
    pub selected: Option<usize>,
    /// Configuration captured when training ran, when provided by the settings type.
    pub settings: Option<serde_json::Value>,
}

/// Result of one candidate in a supervised comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct LeaderboardEntry {
    /// Display name of the candidate.
    pub algorithm: String,
    /// Candidate's configured parameters, when exposed by the algorithm.
    pub parameters: Option<serde_json::Value>,
    /// Time spent fitting this candidate, including any final fit.
    ///
    /// For custom algorithms using legacy cross-validation, this is their
    /// reported total duration.
    pub fit_time: Duration,
    /// Scores for completed folds, in split order.
    pub folds: Vec<FoldScore>,
    /// Outcome of validation and any final refit.
    pub status: CandidateStatus,
}

impl LeaderboardEntry {
    /// Mean of the defined validation scores for a successful candidate.
    #[must_use]
    pub fn mean_validation_score(&self) -> Option<f64> {
        (self.status == CandidateStatus::Completed)
            .then(|| mean(self.folds.iter().filter_map(|fold| fold.validation)))
            .flatten()
    }

    /// Mean of the defined training scores for a successful candidate.
    #[must_use]
    pub fn mean_training_score(&self) -> Option<f64> {
        (self.status == CandidateStatus::Completed)
            .then(|| mean(self.folds.iter().filter_map(|fold| fold.train)))
            .flatten()
    }
}

#[allow(clippy::cast_precision_loss)]
fn mean(scores: impl Iterator<Item = f64>) -> Option<f64> {
    let (count, total) = scores.fold((0_usize, 0.0), |(count, sum), score| {
        (count + 1, sum + score)
    });
    if count == 0 {
        return None;
    }
    Some(total / count as f64)
}

/// Scores for a fitted candidate on one validation split.
///
/// R² is undefined on a split with constant targets. Other invalid scores
/// are recorded as candidate failures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoldScore {
    /// Score on the rows used to fit the estimator, when defined.
    pub train: Option<f64>,
    /// Score on held-out rows, when defined.
    pub validation: Option<f64>,
}

/// Whether a candidate completed the requested comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateStatus {
    /// Completed every validation split and, if selected, the final fit.
    Completed,
    /// Could not fit or score a split, or could not complete the final refit.
    Failed(String),
    /// Did not support the requested prediction type.
    Skipped(String),
}
