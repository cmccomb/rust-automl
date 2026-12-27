//! Types and implementations for machine learning models.

pub mod classification;
pub mod clustering;
mod comparison;
pub mod error;
mod leaderboard;
pub mod persistence;
pub mod preprocessing;
pub mod regression;
pub mod supervised;
pub(crate) mod validation;

pub use classification::{ClassProbabilities, ClassificationModel};
pub use clustering::ClusteringModel;
pub use comparison::ComparisonEntry;
pub use error::{ModelError, ModelResult};
pub use leaderboard::{CandidateStatus, FoldScore, Leaderboard, LeaderboardEntry};
pub use persistence::{PersistenceError, PersistenceResult};
pub use regression::RegressionModel;
pub use supervised::{Algorithm, SupervisedLearningSettings, SupervisedModel};
pub use validation::ValidationSplit;
