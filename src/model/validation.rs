//! Row splits for supervised model validation.

use std::collections::BTreeMap;

use rand::{SeedableRng, rngs::SmallRng, seq::SliceRandom};
use smartcore::error::{Failed, FailedError};

/// Training and validation row indices for one split.
///
/// Indices refer to rows in the original training data. Each side must be
/// nonempty, and a row may occur at most once within a split. Splits may reuse
/// or omit rows across folds. This permits holdouts and forward-chaining splits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationSplit {
    /// Rows used to fit preprocessing and the estimator.
    pub train: Vec<usize>,
    /// Held-out rows used to evaluate the fitted estimator.
    pub validation: Vec<usize>,
}

pub(crate) fn validate_splits(splits: &[ValidationSplit], rows: usize) -> Result<(), Failed> {
    let invalid = |message: &str| Failed::because(FailedError::ParametersError, message);
    if splits.is_empty() {
        return Err(invalid("at least one validation split is required"));
    }
    let mut seen = vec![0; rows];
    for (index, split) in splits.iter().enumerate() {
        let fold = index + 1;
        if split.train.is_empty() || split.validation.is_empty() {
            return Err(invalid(&format!(
                "split {fold} requires nonempty training and validation rows"
            )));
        }
        for &row in split.train.iter().chain(&split.validation) {
            let Some(previous) = seen.get_mut(row) else {
                return Err(invalid(&format!(
                    "split {fold} references out-of-range row {row}"
                )));
            };
            if *previous == fold {
                return Err(invalid(&format!("split {fold} repeats row {row}")));
            }
            *previous = fold;
        }
    }
    Ok(())
}

pub(crate) fn stratified_splits<T: Ord>(
    labels: impl Iterator<Item = T>,
    rows: usize,
    folds: usize,
    shuffle: bool,
    seed: Option<u64>,
) -> Vec<ValidationSplit> {
    let mut by_class = BTreeMap::<T, Vec<usize>>::new();
    for (row, label) in labels.enumerate() {
        by_class.entry(label).or_default().push(row);
    }

    let mut rng = SmallRng::seed_from_u64(seed.unwrap_or(0));
    let mut validation = vec![Vec::new(); folds];
    let mut next_fold = 0;
    for mut class_rows in by_class.into_values() {
        if shuffle {
            class_rows.shuffle(&mut rng);
        }
        for row in class_rows {
            validation[next_fold].push(row);
            next_fold = (next_fold + 1) % folds;
        }
    }

    validation
        .into_iter()
        .map(|mut validation| {
            validation.sort_unstable();
            let mut held_out = validation.iter().copied().peekable();
            let train = (0..rows)
                .filter(|row| held_out.next_if_eq(row).is_none())
                .collect();
            ValidationSplit { train, validation }
        })
        .collect()
}
