use std::cmp::Reverse;

use num_traits::Unsigned;
use serde::de::{DeserializeOwned, Error as _};
use serde::ser::Error as _;
use serde::{Deserialize, Serialize};
use smartcore::error::Failed;
use smartcore::linalg::basic::arrays::{Array1, Array2};
use smartcore::numbers::{basenum::Number, floatnum::FloatNumber, realnum::RealNumber};
use smartcore::svm::{
    Kernel as _, Kernels,
    svc::{SVC as SmartCoreSVC, SVCParameters as SmartCoreSVCParameters},
};

use crate::settings::SVCParameters;
use crate::utils::kernels::validate_persisted_kernel;

// Projection of the fitted fields emitted by SmartCore 0.4.10's binary SVC.
#[derive(Deserialize, Serialize)]
struct BinaryDecision<I> {
    instances: Vec<Vec<I>>,
    w: Vec<I>,
    b: I,
}

#[derive(Deserialize)]
struct SvcArtifact<I, O> {
    input_columns: usize,
    classes: Vec<O>,
    kernel: Kernels,
    pairs: Vec<BinaryDecision<I>>,
}

#[derive(Serialize)]
struct SvcArtifactRef<'a, I, O> {
    input_columns: usize,
    classes: &'a [O],
    kernel: &'a Kernels,
    pairs: &'a [BinaryDecision<I>],
}

/// A one-vs-one support vector classifier with persistable fitted state.
///
/// Tied votes select the smallest class label.
pub struct OwnedSupportVectorClassifier<I, O, X, Y>
where
    I: RealNumber + FloatNumber + 'static,
    O: Number + Ord + Unsigned + 'static,
    X: Array2<I> + 'static,
    Y: Array1<O> + 'static,
{
    input_columns: usize,
    classes: Vec<O>,
    kernel: Kernels,
    state: State<I, O, X, Y>,
}

enum State<I, O, X, Y>
where
    I: RealNumber + FloatNumber + 'static,
    O: Number + Ord + Unsigned + 'static,
    X: Array2<I> + 'static,
    Y: Array1<O> + 'static,
{
    Trained {
        pairs: Vec<SmartCoreSVC<'static, I, O, X, Y>>,
        // The fitted binary models borrow this boxed allocation.
        _parameters: Box<SmartCoreSVCParameters<I, O, X, Y>>,
    },
    Restored(Vec<BinaryDecision<I>>),
}

impl<I, O, X, Y> OwnedSupportVectorClassifier<I, O, X, Y>
where
    I: RealNumber + FloatNumber + 'static,
    O: Number + Ord + Unsigned + 'static,
    X: Array2<I> + 'static,
    Y: Array1<O> + 'static,
{
    pub(super) fn fit(x: &X, y: &Y, settings: &SVCParameters) -> Result<Self, Failed> {
        let classes = y.unique();
        if classes.is_empty() || x.shape().0 != y.shape() {
            return Err(Failed::fit(
                "SVC requires matching features and nonempty labels",
            ));
        }
        let kernel = settings.kernel.to_smartcore()?;
        let mut parameters = Box::new(SmartCoreSVCParameters::default());
        parameters.epoch = settings.epoch;
        parameters.c = positive_parameter(settings.c, "SVC C")?;
        parameters.tol = positive_parameter(settings.tol, "SVC tolerance")?;
        parameters.kernel = Some(kernel.function);

        let mut pairs = Vec::new();
        for (lower, upper) in class_pairs(classes.len()) {
            let mut indices = Vec::new();
            let mut binary = Vec::new();
            for (index, &label) in y.iterator(0).enumerate() {
                if label == classes[lower] {
                    indices.push(index);
                    binary.push(O::one());
                } else if label == classes[upper] {
                    indices.push(index);
                    binary.push(O::zero());
                }
            }
            let pair_x = x.take(&indices, 0);
            let pair_y = Y::from_vec_slice(&binary);
            let model = SmartCoreSVC::fit(&pair_x, &pair_y, &parameters)?;
            // SAFETY: SmartCore 0.4.10's fitted SVC owns its support vectors,
            // weights, bias and labels. Its only stored reference is to the
            // boxed parameters, which are dropped after all of these models.
            pairs.push(unsafe {
                std::mem::transmute::<SmartCoreSVC<'_, I, O, X, Y>, SmartCoreSVC<'static, I, O, X, Y>>(
                    model,
                )
            });
        }
        Ok(Self {
            input_columns: x.shape().1,
            classes,
            kernel: kernel.kernel,
            state: State::Trained {
                pairs,
                _parameters: parameters,
            },
        })
    }

    pub(super) fn predict_array(&self, x: &X) -> Result<Y, Failed> {
        let (rows, columns) = x.shape();
        if columns != self.input_columns {
            return Err(Failed::predict(
                "SVC input width differs from the fitted model",
            ));
        }
        let mut votes = vec![vec![0_usize; self.classes.len()]; rows];
        for (index, (lower, upper)) in class_pairs(self.classes.len()).enumerate() {
            let scores = match &self.state {
                State::Trained { pairs, .. } => pairs[index].decision_function(x)?,
                State::Restored(pairs) => self.decision_scores(&pairs[index], x)?,
            };
            for (counts, score) in votes.iter_mut().zip(scores) {
                counts[if score > I::zero() { lower } else { upper }] += 1;
            }
        }
        let predictions: Vec<O> = votes
            .into_iter()
            .map(|counts| {
                let winner = counts
                    .into_iter()
                    .enumerate()
                    .max_by_key(|&(index, count)| (count, Reverse(index)))
                    .map_or(0, |(index, _)| index);
                self.classes[winner]
            })
            .collect();
        Ok(Y::from_vec_slice(&predictions))
    }

    fn decision_scores(&self, pair: &BinaryDecision<I>, x: &X) -> Result<Vec<I>, Failed> {
        let support_vectors = pair
            .instances
            .iter()
            .map(|row| numeric_row(row.iter().copied()))
            .collect::<Result<Vec<_>, _>>()?;
        (0..x.shape().0)
            .map(|row| {
                let sample = numeric_row(x.get_row(row).iterator(0).copied())?;
                let mut score = pair.b;
                for (vector, &weight) in support_vectors.iter().zip(&pair.w) {
                    let value = self.kernel.apply(&sample, vector)?;
                    let value = I::from_f64(value)
                        .ok_or_else(|| Failed::predict("SVC kernel value is not representable"))?;
                    score += weight * value;
                }
                Ok(score)
            })
            .collect()
    }
}

fn class_pairs(count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..count).flat_map(move |lower| (lower + 1..count).map(move |upper| (lower, upper)))
}

fn numeric_row<I: Number>(values: impl Iterator<Item = I>) -> Result<Vec<f64>, Failed> {
    values
        .map(|value| {
            value
                .to_f64()
                .ok_or_else(|| Failed::predict("SVC feature cannot be represented as f64"))
        })
        .collect()
}

fn positive_parameter<I: FloatNumber>(value: f32, name: &str) -> Result<I, Failed> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Failed::input(&format!(
            "{name} must be finite and positive"
        )));
    }
    I::from_f64(f64::from(value))
        .ok_or_else(|| Failed::input(&format!("{name} cannot be represented")))
}

impl<I, O, X, Y> Serialize for OwnedSupportVectorClassifier<I, O, X, Y>
where
    I: RealNumber + FloatNumber + Serialize + DeserializeOwned + 'static,
    O: Number + Ord + Unsigned + Serialize + 'static,
    X: Array2<I> + Serialize + 'static,
    Y: Array1<O> + Serialize + 'static,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let snapshot;
        let pairs = match &self.state {
            State::Trained { pairs, .. } => {
                snapshot = pairs
                    .iter()
                    .map(|model| {
                        let encoded = serde_json::to_value(model).map_err(S::Error::custom)?;
                        serde_json::from_value(encoded).map_err(S::Error::custom)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                &snapshot
            }
            State::Restored(pairs) => pairs,
        };
        SvcArtifactRef {
            input_columns: self.input_columns,
            classes: &self.classes,
            kernel: &self.kernel,
            pairs,
        }
        .serialize(serializer)
    }
}

impl<'de, I, O, X, Y> Deserialize<'de> for OwnedSupportVectorClassifier<I, O, X, Y>
where
    I: RealNumber + FloatNumber + Deserialize<'de> + 'static,
    O: Number + Ord + Unsigned + Deserialize<'de> + 'static,
    X: Array2<I> + 'static,
    Y: Array1<O> + 'static,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = SvcArtifact::<I, O>::deserialize(deserializer)?;
        let class_count = state.classes.len();
        if class_count == 0
            || state
                .classes
                .windows(2)
                .any(|labels| labels[0] >= labels[1])
            || class_count
                .checked_mul(class_count - 1)
                .map(|count| count / 2)
                != Some(state.pairs.len())
        {
            return Err(D::Error::custom("invalid SVC classes or class-pair count"));
        }
        validate_persisted_kernel(&state.kernel).map_err(D::Error::custom)?;
        for pair in &state.pairs {
            if !pair.b.is_finite()
                || pair.w.len() != pair.instances.len()
                || pair.w.iter().any(|weight| !weight.is_finite())
                || pair.instances.iter().any(|row| {
                    row.len() != state.input_columns || row.iter().any(|value| !value.is_finite())
                })
            {
                return Err(D::Error::custom(
                    "invalid SVC support vectors, weights, or bias",
                ));
            }
        }
        Ok(Self {
            input_columns: state.input_columns,
            classes: state.classes,
            kernel: state.kernel,
            state: State::Restored(state.pairs),
        })
    }
}
