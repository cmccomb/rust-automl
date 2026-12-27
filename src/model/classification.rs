//! Type alias for classification models using [`SupervisedModel`].

use crate::algorithms::ClassificationAlgorithm;
use crate::settings::ClassificationSettings;

use super::supervised::SupervisedModel;

/// Convenient alias for a supervised classification model.
pub type ClassificationModel<INPUT, OUTPUT, InputArray, OutputArray> = SupervisedModel<
    ClassificationAlgorithm<INPUT, OUTPUT, InputArray, OutputArray>,
    ClassificationSettings,
    InputArray,
    OutputArray,
>;

use num_traits::Unsigned;
use smartcore::linalg::{
    basic::{
        arrays::{Array1, Array2, MutArrayView1, MutArrayView2},
        matrix::DenseMatrix,
    },
    traits::{
        cholesky::CholeskyDecomposable, evd::EVDDecomposable, qr::QRDecomposable,
        svd::SVDDecomposable,
    },
};
use smartcore::numbers::{basenum::Number, floatnum::FloatNumber, realnum::RealNumber};

use super::{Algorithm, ModelError, ModelResult};
use crate::metrics::validate_probabilities;

/// Probability predictions with explicit column labels.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassProbabilities<Label> {
    /// Class label for each column, in ascending order.
    pub classes: Vec<Label>,
    /// One row per input sample, in input order.
    pub probabilities: DenseMatrix<f64>,
}

impl<I, O, X, Y> ClassificationModel<I, O, X, Y>
where
    I: RealNumber + FloatNumber + 'static,
    O: Number + Ord + Unsigned + 'static,
    X: MutArrayView2<I>
        + Array2<I>
        + Clone
        + QRDecomposable<I>
        + SVDDecomposable<I>
        + EVDDecomposable<I>
        + CholeskyDecomposable<I>
        + 'static,
    Y: MutArrayView1<O> + Array1<O> + Clone + 'static,
{
    /// Predict class probabilities with the same input contract as [`Self::predict`].
    ///
    /// Decision trees, KNN, random forests, and Extra Trees supply probabilities.
    /// Select a probability metric to restrict the comparison to these estimators.
    ///
    /// # Examples
    ///
    /// ```
    /// use automl::{ClassificationAlgorithm, ClassificationModel, ClassificationSettings, DenseMatrix};
    /// use automl::settings::Metric;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let x = DenseMatrix::from_2d_array(&[&[0.0], &[0.1], &[9.0], &[9.1]])?;
    /// let settings = ClassificationSettings::default()
    ///     .with_number_of_folds(2)
    ///     .sorted_by(Metric::LogLoss);
    /// let mut model = ClassificationModel::new(x.clone(), vec![2_u32, 2, 7, 7], settings);
    /// model.train_with_algorithm(ClassificationAlgorithm::default_decision_tree_classifier())?;
    /// let result = model.predict_proba(x)?;
    /// assert_eq!(result.classes, vec![2, 7]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::NotTrained`] without a fitted estimator, or an
    /// inference error if the estimator lacks probabilities or cannot predict.
    pub fn predict_proba(&self, x: X) -> ModelResult<ClassProbabilities<O>> {
        let algorithm = self.inference_algorithm()?;
        let x = self.prepare_inference(x)?;
        let classes = self.probability_classes().to_vec();
        let probabilities = algorithm
            .predict_probabilities(&x)
            .map_err(|err| ModelError::Inference(err.to_string()))?;
        validate_probabilities(&probabilities, x.shape().0, classes.len())
            .map_err(|err| ModelError::Inference(err.to_string()))?;
        Ok(ClassProbabilities {
            classes,
            probabilities,
        })
    }
}
