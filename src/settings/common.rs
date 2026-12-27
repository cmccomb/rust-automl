use super::{FinalAlgorithm, Metric, PreprocessingPipeline, PreprocessingStep};
use smartcore::model_selection::KFold;
use std::mem;

/// Settings shared by supervised learning models.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SupervisedSettings {
    pub(crate) sort_by: Metric,
    pub(crate) number_of_folds: usize,
    pub(crate) shuffle: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) validation_seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) stratified: Option<bool>,
    pub(crate) verbose: bool,
    pub(crate) final_model_approach: FinalAlgorithm,
    pub(crate) preprocessing: PreprocessingPipeline,
}

impl Default for SupervisedSettings {
    fn default() -> Self {
        Self {
            sort_by: Metric::Accuracy,
            number_of_folds: 10,
            shuffle: false,
            validation_seed: None,
            stratified: None,
            verbose: false,
            final_model_approach: FinalAlgorithm::Best,
            preprocessing: PreprocessingPipeline::new(),
        }
    }
}

impl SupervisedSettings {
    pub(crate) fn get_kfolds(&self) -> KFold {
        KFold::default()
            .with_n_splits(self.number_of_folds)
            .with_shuffle(self.shuffle)
            .with_seed(self.validation_seed)
    }

    #[must_use]
    /// Set the number of folds for cross-validation.
    pub const fn with_number_of_folds(mut self, n: usize) -> Self {
        self.number_of_folds = n;
        self
    }

    #[must_use]
    /// Enable or disable shuffling of training data.
    pub const fn shuffle_data(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Enable shuffling and set the random seed for validation splits.
    ///
    /// Estimator seeds are configured separately through their parameters.
    #[must_use]
    pub const fn with_validation_seed(mut self, seed: u64) -> Self {
        self.validation_seed = Some(seed);
        self.shuffle = true;
        self
    }

    #[must_use]
    /// Enable or disable verbose logging.
    pub const fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    #[must_use]
    /// Specify an explicit preprocessing pipeline.
    pub fn with_preprocessing(mut self, pre: PreprocessingPipeline) -> Self {
        self.preprocessing = pre;
        self
    }

    /// Append a preprocessing step to the pipeline.
    #[must_use]
    pub fn add_step(mut self, step: PreprocessingStep) -> Self {
        self.preprocessing.push_step(step);
        self
    }

    #[must_use]
    /// Choose the strategy for the final model.
    pub fn with_final_model(mut self, approach: FinalAlgorithm) -> Self {
        self.final_model_approach = approach;
        self
    }

    #[must_use]
    /// Set the metric used for sorting model results.
    pub const fn sorted_by(mut self, sort_by: Metric) -> Self {
        self.sort_by = sort_by;
        self
    }
}

/// Trait exposing builders that delegate to [`SupervisedSettings`].
pub trait WithSupervisedSettings {
    /// Immutable access to inner [`SupervisedSettings`].
    fn supervised(&self) -> &SupervisedSettings;

    /// Mutable access to inner [`SupervisedSettings`].
    fn supervised_mut(&mut self) -> &mut SupervisedSettings;

    /// Delegate builder for [`SupervisedSettings::with_number_of_folds`].
    #[must_use]
    fn with_number_of_folds(mut self, n: usize) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).with_number_of_folds(n);
        self
    }

    /// Delegate builder for [`SupervisedSettings::shuffle_data`].
    #[must_use]
    fn shuffle_data(mut self, shuffle: bool) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).shuffle_data(shuffle);
        self
    }

    /// Delegate builder for [`SupervisedSettings::with_validation_seed`].
    #[must_use]
    fn with_validation_seed(mut self, seed: u64) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).with_validation_seed(seed);
        self
    }

    /// Delegate builder for [`SupervisedSettings::verbose`].
    #[must_use]
    fn verbose(mut self, verbose: bool) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).verbose(verbose);
        self
    }

    /// Delegate builder for [`SupervisedSettings::with_preprocessing`].
    #[must_use]
    fn with_preprocessing(mut self, pre: PreprocessingPipeline) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).with_preprocessing(pre);
        self
    }

    /// Delegate builder for [`SupervisedSettings::add_step`].
    #[must_use]
    fn add_step(mut self, step: PreprocessingStep) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).add_step(step);
        self
    }

    /// Delegate builder for [`SupervisedSettings::with_final_model`].
    #[must_use]
    fn with_final_model(mut self, approach: FinalAlgorithm) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).with_final_model(approach);
        self
    }

    /// Delegate builder for [`SupervisedSettings::sorted_by`].
    #[must_use]
    fn sorted_by(mut self, sort_by: Metric) -> Self
    where
        Self: Sized,
    {
        let settings = self.supervised_mut();
        *settings = mem::take(settings).sorted_by(sort_by);
        self
    }

    /// Delegate to `SupervisedSettings::get_kfolds`.
    fn get_kfolds(&self) -> KFold {
        self.supervised().get_kfolds()
    }
}
