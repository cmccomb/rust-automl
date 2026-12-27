use super::{
    BernoulliNBParameters, CategoricalNBParameters, DecisionTreeClassifierParameters,
    ExtraTreesClassifierParameters, FinalAlgorithm, GaussianNBParameters, KNNParameters,
    LogisticRegressionParameters, Metric, MultinomialNBParameters, PreprocessingPipeline,
    PreprocessingStep, RandomForestClassifierParameters, SVCParameters, SettingsError,
    SupervisedSettings, WithSupervisedSettings,
};
use crate::metrics::balanced_accuracy;
use crate::settings::macros::with_settings_methods;
use smartcore::linalg::basic::arrays::Array1;
use smartcore::metrics::accuracy;
use smartcore::model_selection::KFold;
use smartcore::numbers::basenum::Number;

/// Settings for classification models
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassificationSettings {
    /// Shared supervised settings
    pub(crate) supervised: SupervisedSettings,
    /// Optional settings for KNN classifier
    pub(crate) knn_classifier_settings: Option<KNNParameters>,
    /// Optional settings for decision tree classifier
    pub(crate) decision_tree_classifier_settings: Option<DecisionTreeClassifierParameters>,
    /// Optional settings for random forest classifier
    pub(crate) random_forest_classifier_settings: Option<RandomForestClassifierParameters>,
    /// Optional settings for the Extra Trees classifier
    pub(crate) extra_trees_classifier_settings: Option<ExtraTreesClassifierParameters>,
    /// Optional settings for logistic regression classifier
    pub(crate) logistic_regression_settings: Option<LogisticRegressionParameters<f64>>,
    /// Optional settings for Bernoulli naive Bayes classifier
    pub(crate) bernoulli_nb_settings: Option<BernoulliNBParameters<f64>>,
    /// Optional settings for Gaussian naive Bayes classifier
    pub(crate) gaussian_nb_settings: Option<GaussianNBParameters>,
    /// Optional settings for categorical naive Bayes classifier
    pub(crate) categorical_nb_settings: Option<CategoricalNBParameters>,
    /// Optional settings for multinomial naive Bayes classifier
    pub(crate) multinomial_nb_settings: Option<MultinomialNBParameters>,
    /// Optional settings for support vector classifier
    pub(crate) svc_settings: Option<SVCParameters>,
}

impl Default for ClassificationSettings {
    fn default() -> Self {
        Self {
            supervised: SupervisedSettings {
                sort_by: Metric::Accuracy,
                ..SupervisedSettings::default()
            },
            knn_classifier_settings: Some(KNNParameters::default()),
            decision_tree_classifier_settings: Some(DecisionTreeClassifierParameters::default()),
            random_forest_classifier_settings: Some(RandomForestClassifierParameters::default()),
            extra_trees_classifier_settings: None,
            logistic_regression_settings: Some(LogisticRegressionParameters::default()),
            bernoulli_nb_settings: None,
            gaussian_nb_settings: Some(GaussianNBParameters::default()),
            categorical_nb_settings: None,
            multinomial_nb_settings: None,
            svc_settings: None,
        }
    }
}

impl ClassificationSettings {
    /// Retrieve a metric that accepts class labels.
    ///
    /// Use [`Self::sorted_by`] and train a [`crate::ClassificationModel`] to
    /// select candidates using log loss or ROC AUC.
    ///
    /// # Errors
    ///
    /// Returns [`SettingsError`] if no metric is set or if the metric is unsupported.
    pub fn get_metric<OUTPUT, OutputArray>(
        &self,
    ) -> Result<fn(&OutputArray, &OutputArray) -> f64, SettingsError>
    where
        OUTPUT: Number + Ord,
        OutputArray: Array1<OUTPUT>,
    {
        match self.supervised.sort_by {
            Metric::Accuracy => Ok(accuracy),
            Metric::BalancedAccuracy => Ok(balanced_accuracy),
            Metric::None => Err(SettingsError::MetricNotSet),
            m => Err(SettingsError::UnsupportedMetric(m)),
        }
    }

    with_settings_methods! {
        /// Specify settings for KNN classifier
        with_knn_classifier_settings, knn_classifier_settings, KNNParameters;
        /// Specify settings for decision tree classifier
        with_decision_tree_classifier_settings, decision_tree_classifier_settings, DecisionTreeClassifierParameters;
        /// Specify settings for random forest classifier
        with_random_forest_classifier_settings, random_forest_classifier_settings, RandomForestClassifierParameters;
        /// Enable and configure the Extra Trees classifier
        with_extra_trees_classifier_settings, extra_trees_classifier_settings, ExtraTreesClassifierParameters;
        /// Specify settings for logistic regression classifier
        with_logistic_regression_settings, logistic_regression_settings, LogisticRegressionParameters<f64>;
        /// Specify settings for support vector classifier
        with_svc_settings, svc_settings, SVCParameters;
    }

    /// Specify settings for Bernoulli naive Bayes classifier
    #[must_use]
    pub fn with_bernoulli_nb_settings(mut self, settings: BernoulliNBParameters<f64>) -> Self {
        self.bernoulli_nb_settings = Some(settings);
        self
    }

    /// Specify settings for Gaussian naive Bayes classifier
    #[must_use]
    pub fn with_gaussian_nb_settings(mut self, settings: GaussianNBParameters) -> Self {
        self.gaussian_nb_settings = Some(settings);
        self
    }

    /// Specify settings for categorical naive Bayes classifier
    #[must_use]
    pub fn with_categorical_nb_settings(mut self, settings: CategoricalNBParameters) -> Self {
        self.categorical_nb_settings = Some(settings);
        self
    }

    /// Specify settings for multinomial naive Bayes classifier
    #[must_use]
    pub fn with_multinomial_nb_settings(mut self, settings: MultinomialNBParameters) -> Self {
        self.multinomial_nb_settings = Some(settings);
        self
    }

    /// Set the number of folds for cross-validation.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::ClassificationSettings;
    /// let settings = ClassificationSettings::default().with_number_of_folds(5);
    /// assert_eq!(settings.get_kfolds().n_splits, 5);
    /// ```
    #[must_use]
    pub fn with_number_of_folds(self, n: usize) -> Self {
        <Self as WithSupervisedSettings>::with_number_of_folds(self, n)
    }

    /// Enable or disable shuffling of training data.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::ClassificationSettings;
    /// let settings = ClassificationSettings::default().shuffle_data(true);
    /// assert!(settings.get_kfolds().shuffle);
    /// ```
    #[must_use]
    pub fn shuffle_data(self, shuffle: bool) -> Self {
        <Self as WithSupervisedSettings>::shuffle_data(self, shuffle)
    }

    /// Enable shuffling and use the supplied seed when building validation splits.
    ///
    /// The seed controls row assignment. Configure random estimators separately.
    #[must_use]
    pub fn with_validation_seed(self, seed: u64) -> Self {
        <Self as WithSupervisedSettings>::with_validation_seed(self, seed)
    }

    /// Preserve the class distribution across automatically generated folds.
    ///
    /// Stratification is enabled by default. This setting has no effect on
    /// caller-supplied splits.
    #[must_use]
    pub const fn with_stratified_folds(mut self, stratified: bool) -> Self {
        self.supervised.stratified = Some(stratified);
        self
    }

    /// Enable or disable verbose logging.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::ClassificationSettings;
    /// let settings = ClassificationSettings::default().verbose(true);
    /// ```
    #[must_use]
    pub fn verbose(self, verbose: bool) -> Self {
        <Self as WithSupervisedSettings>::verbose(self, verbose)
    }

    /// Specify preprocessing strategy.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::{
    ///     ClassificationSettings, PreprocessingPipeline, PreprocessingStep,
    /// };
    /// let settings = ClassificationSettings::default().with_preprocessing(
    ///     PreprocessingPipeline::new().add_step(PreprocessingStep::AddInteractions),
    /// );
    /// ```
    #[must_use]
    pub fn with_preprocessing(self, pre: PreprocessingPipeline) -> Self {
        <Self as WithSupervisedSettings>::with_preprocessing(self, pre)
    }

    /// Append a preprocessing step to the pipeline.
    #[must_use]
    pub fn add_step(self, step: PreprocessingStep) -> Self {
        <Self as WithSupervisedSettings>::add_step(self, step)
    }

    /// Choose the strategy for the final model.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::{ClassificationSettings, FinalAlgorithm};
    /// let settings = ClassificationSettings::default()
    ///     .with_final_model(FinalAlgorithm::Best);
    /// ```
    #[must_use]
    pub fn with_final_model(self, approach: FinalAlgorithm) -> Self {
        <Self as WithSupervisedSettings>::with_final_model(self, approach)
    }

    /// Set the metric used for sorting model results.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::{ClassificationSettings, Metric};
    /// let settings = ClassificationSettings::default().sorted_by(Metric::Accuracy);
    /// ```
    #[must_use]
    pub fn sorted_by(self, sort_by: Metric) -> Self {
        <Self as WithSupervisedSettings>::sorted_by(self, sort_by)
    }

    /// Create the unstratified [`KFold`] configuration from these settings.
    ///
    /// [`crate::ClassificationModel`] uses label-aware splits by default.
    /// Use [`Self::with_stratified_folds`] to enable unstratified validation.
    ///
    /// # Examples
    /// ```
    /// use automl::settings::ClassificationSettings;
    /// let folds = ClassificationSettings::default().get_kfolds();
    /// assert_eq!(folds.n_splits, 10);
    /// ```
    #[must_use]
    pub fn get_kfolds(&self) -> KFold {
        <Self as WithSupervisedSettings>::get_kfolds(self)
    }
}

impl WithSupervisedSettings for ClassificationSettings {
    fn supervised(&self) -> &SupervisedSettings {
        &self.supervised
    }

    fn supervised_mut(&mut self) -> &mut SupervisedSettings {
        &mut self.supervised
    }
}
