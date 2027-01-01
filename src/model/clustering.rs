//! Implementation of clustering model training.

use crate::model::{
    ModelError, ModelResult,
    persistence::{
        ArtifactHeader, PersistenceError, PersistenceResult, cbor_payload, read_artifact,
        write_atomic,
    },
};
use crate::settings::{ClusteringAlgorithmName, ClusteringSettings};
use crate::{
    algorithms::ClusteringAlgorithm,
    metrics::{ClusterMetrics, HCVScore},
};
use comfy_table::{
    Attribute, Cell, Table, modifiers::UTF8_SOLID_INNER_BORDERS, presets::UTF8_FULL,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use smartcore::cluster::{dbscan::DBSCAN, kmeans::KMeans};
use smartcore::error::Failed;
use smartcore::linalg::basic::arrays::{Array1, Array2};
use smartcore::metrics::distance::euclidian::Euclidian;
use smartcore::numbers::{basenum::Number, floatnum::FloatNumber, realnum::RealNumber};
use std::collections::BTreeSet;
use std::fmt::{Display, Formatter};
use std::path::Path;

const MODEL_FORMAT: &str = "automl-clustering-model";

type FittedDbscan<I, C, X, Y> = DBSCAN<I, C, X, Y, Euclidian<I>>;

#[derive(Deserialize, Serialize)]
#[serde(tag = "algorithm", content = "model", rename_all = "snake_case")]
enum ClusterPayload<K, D> {
    KMeans(K),
    Agglomerative,
    Dbscan(D),
}

#[derive(Deserialize, Serialize)]
#[serde(bound(
    serialize = "P: Serialize, A: Serialize, M: Serialize",
    deserialize = "P: Deserialize<'de>, A: Deserialize<'de>, M: DeserializeOwned"
))]
struct ClusterArtifactEntry<P, A, M> {
    fitted: P,
    assignments: A,
    #[serde(with = "cbor_payload")]
    metrics: Option<M>,
}

#[derive(Serialize)]
struct ClusterArtifactRef<'a, E> {
    #[serde(flatten)]
    header: ArtifactHeader,
    input_columns: usize,
    settings: &'a ClusteringSettings,
    entries: Vec<E>,
}

#[derive(Deserialize)]
struct ClusterArtifact<E> {
    input_columns: usize,
    settings: ClusteringSettings,
    entries: Vec<E>,
}

type OwnedClusterEntry<I, C, X, Y> = ClusterArtifactEntry<
    ClusterPayload<KMeans<I, C, X, Y>, FittedDbscan<I, C, X, Y>>,
    Y,
    HCVScore<C>,
>;

/// Trains clustering models
pub struct ClusteringModel<INPUT, CLUSTER, InputArray, ClusterArray>
where
    INPUT: RealNumber + FloatNumber,
    CLUSTER: Number + Ord,
    InputArray: Array2<INPUT> + Clone,
    ClusterArray: Array1<CLUSTER> + Clone + std::iter::FromIterator<CLUSTER>,
{
    /// Settings for the model.
    settings: ClusteringSettings,
    input_columns: usize,
    /// Raw training data is available on models created with [`Self::new`].
    x_train: Option<InputArray>,
    /// Trained clustering algorithms.
    trained_algorithms: Vec<ModelEntry<INPUT, CLUSTER, InputArray, ClusterArray>>,
}

impl<INPUT, CLUSTER, InputArray, ClusterArray>
    ClusteringModel<INPUT, CLUSTER, InputArray, ClusterArray>
where
    INPUT: RealNumber + FloatNumber,
    CLUSTER: Number + Ord,
    InputArray: Array2<INPUT> + Clone,
    ClusterArray: Array1<CLUSTER> + Clone + std::iter::FromIterator<CLUSTER>,
{
    /// Create a new clustering model.
    pub fn new(x: InputArray, settings: ClusteringSettings) -> Self {
        Self {
            settings,
            input_columns: x.shape().1,
            x_train: Some(x),
            trained_algorithms: Vec::new(),
        }
    }

    /// Train the model using every configured algorithm.
    ///
    /// # Panics
    ///
    /// Panics if training fails. Use [`Self::try_train`] to handle errors.
    pub fn train(&mut self) {
        self.try_train().expect("clustering training failed");
    }

    /// Train every configured algorithm and record its fitted assignments.
    ///
    /// # Errors
    ///
    /// Returns [`Failed`] if training data is unavailable, fitting fails, or
    /// the configured output type cannot represent the fitted cluster labels.
    pub fn try_train(&mut self) -> Result<(), Failed> {
        let x = self
            .x_train
            .as_ref()
            .ok_or_else(|| Failed::fit("a loaded clustering model has no raw training data"))?;
        let (rows, columns) = x.shape();
        if rows == 0 || columns == 0 {
            return Err(Failed::fit(
                "clustering requires at least one row and one column",
            ));
        }
        let mut trained = Vec::new();
        for name in self.settings.selected_algorithms() {
            let fitted = ClusteringAlgorithm::from_name(name).fit(x, &self.settings)?;
            let assignments = fitted
                .training_assignments(x, &self.settings)
                .map_err(|error| Failed::fit(&error.to_string()))?;
            trained.push(ModelEntry::new(name, fitted, assignments, None));
        }
        self.trained_algorithms = trained;
        Ok(())
    }

    /// Retrieve the trained algorithm identifiers in order of training.
    #[must_use]
    pub fn trained_algorithm_names(&self) -> Vec<ClusteringAlgorithmName> {
        self.trained_algorithms
            .iter()
            .map(|entry| entry.algorithm_name)
            .collect()
    }

    /// Predict cluster assignments using the first trained algorithm.
    ///
    /// Agglomerative clustering clusters the supplied batch independently.
    /// Use [`Self::training_assignments`] to read the original fitted labels.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::NotTrained`] if the model is untrained, or
    /// [`ModelError::Inference`] if input validation or prediction fails.
    pub fn predict(&self, x: &InputArray) -> ModelResult<ClusterArray> {
        let entry = self
            .trained_algorithms
            .first()
            .ok_or(ModelError::NotTrained)?;
        self.predict_entry(entry, x)
    }

    /// Predict cluster assignments with a specific algorithm.
    ///
    /// Agglomerative clustering clusters the supplied batch independently.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::NotTrained`] if the requested algorithm is
    /// unavailable, or [`ModelError::Inference`] if prediction fails.
    pub fn predict_with(
        &self,
        algorithm: ClusteringAlgorithmName,
        x: &InputArray,
    ) -> ModelResult<ClusterArray> {
        self.predict_entry(self.entry(algorithm)?, x)
    }

    /// Read fitted cluster assignments in the original training row order.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::NotTrained`] if the requested algorithm is unavailable.
    pub fn training_assignments(
        &self,
        algorithm: ClusteringAlgorithmName,
    ) -> ModelResult<&ClusterArray> {
        Ok(&self.entry(algorithm)?.assignments)
    }

    /// Evaluate the fitted assignments against labels in the original training row order.
    ///
    /// Returns immediately if the model has not been trained.
    ///
    /// # Panics
    ///
    /// Panics if the number of labels differs from the fitted assignment count.
    /// Use [`Self::try_evaluate`] to check for an untrained model or a count mismatch.
    pub fn evaluate(&mut self, truth: &ClusterArray) {
        match self.try_evaluate(truth) {
            Ok(()) | Err(ModelError::NotTrained) => (),
            Err(error) => panic!("clustering evaluation failed: {error}"),
        }
    }

    /// Evaluate the fitted assignments against labels in the original training row order.
    ///
    /// The supplied labels are validated before any stored scores are replaced,
    /// so a failed evaluation leaves earlier scores intact.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::NotTrained`] if the model is untrained, or
    /// [`ModelError::Inference`] if the number of supplied labels differs from
    /// the fitted assignment count.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use automl::{ClusteringModel, ClusteringSettings};
    /// use automl::settings::ClusteringAlgorithmName::Agglomerative;
    /// use automl::utils::load_csv_features;
    ///
    /// let x = load_csv_features("tests/fixtures/clustering_points.csv")?;
    /// let mut model = ClusteringModel::new(
    ///     x.clone(),
    ///     ClusteringSettings::default()
    ///         .with_k(2)
    ///         .with_algorithm(Agglomerative),
    /// );
    /// model.try_train()?;
    ///
    /// let truth = vec![1_u8, 1, 2, 2];
    /// match model.try_evaluate(&truth) {
    ///     Ok(()) => println!("{model}"),
    ///     Err(error) => eprintln!("evaluation failed: {error}"),
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_evaluate(&mut self, truth: &ClusterArray) -> ModelResult<()> {
        if self.trained_algorithms.is_empty() {
            return Err(ModelError::NotTrained);
        }

        let mut updated = Vec::with_capacity(self.trained_algorithms.len());
        for trained in &self.trained_algorithms {
            let expected = trained.assignments.shape();
            let supplied = truth.shape();
            if supplied != expected {
                return Err(ModelError::Inference(format!(
                    "expected {expected} labels, received {supplied}"
                )));
            }
            let mut scores = ClusterMetrics::<CLUSTER>::hcv_score();
            scores.compute(truth, &trained.assignments);
            updated.push(scores);
        }
        for (trained, scores) in self.trained_algorithms.iter_mut().zip(updated) {
            trained.metrics = Some(scores);
        }
        Ok(())
    }

    /// Save the fitted clustering comparison as a versioned JSON artifact.
    ///
    /// The artifact includes every fitted algorithm, assignments in training row
    /// order, and available evaluation scores. `DBSCAN` state can retain training
    /// examples needed to assign new observations.
    ///
    /// # Examples
    ///
    /// Save and restore the fitted assignments of an agglomerative comparison.
    ///
    /// ```
    /// use std::{error::Error, path::Path};
    /// use automl::{ClusteringModel, ClusteringSettings, DenseMatrix};
    /// use automl::settings::ClusteringAlgorithmName::Agglomerative;
    ///
    /// fn round_trip(path: &Path) -> Result<(), Box<dyn Error>> {
    ///     type Model = ClusteringModel<f64, u8, DenseMatrix<f64>, Vec<u8>>;
    ///     let data = DenseMatrix::from_2d_array(&[&[0.0], &[0.1], &[9.0], &[9.1]])?;
    ///     let settings = ClusteringSettings::default().with_algorithm(Agglomerative);
    ///     let mut model = Model::new(data, settings);
    ///     model.try_train()?;
    ///     model.save(path)?;
    ///
    ///     let loaded = Model::load(path)?;
    ///     assert_eq!(model.training_assignments(Agglomerative)?,
    ///                loaded.training_assignments(Agglomerative)?);
    ///     Ok(())
    /// }
    /// # fn main() -> Result<(), Box<dyn Error>> {
    /// #     let directory = std::env::temp_dir().join(format!("automl-cluster-{}", std::process::id()));
    /// #     std::fs::create_dir(&directory)?;
    /// #     let path = directory.join("model.json");
    /// #     let result = round_trip(&path);
    /// #     let _ = std::fs::remove_file(path);
    /// #     std::fs::remove_dir(directory)?;
    /// #     result
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`PersistenceError::NotTrained`] if there is no fitted comparison,
    /// or a persistence error if encoding or writing fails.
    pub fn save(&self, path: impl AsRef<Path>) -> PersistenceResult<()>
    where
        INPUT: Serialize,
        CLUSTER: Serialize,
        InputArray: Serialize,
        ClusterArray: Serialize,
    {
        if self.trained_algorithms.is_empty() {
            return Err(PersistenceError::NotTrained);
        }
        let entries = self
            .trained_algorithms
            .iter()
            .map(|entry| {
                let fitted = match &entry.algorithm {
                    ClusteringAlgorithm::KMeans(Some(model)) => ClusterPayload::KMeans(model),
                    ClusteringAlgorithm::DBSCAN(Some(model)) => ClusterPayload::Dbscan(model),
                    ClusteringAlgorithm::Agglomerative(_) => ClusterPayload::Agglomerative,
                    _ => return Err(PersistenceError::NotTrained),
                };
                Ok(ClusterArtifactEntry {
                    fitted,
                    assignments: &entry.assignments,
                    metrics: entry.metrics.as_ref(),
                })
            })
            .collect::<PersistenceResult<Vec<_>>>()?;
        write_atomic(
            path.as_ref(),
            &ClusterArtifactRef {
                header: ArtifactHeader::new(MODEL_FORMAT),
                input_columns: self.input_columns,
                settings: &self.settings,
                entries,
            },
        )
    }

    /// Restore fitted clustering algorithms and their original assignments.
    ///
    /// A restored model can predict, evaluate, and save again. Use [`Self::new`]
    /// with raw training data to fit a fresh model. Load artifacts from trusted sources.
    ///
    /// # Errors
    ///
    /// Returns a persistence error when reading, decoding, or validation fails.
    pub fn load(path: impl AsRef<Path>) -> PersistenceResult<Self>
    where
        INPUT: DeserializeOwned,
        CLUSTER: DeserializeOwned,
        InputArray: DeserializeOwned,
        ClusterArray: DeserializeOwned,
    {
        let encoded = read_artifact(path.as_ref(), MODEL_FORMAT)?;
        let artifact: ClusterArtifact<OwnedClusterEntry<INPUT, CLUSTER, InputArray, ClusterArray>> =
            serde_json::from_value(encoded)
                .map_err(|error| PersistenceError::Decode(error.to_string()))?;
        let Some(first) = artifact.entries.first() else {
            return Err(PersistenceError::InvalidFormat(
                "clustering artifact has no fitted algorithms".to_string(),
            ));
        };
        let rows = first.assignments.shape();
        if artifact.input_columns == 0 || rows == 0 {
            return Err(PersistenceError::InvalidFormat(
                "clustering artifact has empty training dimensions".to_string(),
            ));
        }
        let mut trained = Vec::with_capacity(artifact.entries.len());
        for entry in artifact.entries {
            if entry.assignments.shape() != rows {
                return Err(PersistenceError::InvalidFormat(
                    "clustering assignment counts differ".to_string(),
                ));
            }
            let (name, model) = match entry.fitted {
                ClusterPayload::KMeans(model) => (
                    ClusteringAlgorithmName::KMeans,
                    ClusteringAlgorithm::KMeans(Some(model)),
                ),
                ClusterPayload::Agglomerative => (
                    ClusteringAlgorithmName::Agglomerative,
                    ClusteringAlgorithm::Agglomerative(None),
                ),
                ClusterPayload::Dbscan(model) => (
                    ClusteringAlgorithmName::DBSCAN,
                    ClusteringAlgorithm::DBSCAN(Some(model)),
                ),
            };
            trained.push(ModelEntry::new(
                name,
                model,
                entry.assignments,
                entry.metrics,
            ));
        }
        Ok(Self {
            settings: artifact.settings,
            input_columns: artifact.input_columns,
            x_train: None,
            trained_algorithms: trained,
        })
    }

    fn entry(
        &self,
        name: ClusteringAlgorithmName,
    ) -> ModelResult<&ModelEntry<INPUT, CLUSTER, InputArray, ClusterArray>> {
        self.trained_algorithms
            .iter()
            .find(|entry| entry.algorithm_name == name)
            .ok_or(ModelError::NotTrained)
    }

    fn predict_entry(
        &self,
        entry: &ModelEntry<INPUT, CLUSTER, InputArray, ClusterArray>,
        x: &InputArray,
    ) -> ModelResult<ClusterArray> {
        let expected = self.input_columns;
        let actual = x.shape().1;
        if actual != expected {
            return Err(ModelError::Inference(format!(
                "expected {expected} feature columns, received {actual}"
            )));
        }
        entry.algorithm.predict(x, &self.settings)
    }
}

impl<INPUT, CLUSTER, InputArray, ClusterArray> Display
    for ClusteringModel<INPUT, CLUSTER, InputArray, ClusterArray>
where
    INPUT: RealNumber + FloatNumber,
    CLUSTER: Number + Ord,
    InputArray: Array2<INPUT> + Clone,
    ClusterArray: Array1<CLUSTER> + Clone + std::iter::FromIterator<CLUSTER>,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let mut table = Table::new();
        table.load_preset(UTF8_FULL);
        table.apply_modifier(UTF8_SOLID_INNER_BORDERS);
        table.set_header(vec![
            Cell::new("Model").add_attribute(Attribute::Bold),
            Cell::new("Clusters").add_attribute(Attribute::Bold),
            Cell::new("Noise").add_attribute(Attribute::Bold),
            Cell::new("Homogeneity").add_attribute(Attribute::Bold),
            Cell::new("Completeness").add_attribute(Attribute::Bold),
            Cell::new("V-Measure").add_attribute(Attribute::Bold),
        ]);

        if self.trained_algorithms.is_empty() {
            for algorithm_name in self.settings.selected_algorithms() {
                table.add_row(vec![
                    format!("{algorithm_name} (untrained)"),
                    "-".to_string(),
                    "-".to_string(),
                    "-".to_string(),
                    "-".to_string(),
                    "-".to_string(),
                ]);
            }
        } else {
            for entry in &self.trained_algorithms {
                table.add_row(entry.display_row());
            }
        }

        write!(f, "{table}")
    }
}

/// Aggregate cluster statistics that do not require ground-truth labels.
#[derive(Debug, Clone, Copy)]
struct ClusterBaseline {
    cluster_count: usize,
    noise_count: usize,
}

impl ClusterBaseline {
    const fn new(cluster_count: usize, noise_count: usize) -> Self {
        Self {
            cluster_count,
            noise_count,
        }
    }
}

/// Trained clustering algorithm with optional metrics.
struct ModelEntry<INPUT, CLUSTER, InputArray, ClusterArray>
where
    INPUT: RealNumber + FloatNumber,
    CLUSTER: Number + Ord,
    InputArray: Array2<INPUT> + Clone,
    ClusterArray: Array1<CLUSTER> + Clone + std::iter::FromIterator<CLUSTER>,
{
    algorithm_name: ClusteringAlgorithmName,
    algorithm: ClusteringAlgorithm<INPUT, CLUSTER, InputArray, ClusterArray>,
    assignments: ClusterArray,
    metrics: Option<HCVScore<CLUSTER>>,
    baseline: ClusterBaseline,
}

impl<INPUT, CLUSTER, InputArray, ClusterArray> ModelEntry<INPUT, CLUSTER, InputArray, ClusterArray>
where
    INPUT: RealNumber + FloatNumber,
    CLUSTER: Number + Ord,
    InputArray: Array2<INPUT> + Clone,
    ClusterArray: Array1<CLUSTER> + Clone + std::iter::FromIterator<CLUSTER>,
{
    fn new(
        algorithm_name: ClusteringAlgorithmName,
        algorithm: ClusteringAlgorithm<INPUT, CLUSTER, InputArray, ClusterArray>,
        assignments: ClusterArray,
        metrics: Option<HCVScore<CLUSTER>>,
    ) -> Self {
        let mut clusters = BTreeSet::new();
        let mut noise = 0;
        for &label in assignments.iterator(0) {
            if algorithm_name == ClusteringAlgorithmName::DBSCAN && label == CLUSTER::zero() {
                noise += 1;
            } else {
                clusters.insert(label);
            }
        }
        Self {
            algorithm_name,
            algorithm,
            assignments,
            metrics,
            baseline: ClusterBaseline::new(clusters.len(), noise),
        }
    }

    fn display_row(&self) -> Vec<String> {
        let (homogeneity, completeness, v_measure) = if let Some(scores) = &self.metrics {
            let format_score = |s: Option<f64>| match s {
                Some(val) => format!("{val:.2}"),
                None => "-".to_string(),
            };
            (
                format_score(scores.homogeneity()),
                format_score(scores.completeness()),
                format_score(scores.v_measure()),
            )
        } else {
            ("-".to_string(), "-".to_string(), "-".to_string())
        };

        vec![
            self.algorithm_name.to_string(),
            self.baseline.cluster_count.to_string(),
            self.baseline.noise_count.to_string(),
            homogeneity,
            completeness,
            v_measure,
        ]
    }
}
