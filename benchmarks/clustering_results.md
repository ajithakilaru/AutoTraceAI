# Clustering benchmark

Unsupervised failure clustering over development, validation and held-out evaluation failures. Hidden fault labels are used only by this benchmark evaluator and never for fitting or parameter selection.

Cluster appearance does not establish a causal root cause. Noise is an unclassified HDBSCAN result, not a correctness error.

- Dataset: `large_v1`
- Command: `uv run autotrace-ai cluster --dataset large_v1 --feature-set both --method both`
- Seed 0, configuration hash `20a2d3a5be4f997c6d147bfc56c209f0d384e413110e989f5182b4078e4adce1`

## Model metadata

| Feature set | Method | Selected parameters | PCA variance ratio |
|---|---|---|---|
| restricted | kmeans | cluster_stability=1.0, k=2, pca_components=2 | 0.491, 0.128 |
| restricted | hdbscan | cluster_stability=0.9243115890763522, min_cluster_size=10, min_samples=None, pca_components=2 | 0.491, 0.128 |
| assisted | kmeans | cluster_stability=1.0, k=2, pca_components=2 | 0.473, 0.170 |
| assisted | hdbscan | cluster_stability=0.7766894235341718, min_cluster_size=10, min_samples=None, pca_components=5 | 0.473, 0.170, 0.119, 0.080, 0.064 |

## Results

| Feature set | Method | Scope | Runs | Clusters | Noise | Silhouette | Fault ARI | Fault NMI | Fault purity | Scenario ARI | Scenario NMI | Stability |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| restricted | kmeans | all_evaluation_failures | 163 | 2 | 0.000 | 0.789 | 0.005 | 0.009 | 0.325 | 0.031 | 0.200 | 1.000 |
| restricted | kmeans | nominal_failures | 43 | 2 | 0.000 | 0.869 | n/a | n/a | n/a | 0.042 | 0.223 | n/a |
| restricted | kmeans | fault_related_failures | 120 | 2 | 0.000 | 0.765 | 0.011 | 0.010 | 0.425 | 0.034 | 0.197 | n/a |
| restricted | hdbscan | all_evaluation_failures | 163 | 7 | 0.110 | 0.703 | 0.223 | 0.353 | 0.600 | 0.305 | 0.475 | 0.924 |
| restricted | hdbscan | nominal_failures | 43 | 4 | 0.093 | 0.859 | n/a | n/a | n/a | 0.303 | 0.418 | n/a |
| restricted | hdbscan | fault_related_failures | 120 | 7 | 0.117 | 0.685 | 0.301 | 0.410 | 0.792 | 0.311 | 0.488 | n/a |
| assisted | kmeans | all_evaluation_failures | 163 | 2 | 0.000 | 0.847 | 0.005 | 0.012 | 0.319 | -0.006 | 0.137 | 1.000 |
| assisted | kmeans | nominal_failures | 43 | 2 | 0.000 | 0.966 | n/a | n/a | n/a | -0.012 | 0.154 | n/a |
| assisted | kmeans | fault_related_failures | 120 | 2 | 0.000 | 0.820 | 0.013 | 0.017 | 0.433 | -0.000 | 0.135 | n/a |
| assisted | hdbscan | all_evaluation_failures | 163 | 8 | 0.135 | 0.644 | 0.174 | 0.333 | 0.553 | 0.357 | 0.534 | 0.777 |
| assisted | hdbscan | nominal_failures | 43 | 4 | 0.000 | 0.796 | n/a | n/a | n/a | 0.549 | 0.685 | n/a |
| assisted | hdbscan | fault_related_failures | 120 | 8 | 0.183 | 0.637 | 0.211 | 0.365 | 0.755 | 0.314 | 0.509 | n/a |

## Findings

All held-out failures:

- **restricted / kmeans:** 163 held-out failures, 2 clusters, noise 0.000, silhouette 0.789. Scenario and fault ARI are both near chance level (0.031 versus 0.005).
- **restricted / hdbscan:** 163 held-out failures, 7 clusters, noise 0.110, silhouette 0.703. The clusters follow the scenario family more than the fault (0.305 versus 0.223).
- **assisted / kmeans:** 163 held-out failures, 2 clusters, noise 0.000, silhouette 0.847. Scenario and fault ARI are both near chance level (-0.006 versus 0.005).
- **assisted / hdbscan:** 163 held-out failures, 8 clusters, noise 0.135, silhouette 0.644. The clusters follow the scenario family more than the fault (0.357 versus 0.174).
- **Restricted versus assisted, kmeans:** silhouette lower (0.789 versus 0.847), fault ARI equal (0.005 versus 0.005), scenario ARI higher (0.031 versus -0.006).
- **Restricted versus assisted, hdbscan:** silhouette higher (0.703 versus 0.644), fault ARI higher (0.223 versus 0.174), scenario ARI lower (0.305 versus 0.357).

## Interpretation

- ARI and NMI compare cluster assignments with hidden fault labels and scenario families only after clustering. They are descriptive and do not imply causality. An ARI below 0.05 is called near chance level here.
- Silhouette is computed on non-noise runs, in the PCA space the model clustered in. Models with different PCA dimensions are therefore only roughly comparable. It needs at least two non-noise clusters.
- K-Means is fitted on development failures and predicts the evaluation rows. HDBSCAN is transductive: its held-out evaluation rows are clustered together with development and validation rows, so they are not predictive assignments.
- A high noise rate means HDBSCAN did not assign those rows; it does not mean the rows are incorrect.
- Weak or overlapping clusters should be read from low silhouette, low stability and high noise rather than assigned a mechanism.
- Fault metrics are not defined for nominal failures, which share one hidden label.
