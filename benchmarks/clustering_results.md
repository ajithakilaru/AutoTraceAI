# Clustering benchmark

Unsupervised failure clustering over development, validation and held-out evaluation failures. Hidden fault labels are used only by this benchmark evaluator and never for fitting or parameter selection.

Cluster appearance does not establish a causal root cause. Noise is an unclassified HDBSCAN result, not a correctness error.

Dataset: `large_v1`

Command: `uv run autotrace-ai cluster --store data/store --dataset large_v1 --feature-set both --method both --report benchmarks/clustering_results.md --plots benchmarks/figures`

## Model metadata

| Feature set | Method | Selected parameters | PCA variance ratio |
|---|---|---|---|
| restricted | kmeans | pca_components=2, k=2, cluster_stability=1.0 | 0.491, 0.128 |
| restricted | hdbscan | pca_components=2, min_cluster_size=10, min_samples=None, cluster_stability=0.9243115890763522 | 0.491, 0.128 |
| assisted | kmeans | pca_components=2, k=2, cluster_stability=1.0 | 0.473, 0.170 |
| assisted | hdbscan | pca_components=5, min_cluster_size=10, min_samples=None, cluster_stability=0.7766894235341718 | 0.473, 0.170, 0.119, 0.080, 0.064 |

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
| assisted | hdbscan | all_evaluation_failures | 163 | 8 | 0.135 | 0.374 | 0.174 | 0.333 | 0.553 | 0.357 | 0.534 | 0.777 |
| assisted | hdbscan | nominal_failures | 43 | 4 | 0.000 | 0.606 | n/a | n/a | n/a | 0.549 | 0.685 | n/a |
| assisted | hdbscan | fault_related_failures | 120 | 8 | 0.183 | 0.377 | 0.211 | 0.365 | 0.755 | 0.314 | 0.509 | n/a |

## Interpretation

- ARI and NMI compare cluster assignments with hidden fault labels and scenario families only after clustering. They are descriptive and do not imply causality.
- Scenario ARI/NMI are shown beside fault ARI/NMI. A larger scenario score suggests that scenario families are a stronger source of cluster separation.
- Silhouette is valid only when at least two non-noise clusters exist.
- K-Means is fitted on development failures and predicts validation/evaluation rows. HDBSCAN is transductive: its held-out evaluation rows are clustered together with development and validation rows, so they are not predictive assignments.
- A high noise rate means HDBSCAN did not assign those rows; it does not mean the rows are incorrect.
- Weak or overlapping clusters should be read from low silhouette, low stability and high noise rather than assigned a mechanism.

## Observed differences

- **restricted**: K-Means assigned 163 failures to 2 clusters (silhouette 0.789); HDBSCAN found 7 clusters, noise 0.110, and silhouette 0.703.
  K-Means fault ARI 0.005 and scenario ARI 0.031; HDBSCAN fault ARI 0.223 and scenario ARI 0.305.
- **assisted**: K-Means assigned 163 failures to 2 clusters (silhouette 0.847); HDBSCAN found 8 clusters, noise 0.135, and silhouette 0.374.
  K-Means fault ARI 0.005 and scenario ARI -0.006; HDBSCAN fault ARI 0.174 and scenario ARI 0.357.
- Restricted HDBSCAN was more compact (silhouette 0.703) with less noise 0.110 than assisted HDBSCAN (silhouette 0.374, noise 0.135).
  The assisted result was more scenario-aligned (scenario ARI 0.357 versus 0.305), while the restricted result had a higher fault ARI (0.223 versus 0.174). These are descriptive comparisons.

- In both feature sets, scenario ARI/NMI were larger than fault ARI/NMI for HDBSCAN. This indicates that scenario families were a stronger source of separation than injected fault mechanisms in this evaluation.
- The nominal-failure and fault-related-failure scopes are reported separately above. Fault-mechanism metrics for nominal failures are not meaningful because they have a single hidden label.
