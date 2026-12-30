# Telemetry autoencoder clustering benchmark

The weights are fitted on development runs. Validation runs only decide when training stops and which epoch is kept. Held-out evaluation runs are used for neither. A run that reaches the epoch limit was not stopped by validation.

- Dataset: `large_v1`
- Command: `uv run --extra cpu autotrace-ai autoencoder --dataset large_v1 --input both --method both --epochs 300 --latent-dim 24 --batch-size 64 --seeds 0 1 2`
- Training seeds: 0, 1, 2
- Configuration hash, restricted (first seed): `ad310c7d77639880dc5481278cee5798470ef893aed693ef45320129bdde449c`
- Configuration hash, assisted (first seed): `38e25d243494c57e94bc11994fe55a84d934f81cf071e32c97313b857629030f`

## Training and reconstruction

Reconstruction error is the masked mean squared error on held-out runs, in normalized units. The flat line is the best constant per run and signal: a model that does not beat it clearly has not learned how signals change over time.

| Input | Seed | Epochs run (limit) | Best epoch | Error | Flat-line error | Runtime (s) | Model size (bytes) | Inference (ms/run) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| restricted | 0 | 300 (300) | 295 | 0.014 | 0.655 | 118.1 | 146680 | 0.596 |
| restricted | 1 | 300 (300) | 296 | 0.013 | 0.655 | 105.1 | 146680 | 0.064 |
| restricted | 2 | 300 (300) | 300 | 0.014 | 0.655 | 109.4 | 146680 | 0.046 |
| assisted | 0 | 300 (300) | 297 | 0.014 | 0.668 | 86.1 | 146680 | 0.039 |
| assisted | 1 | 300 (300) | 299 | 0.013 | 0.668 | 79.5 | 146680 | 0.055 |
| assisted | 2 | 300 (300) | 294 | 0.014 | 0.668 | 110.9 | 146680 | 0.093 |

## Clustering comparison

Held-out failed runs. Learned and engineered features go through the same preprocessing, PCA, parameter selection and clustering code. Autoencoder values are the mean over the training seeds, with the range in brackets.

| Input | Method | Features | Clusters | Noise | Fault ARI | Fault NMI | Scenario ARI | Scenario NMI |
|---|---|---|---:|---:|---:|---:|---:|---:|
| restricted | kmeans | autoencoder | 3 | 0.000 (0.000 to 0.000) | 0.022 (0.016 to 0.034) | 0.032 (0.027 to 0.041) | 0.635 (0.632 to 0.641) | 0.705 (0.695 to 0.724) |
| restricted | kmeans | engineered | 2 | 0.000 | 0.005 | 0.009 | 0.031 | 0.200 |
| restricted | hdbscan | autoencoder | 3 to 9 | 0.094 (0.037 to 0.209) | 0.033 (0.019 to 0.057) | 0.075 (0.031 to 0.142) | 0.561 (0.477 to 0.613) | 0.648 (0.611 to 0.670) |
| restricted | hdbscan | engineered | 7 | 0.110 | 0.223 | 0.353 | 0.305 | 0.475 |
| assisted | kmeans | autoencoder | 3 to 4 | 0.000 (0.000 to 0.000) | 0.029 (0.008 to 0.046) | 0.041 (0.027 to 0.055) | 0.571 (0.507 to 0.666) | 0.672 (0.634 to 0.734) |
| assisted | kmeans | engineered | 2 | 0.000 | 0.005 | 0.012 | -0.006 | 0.137 |
| assisted | hdbscan | autoencoder | 4 to 13 | 0.176 (0.061 to 0.276) | 0.045 (0.038 to 0.050) | 0.134 (0.131 to 0.138) | 0.483 (0.147 to 0.757) | 0.618 (0.431 to 0.784) |
| assisted | hdbscan | engineered | 8 | 0.135 | 0.174 | 0.333 | 0.357 | 0.534 |

## Findings

- **restricted / kmeans:** fault ARI 0.022 (0.016 to 0.034) is above the engineered features for every seed (0.005).
- **restricted / hdbscan:** fault ARI 0.033 (0.019 to 0.057) is below the engineered features for every seed (0.223).
- **assisted / kmeans:** fault ARI 0.029 (0.008 to 0.046) is above the engineered features for every seed (0.005).
- **assisted / hdbscan:** fault ARI 0.045 (0.038 to 0.050) is below the engineered features for every seed (0.174).

## Interpretation

- ARI and NMI compare clusters with hidden fault labels and scenario families after clustering. 1 is perfect agreement and an ARI near 0 is chance level: a difference between two values near 0 has no practical meaning.
- The results are descriptive. They do not establish a causal mechanism, and hold for this dataset, these partitions and these settings only.
- The model is unsupervised: a higher scenario than fault ARI means its latent vector describes the driving situation more than the fault.
- HDBSCAN noise is unclassified data, not an incorrect prediction.
- The spread covers training seeds, not the choice of dataset or partition.
