# Telemetry autoencoder clustering benchmark

The telemetry autoencoder is optional and was trained on development and validation rows only. Held-out evaluation rows were never used for tuning.

No improvement is claimed unless the actual metrics demonstrate it.

## Training and CPU inference

| Input | Runtime (s) | Model size (bytes) | Inference (ms/run) |
|---|---:|---:|---:|
| restricted | 9.334 | 21240 | 0.141 |
| assisted | 10.332 | 21240 | 0.094 |

## Clustering comparison

| Input | Method | AE clusters | AE noise | AE silhouette | AE fault ARI | AE scenario ARI | Engineered clusters | Engineered noise | Engineered silhouette | Engineered fault ARI | Engineered scenario ARI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| restricted | kmeans | 2 | 0.000 | 0.590 | 0.032 | 0.684 | 2 | 0.000 | 0.789 | 0.005 | 0.031 |
| restricted | hdbscan | 6 | 0.153 | 0.710 | 0.057 | 0.473 | 7 | 0.110 | 0.703 | 0.223 | 0.305 |
| assisted | kmeans | 5 | 0.000 | 0.654 | 0.063 | 0.650 | 2 | 0.000 | 0.847 | 0.005 | -0.006 |
| assisted | hdbscan | 5 | 0.031 | 0.669 | 0.045 | 0.655 | 8 | 0.135 | 0.374 | 0.174 | 0.357 |

## Interpretation

- ARI and NMI are descriptive comparisons with hidden fault labels and scenario families after clustering.
- A larger fault ARI does not establish a causal mechanism.
- HDBSCAN noise is unclassified data, not an incorrect prediction.
- If engineered-feature fault ARI is larger, engineered features performed better on that metric in this protocol.
- If telemetry-autoencoder fault ARI is larger, the result demonstrates a difference only for this dataset, partition, seed, and configuration.

- **restricted / kmeans:** actual metrics show autoencoder fault ARI 0.032 above engineered 0.005. This is a demonstrated difference for this protocol, not a causal claim.
- **restricted / hdbscan:** engineered features performed better on fault ARI (0.223 versus 0.057). Possible reasons include the engineered fault-specific residual features, the selected feature definitions, and the autoencoder prioritizing scenario dynamics rather than fault mechanisms.
- **assisted / kmeans:** actual metrics show autoencoder fault ARI 0.063 above engineered 0.005. This is a demonstrated difference for this protocol, not a causal claim.
- **assisted / hdbscan:** engineered features performed better on fault ARI (0.174 versus 0.045). Possible reasons include the engineered fault-specific residual features, the selected feature definitions, and the autoencoder prioritizing scenario dynamics rather than fault mechanisms.

The autoencoder is unsupervised. A larger scenario ARI may mean the latent representation preserved scenario-family structure, not that it found a causal fault mechanism.
