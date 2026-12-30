"""Public schemas for unsupervised failure clustering."""

from enum import StrEnum
from typing import Literal

from pydantic import Field

from autotrace_ai.schemas.base import StrictModel


class ClusteringMethod(StrEnum):
    """Unsupervised clustering algorithm."""

    KMEANS = "kmeans"
    HDBSCAN = "hdbscan"


class ClusteringFeatureSet(StrEnum):
    """Feature set used for clustering."""

    RESTRICTED = "restricted"
    ASSISTED = "assisted"


class ClusteringConfig(StrictModel):
    """Parameter candidates and settings for clustering."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    pca_components: tuple[int, ...] = Field(
        default=(2, 3, 5, 8),
        min_length=1,
        description="PCA dimensions considered during parameter selection.",
    )
    kmeans_k: tuple[int, ...] = Field(
        default=(2, 3, 4, 5, 6),
        min_length=1,
        description="K-Means cluster counts considered during selection.",
    )
    hdbscan_min_cluster_size: tuple[int, ...] = Field(
        default=(3, 5, 8, 10),
        min_length=1,
        description="HDBSCAN minimum cluster sizes considered during selection.",
    )
    hdbscan_min_samples: tuple[int | None, ...] = Field(
        default=(None, 1, 2, 3),
        min_length=1,
        description="HDBSCAN minimum-sample candidates; None uses the default.",
    )
    stability_repeats: int = Field(
        default=10, ge=2, le=100, description="Bootstrap or seed repeats for stability."
    )
    random_seed: int = Field(default=0, ge=0, description="Seed for reproducible selection.")


class ClusterProfile(StrictModel):
    """Summary of one cluster."""

    cluster_id: int = Field(description="Cluster identifier; -1 denotes HDBSCAN noise.")
    run_count: int = Field(ge=0, description="Runs assigned to the cluster.")
    noise: bool = Field(description="Whether this profile represents unclassified noise.")
    representative_run_id: str = Field(
        min_length=1, description="Run nearest the cluster centre in PCA space."
    )
    feature_mean: dict[str, float] = Field(
        description="Mean of each original feature for runs assigned to the cluster."
    )


class ClusteringAssignment(StrictModel):
    """One failed run's clustering assignment."""

    run_id: str = Field(min_length=1, description="Opaque run identifier.")
    cluster_id: int = Field(description="Cluster identifier; -1 denotes HDBSCAN noise.")
    noise: bool = Field(description="Whether the run is unclassified noise.")
    pca_coordinates: tuple[float, ...] = Field(
        min_length=2,
        description="Position in the PCA space the clustering ran in, largest variance first.",
    )


class ClusteringModelMetadata(StrictModel):
    """How one clustering model was fitted and selected."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    dataset: str = Field(min_length=1, description="Dataset that was clustered.")
    feature_set: ClusteringFeatureSet = Field(description="Feature set used.")
    method: ClusteringMethod = Field(description="Clustering algorithm.")
    config: ClusteringConfig = Field(description="Selection settings.")
    selected_parameters: dict[str, int | float | str | None] = Field(
        description="Selected PCA and algorithm parameters."
    )
    preprocessing_fitted_run_ids: tuple[str, ...] = Field(
        description="Development run identifiers used to fit preprocessing."
    )
    fitted_run_ids: tuple[str, ...] = Field(
        description="Run identifiers used to fit the clustering model."
    )
    evaluation_run_ids: tuple[str, ...] = Field(
        description="Held-out run identifiers assigned during final evaluation."
    )
    explained_variance_ratio: tuple[float, ...] = Field(
        description="PCA explained variance ratios."
    )
    software_versions: dict[str, str] = Field(
        description="Python package versions used for clustering."
    )


class ClusteringResult(StrictModel):
    """Stored clustering result and model metadata."""

    schema_version: Literal[2] = Field(default=2, description="Schema version.")
    metadata: ClusteringModelMetadata = Field(description="Model metadata.")
    assignments: tuple[ClusteringAssignment, ...] = Field(description="Assignments of failed runs.")
    profiles: tuple[ClusterProfile, ...] = Field(description="Cluster profiles.")
