"""Where a store keeps its files.

A store is a directory with two halves that never share a file::

    <root>/
        public/                       readable by blind diagnosis
            catalog.duckdb            scenarios, runs, signatures, datasets, investigations
            telemetry/<run_id>.parquet    public telemetry, one row per control step
            manifests/<dataset>.json  public dataset manifests
        ground_truth/                 execution layer and offline scoring only
            ground_truth.duckdb       fault labels, safety evaluations, plans, pairs
            telemetry/<run_id>.parquet    telemetry table: true and observed signals
            traces/<run_id>.parquet   true state of every vehicle per control step
            signals/<run_id>.parquet  true and perceived observation, commanded and applied action
            manifests/<dataset>.json  dataset recipes and result digests

The public half can be copied or shared alone. Paths stored in the catalogs are
relative to the store root and use forward slashes, so a store can be moved between
machines and operating systems.
"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class StoreLayout:
    """The paths of a store rooted at ``root``."""

    root: Path

    @property
    def public_dir(self) -> Path:
        """Directory of the public half."""
        return self.root / "public"

    @property
    def private_dir(self) -> Path:
        """Directory of the ground-truth half."""
        return self.root / "ground_truth"

    @property
    def public_catalog(self) -> Path:
        """DuckDB catalog of public records."""
        return self.public_dir / "catalog.duckdb"

    @property
    def private_catalog(self) -> Path:
        """DuckDB catalog of ground-truth records."""
        return self.private_dir / "ground_truth.duckdb"

    @staticmethod
    def public_telemetry(run_id: str) -> PurePosixPath:
        """Relative path of a run's public telemetry."""
        return PurePosixPath("public", "telemetry", f"{run_id}.parquet")

    @staticmethod
    def private_telemetry(run_id: str) -> PurePosixPath:
        """Relative path of a run's telemetry table."""
        return PurePosixPath("ground_truth", "telemetry", f"{run_id}.parquet")

    @staticmethod
    def trace(run_id: str) -> PurePosixPath:
        """Relative path of a run's true-state trace."""
        return PurePosixPath("ground_truth", "traces", f"{run_id}.parquet")

    @staticmethod
    def signals(run_id: str) -> PurePosixPath:
        """Relative path of a run's signal trace."""
        return PurePosixPath("ground_truth", "signals", f"{run_id}.parquet")

    def public_manifest(self, dataset: str) -> Path:
        """Public manifest file of a dataset."""
        return self.public_dir / "manifests" / f"{dataset}.json"

    def private_manifest(self, dataset: str) -> Path:
        """Private record file of a dataset."""
        return self.private_dir / "manifests" / f"{dataset}.json"

    def resolve(self, relative: str | PurePosixPath) -> Path:
        """Return the absolute path of a path stored relative to the root."""
        return self.root.joinpath(*PurePosixPath(relative).parts)
