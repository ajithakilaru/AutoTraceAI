"""Read access to stored results for the pages.

Cached values are keyed by the size and modification time of the files they come from, so a
new result is visible on the next rerun and an old one is never shown in its place.
"""

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd
import streamlit as st
from pydantic import BaseModel, ValidationError

from autotrace_ai.schemas.agent import AgentRecord
from autotrace_ai.schemas.clustering import ClusteringResult
from autotrace_ai.schemas.failure import FailureSignature
from autotrace_ai.schemas.investigation import InvestigationResult
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.minimization import MinimizationResult
from autotrace_ai.schemas.regression import RegressionReport
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.schemas.telemetry import SimulationResult
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

CATALOG_LOCK: Final = threading.RLock()
"""Held while a catalog is open. DuckDB refuses to write a file that is open for reading."""

Fingerprint = tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class StoreInfo:
    """A store that can be browsed."""

    label: str
    root: Path
    note: str
    sample: bool = False
    lab: bool = False


@dataclass(frozen=True)
class Workspace:
    """Where the dashboard finds and puts its files."""

    root: Path
    data: Path

    @classmethod
    def from_environment(cls) -> "Workspace":
        """Use the working directory and its ``data`` folder, unless the environment differs.

        ``AUTOTRACE_ROOT`` names the project folder, ``AUTOTRACE_DATA`` the results folder.
        """
        root = Path(os.environ.get("AUTOTRACE_ROOT") or Path.cwd())
        return cls(root, Path(os.environ.get("AUTOTRACE_DATA") or root / "data"))

    @property
    def lab_dir(self) -> Path:
        """Store of laboratory runs."""
        return self.data / "lab"

    @property
    def scenarios_dir(self) -> Path:
        """Scenarios saved in the scenario manager."""
        return self.data / "scenarios"

    @property
    def investigations_dir(self) -> Path:
        """Results of counterfactual investigations."""
        return self.data / "investigations"

    @property
    def minimizations_dir(self) -> Path:
        """Results of scenario minimizations."""
        return self.data / "minimizations"

    @property
    def regression_dir(self) -> Path:
        """Results of regression suites."""
        return self.data / "regression"

    @property
    def agent_dir(self) -> Path:
        """Records of the investigation agent."""
        return self.data / "agent"

    @property
    def cases_dir(self) -> Path:
        """Definitions of the regression cases."""
        return self.root / "regression" / "cases"

    def stores(self) -> list[StoreInfo]:
        """Return the stores that exist, the main one first."""
        known = [
            StoreInfo("Experiment store", self.data / "store", "Generated datasets"),
            StoreInfo(
                "Sample data",
                self.root / "datasets" / "sample",
                "Sample data: a small committed dataset of real simulation runs",
                sample=True,
            ),
            StoreInfo(
                "Laboratory runs",
                self.lab_dir,
                "Runs made in the Simulation Lab, without injected faults",
                lab=True,
            ),
        ]
        return [s for s in known if StoreLayout(s.root).public_catalog.is_file()]


def fingerprint(*paths: Path) -> Fingerprint:
    """Return what identifies the present content of files; a missing file is left out."""
    found = []
    for path in paths:
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        found.append((str(path), info.st_mtime_ns, info.st_size))
    return tuple(found)


def catalog_stamp(root: Path) -> Fingerprint:
    """Return the fingerprint of a store's public catalog."""
    catalog = StoreLayout(root).public_catalog
    return fingerprint(catalog, catalog.with_name(catalog.name + ".wal"))


# Runs.


@st.cache_data(show_spinner="Reading the run catalog", max_entries=8)
def _run_index(root: Path, stamp: Fingerprint) -> pd.DataFrame:
    with CATALOG_LOCK, PublicStore(root, read_only=True) as store:
        frame = pd.DataFrame(store.run_index())
    if frame.empty:
        return frame
    frame["violated_requirement_ids"] = [
        ", ".join(v) if isinstance(v, (list, tuple)) else "" for v in frame.violated_requirement_ids
    ]
    frame["created_at_utc"] = pd.to_datetime(frame["created_at_utc"], utc=True, format="ISO8601")
    return frame


def run_index(root: Path) -> pd.DataFrame:
    """Return one row per stored run."""
    return _run_index(root, catalog_stamp(root))


@dataclass(frozen=True)
class RunRecord:
    """The public record of a stored run."""

    run_id: str
    scenario: ScenarioConfig
    result: SimulationResult | None
    signature: FailureSignature | None
    verdict: str


@st.cache_data(show_spinner="Reading telemetry", max_entries=64)
def _run_record(root: Path, run_id: str, stamp: Fingerprint) -> RunRecord:
    with CATALOG_LOCK, PublicStore(root, read_only=True) as store:
        row = store.run_row(run_id)
        return RunRecord(
            run_id=run_id,
            scenario=store.load_scenario(row["scenario_hash"]),
            result=store.load_result(run_id),
            signature=store.load_signature(run_id),
            verdict=str(row["verdict"]),
        )


def run_record(root: Path, run_id: str) -> RunRecord:
    """Return a stored run.

    Raises:
        KeyError: If the run is not recorded.
    """
    return _run_record(root, run_id, catalog_stamp(root))


def telemetry_frame(result: SimulationResult) -> pd.DataFrame:
    """Return the public telemetry as a table with one row per control step."""
    rows = []
    for sample in result.samples:
        status = sample.controller_status
        rows.append(
            {
                "time_s": sample.time_s,
                "speed_mps": sample.ego.speed_mps,
                "acceleration_mps2": sample.ego.acceleration_mps2,
                "commanded_acceleration_mps2": sample.action.acceleration_mps2,
                "observed_distance_m": sample.observation.lead_distance_m,
                "observed_relative_speed_mps": sample.observation.lead_relative_speed_mps,
                "perceived_ttc_s": None if status is None else status.perceived_ttc_s,
                "controller_state": None if status is None else status.state.value,
                "aeb_active": None if status is None else status.aeb_active,
            }
        )
    numbers = [name for name in rows[0] if name.endswith(("_s", "_mps", "_mps2", "_m"))]
    frame = pd.DataFrame(rows)
    frame[numbers] = frame[numbers].astype(float)
    return frame


# Stored results.

_MODELS: Final[dict[str, type[BaseModel]]] = {
    "investigation.json": InvestigationResult,
    "minimization.json": MinimizationResult,
    "regression.json": RegressionReport,
    "agent_record.json": AgentRecord,
}


@dataclass(frozen=True)
class Saved:
    """A stored result and where it is."""

    root: Path
    record: Any

    @property
    def report_path(self) -> Path:
        """The Markdown report next to the record."""
        return StoreLayout(self.root).public_dir / "report.md"


@st.cache_data(show_spinner=False, max_entries=500)
def _load(path: Path, stamp: Fingerprint, filename: str) -> BaseModel | None:
    try:
        return load_json(path, _MODELS[filename])
    except (ValidationError, FileNotFoundError):
        return None


def _saved(folder: Path, filename: str) -> tuple[list[Saved], int]:
    """Return the valid results below a folder, newest first, and the number of unreadable ones."""
    found, unreadable = [], 0
    for path in folder.rglob(filename) if folder.is_dir() else ():
        if path.parent.name != "public":
            continue  # the ground-truth half uses the same file names
        record = _load(path, fingerprint(path), filename)
        if record is None:
            unreadable += 1
        else:
            found.append(Saved(path.parent.parent, record))
    found.sort(key=lambda s: s.record.created_at_utc, reverse=True)
    return found, unreadable


def saved_results(folder: Path, filename: str) -> list[Saved]:
    """Return the stored results below a folder, newest first.

    A file that cannot be read or does not validate is not shown; the page says so.
    """
    found, unreadable = _saved(folder, filename)
    if unreadable:
        st.warning(
            f"{unreadable} stored result(s) in {folder.name} could not be validated and are "
            "not shown.",
            icon=":material/warning:",
        )
    return found


# Clusterings.


@dataclass(frozen=True)
class ClusteringEntry:
    """A stored clustering from public features."""

    label: str
    dataset: str
    result: ClusteringResult


@st.cache_data(show_spinner="Reading clusterings", max_entries=8)
def _clusterings(root: Path, stamp: Fingerprint) -> tuple[list[ClusteringEntry], list[str]]:
    entries, outdated = [], []
    for file, _, _ in stamp:
        path = Path(file)
        family = path.parent.parent.name
        try:
            result = load_json(path, ClusteringResult)
        except ValidationError:
            outdated.append(f"{family}/{path.parent.name}/{path.name}")
            continue
        name = {"kmeans": "K-Means", "hdbscan": "HDBSCAN"}[result.metadata.method.value]
        source = "autoencoder embedding" if family == "autoencoder" else "engineered features"
        entries.append(ClusteringEntry(f"{name}, {source}", path.parent.name, result))
    return entries, outdated


def clusterings(root: Path) -> tuple[list[ClusteringEntry], list[str]]:
    """Return the clusterings in the public half of a store, and the files of an older format."""
    public = StoreLayout(root).public_dir
    paths = [
        path
        for family in ("clustering", "autoencoder")
        for path in sorted((public / family).glob("*/restricted-*.json"))
        if re.fullmatch(r"restricted-(kmeans|hdbscan)", path.stem)
    ]
    return _clusterings(root, fingerprint(*paths))


# Configuration files.


def scenario_files(workspace: Workspace) -> dict[str, Path]:
    """Return the scenario files by label: the project's examples, then the user's."""
    files = {
        f"{p.stem} (project)": p
        for p in sorted((workspace.root / "configs" / "scenarios").glob("*.json"))
    }
    saved = sorted(workspace.scenarios_dir.glob("*.json"))
    return files | {f"{p.stem} (saved)": p for p in saved}


def systems(workspace: Workspace) -> list[SystemVersion]:
    """Return the versions of the driving software."""
    folder = workspace.root / "configs" / "systems"
    return [load_json(path, SystemVersion) for path in sorted(folder.glob("*.json"))]
