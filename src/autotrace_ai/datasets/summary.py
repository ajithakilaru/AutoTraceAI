"""Summary statistics of a stored dataset, and runtime and storage estimates.

The summary reads both halves of the store, so it reports fault distributions and is
ground truth: an operator report, not an input for blind diagnosis. Every number comes
from the stored records; the estimates scale the measured mean wall time and storage
per run linearly. The per-run wall time covers simulation, evaluation and writing the
run's files and public records; planning a dataset and the final catalog commit of each
run are not in it, so a ``generate-dataset`` call takes somewhat longer.
"""

import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from autotrace_ai.ground_truth.dataset import PlanStatus, RunRole
from autotrace_ai.hashing import model_hash
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore

ESTIMATE_SIZES: Final = (1_000, 10_000)
"""Run counts for which time and storage are extrapolated."""


@dataclass
class DatasetSummary:
    """Counts, distributions, runtime and storage of one dataset.

    Counts are of distinct runs. ``by_*`` mappings count runs; verdict mappings map a
    group to a ``Counter`` of verdicts.
    """

    dataset: str
    seed: int
    config_hash: str
    planned: int
    completed: int
    failed_simulations: int
    pending: int
    reused: int
    base_scenarios: int
    variants: int
    pairs: int
    by_role: Counter[str] = field(default_factory=Counter)
    by_scenario_type: Counter[str] = field(default_factory=Counter)
    by_fault: Counter[str] = field(default_factory=Counter)
    verdicts: Counter[str] = field(default_factory=Counter)
    verdicts_by_fault: dict[str, Counter[str]] = field(default_factory=dict)
    verdicts_by_scenario_type: dict[str, Counter[str]] = field(default_factory=dict)
    collisions_by_fault: Counter[str] = field(default_factory=Counter)
    failure_modes: Counter[str] = field(default_factory=Counter)
    invalid_runs: dict[str, str] = field(default_factory=dict)
    severity_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    partition_bases: Counter[str] = field(default_factory=Counter)
    partition_runs: Counter[str] = field(default_factory=Counter)
    partition_types: dict[str, Counter[str]] = field(default_factory=dict)
    run_wall_times_s: list[float] = field(default_factory=list)
    public_bytes: int = 0
    private_bytes: int = 0
    run_file_bytes: int = 0

    @property
    def mean_run_time_s(self) -> float | None:
        """Mean wall time of one run (simulation and evaluation), or ``None``."""
        times = self.run_wall_times_s
        return statistics.fmean(times) if times else None

    @property
    def bytes_per_run(self) -> float | None:
        """Mean Parquet bytes of one run, both halves together, or ``None``."""
        runs = self.completed
        return self.run_file_bytes / runs if runs else None


def _fault_label(fault_type: str, code: str) -> str:
    return f"{code} {fault_type}"


def _directory_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def summarize(root: Path, dataset: str) -> DatasetSummary:
    """Return the summary of dataset ``dataset`` in the store at ``root``.

    Raises:
        KeyError: If the dataset is not recorded.
    """
    with (
        PublicStore(root, read_only=True) as public,
        GroundTruthStore(root, read_only=True) as private,
    ):
        config = private.dataset_config(dataset)
        if config is None:
            raise KeyError(dataset)
        entries = private.plan(dataset)
        partition_of = public.partitions(dataset)
        summary = DatasetSummary(
            dataset=dataset,
            seed=config.seed,
            config_hash=model_hash(config),
            planned=len(entries),
            completed=sum(e.status is PlanStatus.COMPLETED for e in entries),
            failed_simulations=sum(e.status is PlanStatus.FAILED for e in entries),
            pending=sum(e.status is PlanStatus.PENDING for e in entries),
            reused=sum(e.reused for e in entries),
            base_scenarios=len({e.base_scenario_id for e in entries}),
            variants=len({(e.base_scenario_id, e.variant_index) for e in entries}),
            pairs=len(private.pairs(dataset)),
        )
        severities: dict[str, list[float]] = {}
        for entry in entries:
            scenario_type = public.load_base_scenario(entry.base_scenario_id).scenario_type.value
            fault = entry.fault
            fault_name = _fault_label(fault.fault_type.value, fault.fault_type.code)
            summary.by_role[entry.role.value] += 1
            summary.by_scenario_type[scenario_type] += 1
            if entry.role is RunRole.FAULTY:
                summary.by_fault[fault_name] += 1
                severity = fault.delay_s if fault.delay_s is not None else fault.bias_m
                if severity is not None:
                    severities.setdefault(fault_name, []).append(severity)
            partition = partition_of[entry.base_scenario_id].value
            summary.partition_runs[partition] += 1
            summary.partition_types.setdefault(partition, Counter())[scenario_type] += 1
            if entry.status is PlanStatus.PENDING:
                continue
            evaluation = private.load_evaluation(entry.run_id)
            verdict = evaluation.verdict.value
            group = "nominal" if entry.role is RunRole.NOMINAL else fault_name
            if entry.role is RunRole.RESTORED:
                group = f"{fault_name}, restored"
            summary.verdicts[verdict] += 1
            summary.verdicts_by_fault.setdefault(group, Counter())[verdict] += 1
            summary.verdicts_by_scenario_type.setdefault(scenario_type, Counter())[verdict] += 1
            if evaluation.metrics is not None and evaluation.metrics.collision:
                summary.collisions_by_fault[group] += 1
            signature = public.load_signature(entry.run_id)
            if signature is not None:
                summary.failure_modes[signature.failure_mode.value] += 1
            if verdict == "invalid":
                summary.invalid_runs[entry.run_id] = "; ".join(evaluation.invalid_reasons)
            record = private.record(entry.run_id)
            if not entry.reused:
                summary.run_wall_times_s.append(float(record["wall_time_s"]))
            for key in ("telemetry_table_path", "trace_path", "signals_path"):
                if record[key] is not None:
                    summary.run_file_bytes += private.layout.resolve(record[key]).stat().st_size
            path = public.run_row(entry.run_id)["telemetry_path"]
            if path is not None:
                summary.run_file_bytes += public.layout.resolve(path).stat().st_size
        summary.severity_ranges = {k: (min(v), max(v)) for k, v in sorted(severities.items())}
        for partition in partition_of.values():
            summary.partition_bases[partition.value] += 1
        summary.public_bytes = _directory_bytes(public.layout.public_dir)
        summary.private_bytes = _directory_bytes(private.layout.private_dir)
    return summary


def _counter(counter: Counter[str]) -> str:
    return ", ".join(f"{key} {value}" for key, value in sorted(counter.items())) or "none"


def _megabytes(size: float) -> str:
    return f"{size / 1_000_000:.2f} MB"


def format_summary(summary: DatasetSummary) -> str:
    """Return the summary as plain text."""
    lines = [
        f"dataset          : {summary.dataset} (seed {summary.seed}, "
        f"recipe hash {summary.config_hash[:16]})",
        f"runs             : {summary.planned} planned, {summary.completed} completed, "
        f"{summary.failed_simulations} simulation failures, {summary.pending} pending, "
        f"{summary.reused} re-used from the store",
        f"structure        : {summary.base_scenarios} base scenarios, {summary.variants} "
        f"variants, {summary.pairs} nominal/fault pairs",
        f"runs by role     : {_counter(summary.by_role)}",
        f"runs by type     : {_counter(summary.by_scenario_type)}",
        f"faulty runs      : {_counter(summary.by_fault)}",
    ]
    lines += [
        f"  severity       : {name}: {low:g} to {high:g} {'m' if 'bias' in name else 's'}"
        for name, (low, high) in summary.severity_ranges.items()
    ]
    lines += [
        f"verdicts         : {_counter(summary.verdicts)}",
        "verdicts by fault:",
        *(
            f"  {group:<46}: {_counter(c)}"
            for group, c in sorted(summary.verdicts_by_fault.items())
        ),
        "verdicts by type :",
        *(
            f"  {group:<46}: {_counter(c)}"
            for group, c in sorted(summary.verdicts_by_scenario_type.items())
        ),
        f"collisions       : {_counter(summary.collisions_by_fault)}",
        f"failure modes    : {_counter(summary.failure_modes)}",
        f"invalid runs     : {len(summary.invalid_runs)}",
        *(f"  {run_id}: {reason}" for run_id, reason in sorted(summary.invalid_runs.items())),
        "partitions       :",
        *(
            f"  {name:<12}: {summary.partition_bases[name]} base scenarios, "
            f"{summary.partition_runs[name]} runs "
            f"({_counter(summary.partition_types.get(name, Counter()))})"
            for name in ("development", "validation", "evaluation")
        ),
    ]
    mean = summary.mean_run_time_s
    times = summary.run_wall_times_s
    if mean is not None:
        lines += [
            f"runtime          : {sum(times):.1f} s over {len(times)} executed runs; per run "
            f"mean {mean:.2f} s, median {statistics.median(times):.2f} s, max {max(times):.2f} s",
        ]
    per_run = summary.bytes_per_run
    lines += [
        f"storage          : public {_megabytes(summary.public_bytes)}, ground truth "
        f"{_megabytes(summary.private_bytes)}"
        + ("" if per_run is None else f"; run files {per_run / 1000:.1f} kB per run"),
    ]
    if mean is not None and per_run is not None:
        for size in ESTIMATE_SIZES:
            lines.append(
                f"estimate {size:>6,} : {mean * size / 60:.0f} min of run time on this machine, "
                f"{_megabytes(per_run * size)} of run files (linear extrapolation; planning, "
                "catalog commits and catalog growth come on top)"
            )
    return "\n".join(lines)
