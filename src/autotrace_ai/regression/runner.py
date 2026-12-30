"""Running a regression suite against two versions of the driving software."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from autotrace_ai import __version__
from autotrace_ai.counterfactual.engine import summarise
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.interfaces.blind import SystemRunner
from autotrace_ai.regression.cases import recorded_differences
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.regression import (
    RegressionCase,
    RegressionComparison,
    RegressionReport,
    classify,
)
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion


@dataclass(frozen=True)
class SuiteOutcome:
    """The report and the runs it is based on.

    Attributes:
        report: The structured result.
        runs: Every run by identifier.
        scenarios: The scenario of every run.
    """

    report: RegressionReport
    runs: dict[str, ObservedRun]
    scenarios: dict[str, ScenarioConfig]


def suite_id(
    cases: Sequence[RegressionCase],
    candidate: SystemVersion,
    baseline: SystemVersion | None,
    simulator_version: str,
) -> str:
    """Return the identifier that follows from the cases, the versions and the software."""
    parts = (
        *(model_hash(case) for case in cases),
        candidate.system_hash(),
        "recorded" if baseline is None else baseline.system_hash(),
        simulator_version,
        __version__,
    )
    return "reg-" + sha256_hex(":".join(parts))[:12]


def run_suite(
    cases: Sequence[RegressionCase],
    candidate: SystemVersion,
    runner: SystemRunner,
    *,
    created_at_utc: datetime,
    baseline: SystemVersion | None = None,
) -> SuiteOutcome:
    """Run every case with a baseline and the candidate and classify what changed.

    Both versions run the scenario object of the case and are judged on all its
    requirements. Nothing about a case can be relaxed for one of them.

    Args:
        cases: The cases.
        candidate: Version under test, for example a corrected one.
        runner: Runs a version on a scenario.
        created_at_utc: Start of the suite, recorded in the report.
        baseline: Version to compare with; the recorded version of each case if ``None``.
    """
    identifier = suite_id(cases, candidate, baseline, runner.simulator_version)
    runs: dict[str, ObservedRun] = {}
    scenarios: dict[str, ScenarioConfig] = {}
    known: dict[tuple[str, str], str] = {}

    def run(system: SystemVersion, scenario: ScenarioConfig) -> str:
        key = (system.system_hash(), scenario.scenario_hash())
        if key not in known:
            run_id = f"{identifier}-r{len(runs):03}"
            runs[run_id] = runner.run(system, scenario, run_id=run_id)
            scenarios[run_id] = scenario
            known[key] = run_id
        return known[key]

    comparisons = []
    for case in cases:
        reference = baseline or case.recorded_system
        baseline_id, candidate_id = run(reference, case.scenario), run(candidate, case.scenario)
        problems = []
        recorded = (case.simulator_name, case.simulator_version)
        present = (runner.simulator_name, runner.simulator_version)
        if recorded != present:
            problems.append(
                f"recorded with {' '.join(recorded)}, but {' '.join(present)} is installed"
            )
        repeated = None
        if reference.system_hash() == case.recorded_system.system_hash():
            different = recorded_differences(case, runs[baseline_id])
            repeated = not different
            if different:
                problems.append(
                    f"{reference.name} did not repeat the recorded behaviour: "
                    f"{'; '.join(different)}"
                )
        problems += [f"{r}: {runs[r].error}" for r in (baseline_id, candidate_id) if runs[r].error]
        before = summarise(baseline_id, runs[baseline_id])
        after = summarise(candidate_id, runs[candidate_id])
        comparisons.append(
            RegressionComparison(
                case_name=case.name,
                case_kind=case.kind,
                scenario_hash=case.scenario_hash,
                relevant_requirement_ids=case.relevant_requirement_ids,
                baseline_system=reference,
                candidate_system=candidate,
                baseline=before,
                candidate=after,
                recorded_behaviour_repeated=repeated,
                problems=tuple(problems),
                outcome=classify(before, after, problems),
            )
        )
    report = RegressionReport(
        report_id=identifier,
        created_at_utc=created_at_utc,
        simulator_name=runner.simulator_name,
        simulator_version=runner.simulator_version,
        autotrace_version=__version__,
        simulations_used=len(runs),
        comparisons=tuple(comparisons),
    )
    return SuiteOutcome(report, runs, scenarios)
