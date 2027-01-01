"""Markdown report of the release evaluation. It only formats stored section results."""

from collections.abc import Mapping, Sequence
from typing import Any

from autotrace_ai.benchmarks.release import BUDGETS, SECTIONS


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
        "",
    ]


def _determinism(r: Mapping[str, Any]) -> list[str]:
    lines = [
        f"{r['identical']} of {r['runs']} runs gave the same telemetry, verdict and metrics in two "
        "separate processes. The runs are every example scenario with every example fault. The "
        "comparison leaves out one field, the time stamp of the run.",
        "",
        f"Digest over all runs: `{r['digest']}`",
        "",
    ]
    return lines + [f"- Different: {name}" for name in r["different"]]


def _datasets(r: Mapping[str, Any]) -> list[str]:
    rows = [
        (
            part,
            f"`{d['name']}`",
            d["seed"],
            d["runs"],
            ", ".join(f"{k} {v}" for k, v in d["verdicts"].items()),
            ", ".join(f"{k} {v}" for k, v in d["failures_per_type"].items()),
            ", ".join(d["package_versions"]),
        )
        for part, d in (("training", r["training"]), ("test", r["test"]))
    ]
    header = ("Use", "Dataset", "Seed", "Runs", "Verdicts", "Failures per type", "Version")
    shared = ", ".join(f"`{name}` {count}" for name, count in r["shared_scenarios"].items())
    return [
        *_table(header, rows),
        f"- Test scenarios that also occur in another recipe of the project: {shared}.",
        f"- Of {r['training_groups']} groups of related training scenarios, "
        f"{r['groups_in_two_partitions']} are in more than one partition.",
        f"- Recipe hashes: training `{r['training']['config_hash']}`, "
        f"test `{r['test']['config_hash']}`.",
        "",
    ]


def _clustering(r: Mapping[str, Any]) -> list[str]:
    rows = [
        (
            x["features"],
            x["method"],
            x["run_count"],
            x["cluster_count"],
            _percent(x["noise_rate"]),
            _number(x["silhouette"]),
            _number(x["fault_ari"]),
            _number(x["fault_nmi"]),
            _number(x["fault_purity"]),
            _number(x["scenario_ari"]),
            _number(x["cluster_stability"]),
        )
        for x in r["results"]
    ]
    header = (
        *("Features", "Method", "Failures", "Clusters", "Noise", "Silhouette", "Fault ARI"),
        *("Fault NMI", "Fault purity", "Scenario ARI", "Stability"),
    )
    return [
        *_table(header, rows),
        "Settings were selected on development and validation failures. K-Means predicts the test "
        "failures. HDBSCAN cannot predict, so it clusters them together with the others; its "
        "settings, but not its clusters, are independent of the test data. An adjusted Rand index "
        "(ARI) of 0 is chance and 1 is perfect agreement.",
        "",
    ]


def _diagnosis(r: Mapping[str, Any]) -> list[str]:
    rows = [
        (
            method,
            scope,
            s["run_count"],
            _percent(s["top1"]),
            " to ".join(_percent(v) for v in s["top1_interval"]),
            _percent(s["balanced_accuracy"]),
            _percent(s["top2"]),
        )
        for method, scopes in r["methods"].items()
        for scope, s in scopes.items()
    ]
    header = (
        *("Method", "Failures", "Number", "First hypothesis correct", "95% interval"),
        *("Balanced accuracy", "In first two"),
    )
    return [
        f"Trained on {r['training_failures']} development failures, model `{r['model_hash']}`.",
        "",
        *_table(header, rows),
    ]


def _strategies(r: Mapping[str, Any]) -> list[str]:
    rows = [
        (
            f"`{name}`",
            f"{s['mean_tests']:.2f} ({s['interval'][0]:.2f} to {s['interval'][1]:.2f})",
            *(
                "{} ({} to {})".format(*map(_percent, s["explained_within"][str(b)]))
                for b in BUDGETS
            ),
        )
        for name, s in r["strategies"].items()
    ]
    mean, low, high = r["ml_outcome_minus_reference"]
    live = r["live"]
    return [
        f"{r['failures']} failures out of {r['runs']} fresh runs. Every strategy gets the same "
        "failures and the same number of simulations, the reproduction of the failure included. "
        "The columns show the share of failures with a supported finding within that budget, with "
        "95% intervals.",
        "",
        *_table(("Strategy", "Mean tests", *(f"Budget {b}" for b in BUDGETS)), rows),
        f"- `ml_outcome` against the best rule on development data, `{r['reference']}`: "
        f"{mean:+.2f} tests per failure (95% interval {low:+.2f} to {high:+.2f}).",
        "- `best_possible` knows the answer. It is a bound, not a strategy.",
        "- The table replays the order of tests on recorded outcomes. As a check, the engine "
        f"itself ran {live['failures']} failures with each budget: {live['agreed']} of "
        f"{live['compared']} results agree, and {live['over_budget']} exceeded the budget.",
        "",
    ]


def _minimization(r: Mapping[str, Any]) -> list[str]:
    cases = r["cases"]
    rows = []
    for kind in [*sorted({c["scenario_type"] for c in cases}), "all"]:
        own = [c for c in cases if kind in (c["scenario_type"], "all")]
        rows.append(
            (
                kind,
                len(own),
                sum(c["independently_preserved"] for c in own),
                sum(c["status"] == "one_minimal" for c in own),
                f"{sum(c['before'] for c in own) / len(own):.1f} to "
                f"{sum(c['after'] for c in own) / len(own):.1f}",
                f"{sum(c['reduction_percent'] for c in own) / len(own):.0f}%",
                f"{sum(c['simulations'] for c in own) / len(own):.1f}",
            )
        )
    header = (
        *("Scenario type", "Failures", "Same failure again", "1-minimal"),
        *("Mean complexity", "Mean reduction", "Mean simulations"),
    )
    wrong = [c["case"] for c in cases if c["claimed_preserved"] != c["independently_preserved"]]
    return [
        "Fresh failures, each from another base scenario, with six added background vehicles and "
        f"at most {r['budget']} simulations. The added vehicles drive in lanes that the ego never "
        "uses, so removing them is an easy task by construction. *Same failure again* counts "
        "results that were read back from JSON and simulated in a new simulator with the same "
        "failure mode, violated requirements and vehicle.",
        "",
        *_table(header, rows),
        "Cases where the claim of the minimizer and this check differ: "
        f"{', '.join(wrong) or 'none'}.",
        "",
    ]


def _agent(r: Mapping[str, Any]) -> list[str]:
    rows = [
        (
            f"`{name}`",
            f"{s['passed']} of {s['questions']}",
            _percent(s["tool_selection_accuracy"]),
            _percent(s["citation_accuracy"]),
            _percent(s["numerical_consistency"]),
            _percent(s["unsupported_finding_rate"]),
            _percent(s["budget_compliance"]),
        )
        for name, s in r["question_sets"].items()
    ]
    header = (
        *("Questions", "All expectations met", "Tool selection", "Citations valid"),
        *("Numbers consistent", "Unsupported claims", "Within budget"),
    )
    return [
        "Fixed rules, without a language model. The rules were corrected after the first run of "
        "`evaluation_v1`, so its score is not independent. The paraphrases were never used to "
        "improve them.",
        "",
        *_table(header, rows),
        f"Regression suite with `acc_v1_2`: {r['regression']['satisfied']} of "
        f"{r['regression']['cases']} cases satisfied.",
        "",
    ]


def _performance(r: Mapping[str, Any]) -> list[str]:
    def spread(name: str, digits: int = 2) -> str:
        s = r[name]
        return f"{s['median']:.{digits}f} ({s['p5']:.{digits}f} to {s['p95']:.{digits}f})"

    h, memory = r["hardware"], r["peak_memory_mb"]
    rows = [
        ("One simulation with its verdict, s", spread("simulation_s", 3)),
        ("Simulated seconds per second", spread("simulated_seconds_per_second", 0)),
        ("One counterfactual investigation, s", spread("investigation_s")),
        ("Simulations per investigation", spread("investigation_simulations", 0)),
        ("One minimization, s", spread("minimization_s")),
        ("Feature extraction per run, ms", f"{r['feature_extraction_ms_per_run']:.1f}"),
        ("Diagnosis model per run, ms", f"{r['model_inference_ms_per_run']:.4f}"),
        ("Training the diagnosis model, s", f"{r['model_training_s']:.1f}"),
        ("Peak memory after loading, MB", f"{memory['start']:.0f}"),
        ("Peak memory after simulations, MB", f"{memory['after_simulations']:.0f}"),
        ("Peak memory after learning, MB", f"{memory['after_learning']:.0f}"),
    ]
    return [
        f"{h['processor']}, {h['logical_cpus']} logical CPUs, {h['system']}, Python {h['python']}. "
        f"One process. Medians over {r['simulations']} simulations and {r['failures_timed']} "
        "failures, with the 5th to 95th percentile.",
        "",
        *_table(("Measure", "Result"), rows),
    ]


_RENDER = {
    "determinism": ("Reproducibility", _determinism),
    "datasets": ("Data", _datasets),
    "clustering": ("Failure clustering", _clustering),
    "diagnosis": ("Blind diagnosis", _diagnosis),
    "strategies": ("Counterfactual strategies with equal budgets", _strategies),
    "minimization": ("Scenario minimization", _minimization),
    "agent": ("Investigation agent", _agent),
    "performance": ("Runtime and memory", _performance),
}


def render_report(results: Mapping[str, Mapping[str, Any]], *, command: str) -> str:
    """Return the report. Sections without a result are named as not run."""
    lines = [
        "# Release evaluation",
        "",
        "Generated file; every number was measured by the command below. The test dataset is new "
        "and was not used to train, select or tune anything.",
        "",
        f"Command: `{command}`",
        "",
    ]
    if results:
        key = next(iter(results.values()))["key"]
        lines += [
            f"Package {key['package_version']}, HighwayEnv {key['simulator_version']}.",
            "",
        ]
    for name in SECTIONS:
        title, render = _RENDER[name]
        lines += [f"## {title}", ""]
        if name in results:
            lines += render(results[name]["result"])
            lines += [f"Wall time: {results[name]['wall_time_s']:.0f} s.", ""]
        else:
            lines += ["**Not run.**", ""]
    return "\n".join(lines).rstrip() + "\n"
