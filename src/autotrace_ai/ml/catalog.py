"""Render ``docs/feature_catalog.md`` from the feature registry.

Run ``uv run python -m autotrace_ai.ml.catalog`` after changing a feature; a test
fails while the document is stale.
"""

from pathlib import Path
from typing import Final

from autotrace_ai.ml.features import FEATURES, Availability, FeatureConfig, FeatureSet
from autotrace_ai.ml.pipeline import FEATURE_PIPELINE_VERSION, spec_hash

CATALOG_PATH: Final = Path("docs") / "feature_catalog.md"

AVAILABILITY_TEXT: Final = {
    Availability.ON_VEHICLE: "yes: on-board log",
    Availability.SCRIPTED_SCENARIO: "proving ground only: needs scripted event times",
    Availability.SIMULATION_ONLY: "no: simulation only",
}

SET_TEXT: Final = {
    FeatureSet.RESTRICTED: (
        "Restricted diagnostic features",
        "Computed from the public telemetry (measured ego motion, observation, command, "
        "controller status) and the public scenario script. Input of blind diagnosis. "
        "Stored in the public half of a store.",
    ),
    FeatureSet.ASSISTED: (
        "Simulator-assisted features",
        "Computed with the simulator's true kinematics. An upper-bound reference only, "
        "never a diagnostic input. Stored in the ground-truth half of a store.",
    ),
}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render() -> str:
    """Return the catalog as Markdown."""
    config = FeatureConfig()
    lines = [
        "# Feature catalog",
        "",
        "Generated from `autotrace_ai.ml.features.FEATURES` by "
        "`uv run python -m autotrace_ai.ml.catalog`. Do not edit by hand. Design, "
        "leakage rules and measured findings: [features.md](features.md).",
        "",
        f"Pipeline version: `{FEATURE_PIPELINE_VERSION}`. Specification hashes with the "
        "default settings:",
        "",
    ]
    for feature_set in FeatureSet:
        lines.append(f"- {feature_set.value}: `{spec_hash(feature_set, config)}`")
    lines.append("")
    lines.append(
        "Units: `1` marks counts and fractions. Every value is NaN where it is undefined; "
        "the last column says when."
    )
    for feature_set in FeatureSet:
        title, intro = SET_TEXT[feature_set]
        specs = [spec for spec in FEATURES if spec.feature_set is feature_set]
        lines += ["", f"## {title} ({len(specs)})", "", intro]
        families = list(dict.fromkeys(spec.family for spec in specs))
        for family in families:
            lines += [
                "",
                f"### {family[0].upper()}{family[1:]}",
                "",
                "| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |",
                "|---|---|---|---|---|---|",
            ]
            for spec in specs:
                if spec.family != family:
                    continue
                lines.append(
                    f"| `{spec.name}` | {spec.unit} | {AVAILABILITY_TEXT[spec.availability]} | "
                    f"{_cell(spec.definition)} | {_cell(spec.interpretation)} | "
                    f"{_cell(spec.missing)} |"
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the catalog to ``docs/feature_catalog.md`` in the current directory."""
    CATALOG_PATH.write_text(render(), encoding="utf-8")
    print(f"wrote {CATALOG_PATH}")


if __name__ == "__main__":
    main()
