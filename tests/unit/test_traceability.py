"""The traceability matrix covers every criterion and names only things that exist."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = (ROOT / "docs" / "traceability.md").read_text(encoding="utf-8")
REQUIREMENTS = (ROOT / "docs" / "requirements.md").read_text(encoding="utf-8")
STATUSES = {"Met", "Partly met", "Not met"}


def _criteria_in_requirements() -> set[str]:
    """Collect every acceptance criterion, as ``FR-01 AC1``."""
    found: set[str] = set()
    requirement = ""
    for line in REQUIREMENTS.splitlines():
        if heading := re.match(r"#+\s+(N?FR-\d+)", line):
            requirement = heading.group(1)
        if criterion := re.match(r"\W*(AC\d+)\b", line):
            found.add(f"{requirement} {criterion.group(1)}")
    return found


def _rows() -> list[list[str]]:
    """Return the cells of every matrix row."""
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in MATRIX.splitlines()
        if re.match(r"\| N?FR-\d+ AC\d+ ", line)
    ]


def test_every_criterion_appears_once() -> None:
    listed = [row[0] for row in _rows()]
    assert len(listed) == len(set(listed))
    assert set(listed) == _criteria_in_requirements()


def test_every_row_has_a_status_and_evidence() -> None:
    for criterion, status, _, tests, note in _rows():
        assert status in STATUSES, criterion
        assert tests != "-" or note != "-", f"{criterion} names no evidence"
        assert status == "Met" or note != "-", f"{criterion} does not explain its gap"


def test_named_code_and_tests_exist() -> None:
    missing: list[str] = []
    for criterion, _, code, tests, _ in _rows():
        for path in re.findall(r"`([^`]+)`", code):
            if not (ROOT / "src" / "autotrace_ai" / path).is_file():
                missing.append(f"{criterion}: {path}")
        for name in re.findall(r"`([^`]+)`", tests):
            path, _, function = name.partition("::")
            file = ROOT / "tests" / path
            tree = ast.parse(file.read_text(encoding="utf-8")) if file.is_file() else ast.parse("")
            names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
            if function not in names:
                missing.append(f"{criterion}: {name}")
    assert not missing, "\n".join(missing)


def test_every_published_result_names_its_command() -> None:
    reports = sorted((ROOT / "benchmarks").glob("*.md"))
    assert reports
    for report in reports:
        assert "autotrace-ai" in report.read_text(encoding="utf-8"), report.name
