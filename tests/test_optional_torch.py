"""The application must work without the optional PyTorch extra."""

import subprocess
import sys

WITHOUT_TORCH = """
import sys

class NoTorch:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, NoTorch())
from autotrace_ai.cli import main
sys.exit(main(["autoencoder"]))
"""


def test_the_cli_runs_without_torch() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", WITHOUT_TORCH], check=False, capture_output=True, text=True
    )
    assert completed.returncode == 2, completed.stderr
    assert "PyTorch is not installed" in completed.stderr
