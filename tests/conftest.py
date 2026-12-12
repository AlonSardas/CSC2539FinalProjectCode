import runpy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def run_experiment(monkeypatch):
    """Run an experiment script in this process, as `python experiments/<name> <args>` would (no subprocess).

    The scripts tee sys.stdout into a log file and set torch's default dtype and device: both are restored afterwards.
    """
    dtype, device = torch.get_default_dtype(), torch.get_default_device()

    def run(name: str, *args) -> None:
        monkeypatch.setattr(sys, "argv", [name, *map(str, args)])
        monkeypatch.setattr(sys, "stdout", sys.stdout)
        runpy.run_path(str(ROOT / "experiments" / name), run_name="__main__")

    yield run
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
