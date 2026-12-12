import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True, text=True)


def test_the_benchmark_is_made_once_and_the_training_compares_against_it(tmp_path):
    run("experiments/random_patterns_benchmark.py", "--n", "2", "--steps", "3", "--eval-points", "64", "--device", "cpu",
        "--name", "tiny", "--results-dir", str(tmp_path / "bench"))
    bench = tmp_path / "bench" / "tiny"
    assert torch.load(bench / "patterns.pt").shape == (2, 10, 10)
    assert len(json.loads((bench / "references.json").read_text())["energies"]) == 2
    assert sorted(f.name for f in (bench / "models").iterdir()) == ["xy_only_0.pt", "xy_only_1.pt"]

    again = subprocess.run([sys.executable, "experiments/random_patterns_benchmark.py", "--name", "tiny", "--results-dir", str(tmp_path / "bench"),
                            "--device", "cpu"], cwd=ROOT, capture_output=True, text=True)
    assert again.returncode != 0 and "exists already" in again.stderr  # never overwritten

    run("experiments/random_patterns_train.py", "--benchmark", str(bench), "--steps", "4", "--patterns-per-step", "2", "--points", "32",
        "--snapshot-every", "2", "--device", "cpu", "--results-dir", str(tmp_path / "runs"))
    (run_dir,) = list((tmp_path / "runs").iterdir())
    final = json.loads((run_dir / "final.json").read_text())
    assert len(final["gaps"]) == 2 and final["references"] == json.loads((bench / "references.json").read_text())["energies"]
    assert sorted(f.name for f in (run_dir / "snapshots").iterdir()) == ["step_00000.pt", "step_00002.pt", "step_00004.pt"]
