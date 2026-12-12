import json

import pytest
import torch


def test_benchmark_then_training_then_evaluation_are_three_separate_steps(tmp_path, run_experiment):
    run_experiment("random_patterns_benchmark.py", "--n", "2", "--steps", "3", "--eval-points", "64", "--device", "cpu",
        "--name", "tiny", "--results-dir", str(tmp_path / "bench"))
    bench = tmp_path / "bench" / "tiny"
    assert torch.load(bench / "patterns.pt").shape == (2, 10, 10)
    assert torch.allclose(torch.tensor(json.loads((bench / "patterns.json").read_text())["patterns"]), torch.load(bench / "patterns.pt"))
    references = json.loads((bench / "references.json").read_text())
    assert len(references["energies"]) == 2 and len(references["flat_energies"]) == 2
    histories = json.loads((bench / "histories.json").read_text())
    assert len(histories) == 2 and all(len(h) == 3 for h in histories)  # one energy per step
    assert sorted(f.name for f in (bench / "models").iterdir()) == ["xy_only_0.pt", "xy_only_1.pt"]

    with pytest.raises(SystemExit, match="exists already"):  # never overwritten
        run_experiment("random_patterns_benchmark.py", "--name", "tiny", "--results-dir", tmp_path / "bench", "--device", "cpu")

    run_experiment("random_patterns_train.py", "--steps", "5", "--patterns-per-step", "2", "--points", "32", "--size", "10",
        "--snapshot-every", "2", "--device", "cpu", "--results-dir", str(tmp_path / "runs"))
    (run_dir,) = list((tmp_path / "runs").iterdir())
    assert sorted(f.name for f in (run_dir / "snapshots").iterdir()) == ["step_00000.pt", "step_00002.pt", "step_00004.pt", "step_00005.pt"]
    assert not list(run_dir.glob("evaluation_*"))  # training evaluates nothing

    run_experiment("random_patterns_evaluate.py", str(run_dir), "--benchmark", str(bench), "--device", "cpu")
    evaluation = json.loads((run_dir / "evaluation_tiny.json").read_text())
    assert evaluation["references"] == json.loads((bench / "references.json").read_text())["energies"]
    assert [s["step"] for s in evaluation["snapshots"]] == [0, 2, 4, 5]
    assert all(len(s["gaps"]) == 2 for s in evaluation["snapshots"])
