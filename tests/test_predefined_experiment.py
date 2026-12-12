import json
import re
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def test_a_run_creates_its_timestamped_folder_with_snapshots_and_a_viewer_input(tmp_path):
    subprocess.run(
        [sys.executable, "experiments/predefined_train.py", "--steps", "2", "--batch", "8", "--snapshot-every", "1",
         "--eval-points", "64", "--device", "cpu", "--results-dir", str(tmp_path)],
        cwd=ROOT, check=True, capture_output=True,
    )
    (run_dir,) = list(tmp_path.iterdir())
    assert re.fullmatch(r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}", run_dir.name)
    for name in ("config.json", "patterns.pt", "log.txt", "history.json", "final.json", "final_model.pt", "view.sh"):
        assert (run_dir / name).exists(), name
    assert sorted(f.name for f in (run_dir / "snapshots").iterdir()) == ["step_00000.pt", "step_00001.pt", "step_00002.pt"]
    assert "snapshot step 2" in (run_dir / "log.txt").read_text()
    assert len(json.loads((run_dir / "history.json").read_text())) == 2

    sys.path.insert(0, str(ROOT / "experiments"))
    from predefined_view import assemble

    name = json.loads((run_dir / "config.json").read_text())["patterns"][0]
    saved = torch.load(assemble(run_dir, name))
    assert [s["epoch"] for s in saved["snapshots"]] == [0, 1, 2]
    assert saved["config"]["pattern"].shape == (10, 10)
