"""Open the slider viewer on the snapshots of a run folder made by run_predefined.py (also while it runs).

  python experiments/view_run.py ../Results/Runs/<timestamp> [pattern name, up to two]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def assemble(run_dir: Path, name: str) -> Path:
    """Write run_dir/view/<name>.pt in the format of run_knit.py, from the snapshots written so far."""
    config = json.loads((run_dir / "config.json").read_text())
    names = config["patterns"]
    k = names.index(name)
    pattern = torch.load(run_dir / "patterns.pt")[name]
    snaps = [torch.load(f) for f in sorted((run_dir / "snapshots").glob("step_*.pt"))]
    if not snaps:
        sys.exit(f"no snapshots yet in {run_dir / 'snapshots'}")
    history = json.loads((run_dir / "history.json").read_text()) if (run_dir / "history.json").exists() else []
    own = [{"epoch": s["epoch"], "kappa": s["kappa"], "state_dict": s["state_dict"], "energy": s["energies"][k]} for s in snaps]
    saved = {
        "state_dict": snaps[-1]["state_dict"],
        "history": [h[k] for h in history],
        "config": {"pattern": pattern, "pattern_dim": pattern.numel(), "material": config["material"], "x_label": "step", "final_energy": own[-1]["energy"], "args": config["args"]},
        "kappas": None, "steps": None, "snapshots": own,
    }
    path = run_dir / "view" / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(saved, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("patterns", nargs="*", help="pattern names (default: the first two)")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    names = args.patterns or json.loads((run_dir / "config.json").read_text())["patterns"][:2]
    paths = [str(assemble(run_dir, n)) for n in names[:2]]
    subprocess.run([sys.executable, str(Path(__file__).parent / "view_snapshots.py"), *paths, "--labels", *names[:2]], check=True)
