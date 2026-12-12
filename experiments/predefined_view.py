"""Show all the patterns of a run of predefined_train.py at once, with one slider over the snapshots.

  python experiments/predefined_view.py ../Results/Runs/<timestamp> [pattern names] [--columns N] [--png out.png]

Works while the run is still going: the snapshots written so far are shown. Each run folder also has a view.sh.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from neuralstitches.utils.pyvistautils import view_snapshots


def assemble(run_dir: Path, name: str) -> Path:
    """Write run_dir/view/<name>.pt in the format of single_pattern_train.py, from the snapshots written so far."""
    config = json.loads((run_dir / "config.json").read_text())
    k = config["patterns"].index(name)
    pattern = torch.load(run_dir / "patterns.pt")[name]
    snaps = [torch.load(f) for f in sorted((run_dir / "snapshots").glob("step_*.pt"))]
    if not snaps:
        sys.exit(f"no snapshots yet in {run_dir / 'snapshots'}")
    history = json.loads((run_dir / "history.json").read_text()) if (run_dir / "history.json").exists() else []
    own = [{"epoch": s["epoch"], "kappa": s["kappa"], "state_dict": s["state_dict"], "energy": s["energies"][k]} for s in snaps]
    saved = {
        "state_dict": snaps[-1]["state_dict"],
        "history": [h[k] for h in history],
        "config": {"pattern": pattern, "pattern_dim": pattern.numel(), "material": config["material"], "x_label": "step",
                   "final_energy": own[-1]["energy"], "args": config["args"]},
        "kappas": None, "steps": None, "snapshots": own,
    }
    path = run_dir / "view" / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(saved, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("patterns", nargs="*", help="pattern names (default: all of them)")
    parser.add_argument("--columns", type=int, default=3, help="panels per row")
    parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
    parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
    parser.add_argument("--snapshot", type=int, default=-1, help="with --png: which snapshot (default: the last)")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    names = args.patterns or json.loads((run_dir / "config.json").read_text())["patterns"]
    view_snapshots([str(assemble(run_dir, n)) for n in names], names, args.per_cell, args.png, args.snapshot, args.columns)
