"""Plot the energy of every pattern against the training step for a run of predefined_train.py (linear axes).

  python experiments/predefined_plot_energy.py ../Results/Runs/<timestamp> [--png out.png]

The curves are the energy of each pattern on the random batch of every step, so they are noisy.
The crosses are the energies on a fixed set of fresh points at the snapshots.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

run_dir = Path(args.run_dir)
names = json.loads((run_dir / "config.json").read_text())["patterns"]
history = json.loads((run_dir / "history.json").read_text())  # one list of per-pattern energies for each step
snapshots = [torch.load(f) for f in sorted((run_dir / "snapshots").glob("step_*.pt"))]

fig, ax = plt.subplots(figsize=(9, 5.5))
for k, name in enumerate(names):
    line, = ax.plot(range(1, len(history) + 1), [h[k] for h in history], linewidth=0.7, alpha=0.8, label=name)
    ax.plot([s["epoch"] for s in snapshots], [s["energies"][k] for s in snapshots], "x", color=line.get_color(), markersize=6)
ax.set_xlabel("training step")
ax.set_ylabel("energy")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
