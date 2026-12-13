"""Plot a run of random_patterns_train.py against its benchmark: energy over the training steps, linear axes.

Needs the evaluation made by random_patterns_evaluate.py (the file  <run folder>/evaluation_<benchmark>.json).

  python experiments/random_patterns_plot.py ../Results/Runs/<timestamp> [--benchmark <benchmark name>] [--max-step N] [--png out.png]

Top: the mean energy of the training batches (random patterns, noisy), the energy on each evaluation pattern at the
snapshots (thin lines) and their mean (thick), with each pattern's benchmark energy as a dotted line in the same colour
and their mean as a dashed line. Bottom: the mean gap to the benchmark, (network - benchmark) / benchmark, in percent.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--benchmark", default=None, help="benchmark name (default: the only evaluation in the run folder)")
parser.add_argument("--max-step", type=int, default=None, help="plot only the first N training steps")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

run_dir = Path(args.run_dir)
files = sorted(run_dir.glob(f"evaluation_{args.benchmark or '*'}.json"))
if len(files) != 1:
    raise SystemExit(f"expected one evaluation in {run_dir}, found {[f.name for f in files]}: run random_patterns_evaluate.py, or pass --benchmark")
evaluation = json.loads(files[0].read_text())
history = json.loads((run_dir / "history.json").read_text())
references = evaluation["references"]
if args.max_step:
    history = history[:args.max_step]
    evaluation["snapshots"] = [s for s in evaluation["snapshots"] if s["step"] <= args.max_step]
steps = [s["step"] for s in evaluation["snapshots"]]
count = len(references)
mean_reference = sum(references) / count

fig, (ax, gap_ax) = plt.subplots(2, 1, sharex=True, figsize=(9, 8), gridspec_kw={"height_ratios": [2, 1]})
ax.plot(range(1, len(history) + 1), history, color="0.8", linewidth=0.6, label="training batches (random patterns)")
for k in range(count):
    line, = ax.plot(steps, [s["energies"][k] for s in evaluation["snapshots"]], linewidth=0.8, alpha=0.8)
    ax.axhline(references[k], color=line.get_color(), linestyle=":", linewidth=0.9)
ax.plot(steps, [sum(s["energies"]) / count for s in evaluation["snapshots"]], "k-", linewidth=2, label="mean on the evaluation patterns")
ax.axhline(mean_reference, color="k", linestyle="--", linewidth=1.2, label="mean benchmark energy")
ax.set_ylabel("energy")
ax.legend()
ax.grid(alpha=0.3)
gap_ax.plot(steps, [100 * s["mean_gap"] for s in evaluation["snapshots"]], "k-o", markersize=3)
gap_ax.axhline(0, color="k", linestyle="--", linewidth=1)
gap_ax.set_xlabel("training step")
gap_ax.set_ylabel("mean gap to the benchmark [%]")
gap_ax.grid(alpha=0.3)
fig.suptitle(f"{run_dir.name}  vs  {evaluation['benchmark']}", fontsize=10)
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
