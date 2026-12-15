"""Plot a run of random_patterns_train.py: energy over the training steps, linear axes.

  python experiments/random_patterns_plot.py ../Results/Runs/<timestamp> [--benchmark <benchmark name>] [--compare ../Results/Runs/<other>]
                                             [--smooth N] [--max-step N] [--png out.png]

Top: the mean energy of the training batches (random patterns, noisy, in grey); with --smooth N also its running mean over N steps.
With an evaluation made by random_patterns_evaluate.py (<run folder>/evaluation_<benchmark>.json): the energy on each
evaluation pattern at the snapshots (thin lines) and their mean (thick), each pattern's benchmark energy dotted in the same
colour and their mean dashed, and a panel with the mean gap to the benchmark, (network - benchmark) / benchmark, in percent.
With penalties.json (a run with rigid-mode penalties): a panel with the penalty of every step, log scale.
--compare draws another run's training energy too (its running mean, with --smooth).
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--benchmark", default=None, help="benchmark name (default: the only evaluation in the run folder, if there is one)")
parser.add_argument("--compare", default=None, help="another run folder: its training energy is drawn too")
parser.add_argument("--smooth", type=int, default=0, help="also draw a running mean of the training energy over this many steps (0: none)")
parser.add_argument("--max-step", type=int, default=None, help="plot only the first N training steps")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()


def running_mean(values, window):
    values = np.asarray(values, dtype=float)
    window = max(1, min(window, len(values)))
    kernel = np.ones(window) / window
    return np.arange(window, len(values) + 1), np.convolve(values, kernel, mode="valid")


run_dir = Path(args.run_dir)
history = json.loads((run_dir / "history.json").read_text())[:args.max_step]
penalties = json.loads((run_dir / "penalties.json").read_text())[:args.max_step] if (run_dir / "penalties.json").exists() else None
files = sorted(run_dir.glob(f"evaluation_{args.benchmark or '*'}.json"))
if args.benchmark and not files:
    raise SystemExit(f"no evaluation_{args.benchmark}.json in {run_dir}: run random_patterns_evaluate.py")
if len(files) > 1:
    raise SystemExit(f"several evaluations in {run_dir}, pass --benchmark: {[f.name for f in files]}")
evaluation = json.loads(files[0].read_text()) if files else None

panels = ["energy"] + (["gap"] if evaluation else []) + (["penalty"] if penalties else [])
fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(9, 4 + 2.5 * (len(panels) - 1)), squeeze=False,
                         gridspec_kw={"height_ratios": [2] + [1] * (len(panels) - 1)})
axes = dict(zip(panels, axes[:, 0]))

ax = axes["energy"]
ax.plot(range(1, len(history) + 1), history, color="0.8", linewidth=0.6, label="training batches (random patterns)")
if args.smooth:
    ax.plot(*running_mean(history, args.smooth), color="tab:blue", linewidth=1.5, label=f"running mean over {args.smooth} steps")
if args.compare:
    other = json.loads((Path(args.compare) / "history.json").read_text())[:args.max_step]
    if args.smooth:
        ax.plot(*running_mean(other, args.smooth), color="tab:orange", linewidth=1.5, label=f"{Path(args.compare).name}, running mean")
    else:
        ax.plot(range(1, len(other) + 1), other, color="tab:orange", linewidth=0.6, alpha=0.5, label=f"{Path(args.compare).name}, training batches")
if evaluation:
    snapshots = [s for s in evaluation["snapshots"] if not args.max_step or s["step"] <= args.max_step]
    references = evaluation["references"]
    steps, count = [s["step"] for s in snapshots], len(references)
    for k in range(count):
        line, = ax.plot(steps, [s["energies"][k] for s in snapshots], linewidth=0.8, alpha=0.8)
        ax.axhline(references[k], color=line.get_color(), linestyle=":", linewidth=0.9)
    ax.plot(steps, [sum(s["energies"]) / count for s in snapshots], "k-", linewidth=2, label="mean on the evaluation patterns")
    ax.axhline(sum(references) / count, color="k", linestyle="--", linewidth=1.2, label="mean benchmark energy")
    gap_ax = axes["gap"]
    gap_ax.plot(steps, [100 * s["mean_gap"] for s in snapshots], "k-o", markersize=3)
    gap_ax.axhline(0, color="k", linestyle="--", linewidth=1)
    gap_ax.set_ylabel("mean gap to the benchmark [%]")
    gap_ax.grid(alpha=0.3)
ax.set_ylabel("energy")
ax.legend()
ax.grid(alpha=0.3)
if penalties:
    pen_ax = axes["penalty"]
    pen_ax.semilogy(range(1, len(penalties) + 1), np.maximum(penalties, 1e-12), color="0.5", linewidth=0.6)
    if args.smooth:
        pen_ax.semilogy(*running_mean(np.maximum(penalties, 1e-12), args.smooth), color="tab:red", linewidth=1.5)
    pen_ax.set_ylabel("rigid-mode penalty")
    pen_ax.grid(alpha=0.3, which="both")
axes[panels[-1]].set_xlabel("training step")
fig.suptitle(run_dir.name + (f"  vs  {evaluation['benchmark']}" if evaluation else ""), fontsize=10)
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
