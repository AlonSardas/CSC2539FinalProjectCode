"""Plot the singular values saved by pattern_jacobian_svd.py against its lambda, for the z and the x, y parts of J.

Left: the singular values of the z rows of J (the height's response to the pattern); right: those of its x, y rows
(the in-plane response). Both sorted, linear scale, with sqrt(lambda) as a line: s^2 = lambda there. The zero pattern
(the backward app's start) is drawn bold, the other patterns thin.

  python experiments/pattern_jacobian_svd_plot.py ../Results/Runs/<timestamp>
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run", help="the run folder with pattern_jacobian_svd.json")
args = parser.parse_args()

data = json.loads((Path(args.run) / "pattern_jacobian_svd.json").read_text())
lam = data["regularization"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))  # own y axes: the in-plane values are ~40 times smaller
for ax, key, title in ((axes[0], "singular_values_z", "z rows of J (height)"), (axes[1], "singular_values_xy", "x, y rows of J (in-plane)")):
    for entry in data["patterns"]:
        s = np.array(entry[key])
        style = dict(color="C0", linewidth=2, zorder=3, label="zero pattern (the app's start)") if entry["pattern"] == "zero" else dict(color="0.6", linewidth=0.8, alpha=0.7)
        ax.plot(np.arange(1, len(s) + 1), s, **style)
    ax.plot([], [], color="0.6", linewidth=0.8, label=f"the other {len(data['patterns']) - 1} patterns")
    ax.axhline(np.sqrt(lam), color="C3", linestyle="--", label=f"sqrt(lambda) = {np.sqrt(lam):.3f}  (lambda = {lam:g})")
    zero = np.array(next(e for e in data["patterns"] if e["pattern"] == "zero")[key])
    ax.set(xlabel="singular direction (sorted)", title=f"{title}: zero pattern {int((zero**2 > lam).sum())} above sqrt(lambda)")
    ax.grid(alpha=0.3)
    ax.legend()
for ax in axes:
    ax.set_ylabel("singular value s")
fig.suptitle(f"pattern Jacobian, refine {data['refine']}")
fig.tight_layout()
plt.show()
