"""Plot energy vs training epoch/step for one or more runs: python experiments/plot_history.py a.json b.json ..."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("results", nargs="+", help=".json files written by single_pattern_train.py")
args = parser.parse_args()

fig, ax = plt.subplots()
for path in args.results:
    run = json.loads(Path(path).read_text())
    history = np.array(run["energy_history"])
    adam = run["args"]["optimizer"] == "adam"
    label = Path(path).stem.removeprefix("knit_")
    if adam:  # noisy batch energy: faint raw curve plus a moving average
        window = min(50, len(history))
        line, = ax.semilogy(history, alpha=0.25)
        ax.semilogy(np.arange(window - 1, len(history)), np.convolve(history, np.ones(window) / window, "valid"), color=line.get_color(), label=label)
    else:
        ax.semilogy(history, label=label)
ax.set_xlabel("epoch (L-BFGS) / step (Adam)")
ax.set_ylabel("energy")
ax.legend(fontsize=7)
plt.show()
