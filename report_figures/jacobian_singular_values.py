"""Report figure: the singular values of the pattern Jacobian J (refine 2, as the backward app) against sqrt(lambda).

  python report_figures/jacobian_singular_values.py

Reads <RUN>/pattern_jacobian_svd.json, written by
  python experiments/pattern_jacobian_svd.py --run ../Results/Runs/2026_12_15_00_09_47 \\
      ../Results/ReportFigures/{diagonal_stripes,failure_t_shape,failure_four_squares}/pattern.npy ../Results/ReportFigures/generated_patterns/patterns.npy
(the zero pattern and 11 others). Draws the singular values, sorted, of the patterns in SHOWN: the zero pattern (the
backward app's start, highlighted) and the 8 patterns of the generated-patterns figure (thin grey lines), and
sqrt(lambda) as a dashed line. Prints, per pattern, the number of directions above
sqrt(lambda) and sum s^2 / (s^2 + lambda), for checking the text.

Writes jacobian_singular_values.pdf and .png to Figures/Report next to the Code folder, at its final size in the report
(one column of the CVPR template, 3.28 in), in the report's font (Nimbus Roman, as pdflatex's times) at FONT_SIZE points.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
RUN = PROJECT / "Results" / "Runs" / "2026_12_15_00_09_47"  # the network of the report
WIDTH = (6.875 - 0.3125) / 2  # inches: one column of cvpr.sty
HEIGHT = 1.2  # inches
FONT_SIZE = 9  # points on the page: the caption size of the template
LEGEND_SIZE = 7.5  # points
SHOWN = ["zero"] + [f"patterns[{i}]" for i in range(8)]  # entries of the json: the zero pattern and the generated-patterns figure's 8
OUT = PROJECT / "Figures" / "Report"  # outside the repo

data = json.loads((RUN / "pattern_jacobian_svd.json").read_text())
lam = data["regularization"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "mathtext.fontset": "stix", "font.size": FONT_SIZE,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
others = [e for e in data["patterns"] if e["pattern"] in SHOWN and e["pattern"] != "zero"]
assert len(others) == len(SHOWN) - 1, "pattern_jacobian_svd.json lacks some of SHOWN"
zero = next(e for e in data["patterns"] if e["pattern"] == "zero")
for i, entry in enumerate(others):
    s = np.array(entry["singular_values"])
    ax.plot(np.arange(1, len(s) + 1), s, color="0.65", linewidth=0.6, label=f"generated patterns ({len(others)})" if i == 0 else None)
s = np.array(zero["singular_values"])
ax.plot(np.arange(1, len(s) + 1), s, color="C0", linewidth=1.4, label="zero pattern (the app's start)")
ax.axhline(np.sqrt(lam), color="C3", linestyle="--", linewidth=0.9, label=rf"$\sqrt{{\lambda}}$ = {np.sqrt(lam):.2f}")
ax.set(xlabel="index", ylabel=r"$\sigma$", xlim=(1, len(s)), ylim=(0, None))
ax.tick_params(length=2, pad=2)
ax.legend(loc="upper right", fontsize=LEGEND_SIZE, frameon=False, handlelength=1.6, borderaxespad=0.3)
fig.tight_layout(pad=0.2)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "jacobian_singular_values.pdf")  # no bbox_inches="tight": it would change the size
fig.savefig(OUT / "jacobian_singular_values.png", dpi=300)

print(f"run {RUN.name}, refine {data['refine']}, J {data['rows']} x {len(s)}, lambda {lam:g} (sqrt {np.sqrt(lam):.3f})")
for entry in [zero] + others:
    sv = np.array(entry["singular_values"])
    print(f"  {entry['pattern']:24s} above sqrt(lambda): {int((sv**2 > lam).sum()):3d}   sum s^2/(s^2+lambda): {(sv**2 / (sv**2 + lam)).sum():5.1f}")
print(f"saved {OUT / 'jacobian_singular_values.pdf'}: {WIDTH:.3f} x {HEIGHT:.3f} in, text {FONT_SIZE} pt")
