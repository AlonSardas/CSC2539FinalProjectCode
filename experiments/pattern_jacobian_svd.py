"""Singular values of the pattern Jacobian J = d surface / d pattern of a run's network, against the regularization lambda.

The backward app solves dp = (J^T J + lambda I)^-1 J^T u with J at the vertices of its grid (refine 2). In the singular
directions of J that is dp_i = s_i / (s_i^2 + lambda) * (U^T u)_i: a direction with s_i^2 >> lambda passes almost as the
plain least-squares solution, one with s_i^2 << lambda is damped away. Per pattern this reports the singular values, the
filter factors s_i^2 / (s_i^2 + lambda), and their sum (the effective number of pattern directions kept).
It also gives the singular values of the z rows of J alone (the height's response to the pattern) and of its x, y
rows alone (the in-plane response); those two do not add up to the full spectrum, they show how strongly each part
responds. J grows with the number of points (its rows), so the numbers belong to the grid given by --refine.

  python experiments/pattern_jacobian_svd.py --run ../Results/Runs/<timestamp> [PATTERNS.npy ...] [--regularization 0.1] [--refine 2]

The zero pattern (the app's start) is always included; each PATTERNS.npy is one (Ny, Nx) pattern or a stack (n, Ny, Nx).
Writes <run folder>/pattern_jacobian_svd.json and prints a summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network
from neuralstitches.energy import KnitShellMaterial

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("patterns", nargs="*", help=".npy files of patterns, (Ny, Nx) or (n, Ny, Nx)")
parser.add_argument("--run", required=True, help="the run folder of the network")
parser.add_argument("--regularization", type=float, default=0.1, help="lambda, as the backward app's --regularization (default %(default)s, the app's)")
parser.add_argument("--refine", type=int, default=2, help="every stitch becomes refine x refine quads, as the backward app's --refine (default %(default)s, the app's)")
args = parser.parse_args()

model = load_network(args.run)
material = KnitShellMaterial()
Ny, Nx = 10, 10
named = [("zero", np.zeros((Ny, Nx)))]
for path in map(Path, args.patterns):
    loaded = np.load(path).astype(np.float64)
    stack = loaded[None] if loaded.ndim == 2 else loaded
    label = path.parent.name if path.stem == "pattern" else path.stem
    named += [(label if len(stack) == 1 else f"{label}[{i}]", p) for i, p in enumerate(stack)]
assert all(p.shape == (Ny, Nx) for _, p in named), "the network takes 10 x 10 patterns"
mesh = grid_mesh((Nx, Ny), (material.dx, material.dy), args.refine)
xy = torch.as_tensor(mesh.parameters, dtype=torch.float64)
lam = args.regularization

results = []
for label, pattern in named:
    J = model.pattern_jacobian(xy, torch.as_tensor(pattern, dtype=torch.float64).flatten()).reshape(-1, pattern.size)
    s = torch.linalg.svdvals(J).numpy()
    rows = J.reshape(-1, 3, pattern.size)  # (points, xyz, stitches)
    s_z = torch.linalg.svdvals(rows[:, 2]).numpy()
    s_xy = torch.linalg.svdvals(rows[:, :2].reshape(-1, pattern.size)).numpy()
    filters = s**2 / (s**2 + lam)
    results.append({"pattern": label, "singular_values": s.tolist(), "singular_values_z": s_z.tolist(), "singular_values_xy": s_xy.tolist(), "filter_factors": filters.tolist(),
                    "effective_directions": float(filters.sum()), "directions_above_lambda": int((s**2 > lam).sum()),
                    "condition_number": float(s[0] / s[-1])})
    print(f"{label:28s} s max {s[0]:8.3f}  median {np.median(s):7.3f}  min {s[-1]:9.2e}  | s^2 > lambda: {int((s**2 > lam).sum()):3d} of {s.size}, "
          f"effective directions {filters.sum():6.1f}, cond {s[0] / s[-1]:.1e}")

out = Path(args.run) / "pattern_jacobian_svd.json"
out.write_text(json.dumps({"regularization": lam, "refine": args.refine, "rows": int(J.shape[0]), "patterns": results}, indent=2))
print(f"J is {J.shape[0]} x {J.shape[1]} (3 x {len(mesh.parameters)} points); lambda {lam:g}, so s^2 = lambda at s = {np.sqrt(lam):.3f}; saved {out}")
