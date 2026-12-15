"""A benchmark's reference energies against the triangle-mesh optimization, per pattern: stretching, bending and total.

For every pattern of a benchmark from random_patterns_benchmark.py: the energy of its xy-only network (at the
benchmark's evaluation points) and the energy of the shell relaxed on a triangle mesh as the apps' "Check with
optimization" does (10 curvature steps), on the meshes of every refinement in REFINES (refine 3 is the apps'; a finer
one shows how much of the difference is the mesh). Writes into <benchmark>/triangles/ (the benchmark is unchanged):
  relaxed_refineR_K.npz   the relaxed vertex positions of pattern K at refine R, kept: an existing one is not relaxed again
  comparison.json         per pattern: stretching, bending and total of the xy-only network and of each refinement

  python experiments/benchmark_triangle_check.py ../Results/Benchmarks/<name>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from neuralstitches.app.check_app import total_energy
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.train import sample_points
from neuralstitches.triangle_shell import TriangleShell

REFINES = (3, 5)  # stitches become R x R quads: 3 as check_app, 5 finer
STEPS = 10  # as check_app

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("benchmark", help="a benchmark folder of random_patterns_benchmark.py")
args = parser.parse_args()

bench = Path(args.benchmark)
config = json.loads((bench / "config.json").read_text())["args"]
torch.set_default_dtype(getattr(torch, config["dtype"]))
material = KnitShellMaterial(kappa=config["kappa"])
Lx, Ly = material.domain_size(Nx=config["size"], Ny=config["size"])
patterns = torch.load(bench / "patterns.pt")
eval_xy = sample_points(config["eval_points"], hi=(Lx, Ly), seed=config["eval_points_seed"])
shells = {}
for refine in REFINES:
    mesh = grid_mesh((config["size"], config["size"]), (material.dx, material.dy), refine)
    shells[refine] = TriangleShell(mesh.vertices, mesh.faces, (material.dx, material.dy), material.h, material.nu, material.young)
out = bench / "triangles"
out.mkdir(exist_ok=True)

rows = []
for k, pattern in enumerate(patterns):
    model = DisplacementMLP(pattern_dim=0, domain_size=(Lx, Ly), zero_last_layer=False)
    model.load_state_dict(torch.load(bench / "models" / f"xy_only_{k}.pt"))
    ns, nb = material.measure_energy_terms(model, eval_xy, pattern)
    p = pattern.double().numpy()
    row = {"pattern": k, "xy_only": {"stretching": ns, "bending": nb, "total": ns + nb}}
    line = f"pattern {k}: xy-only total {ns + nb:.4f} (stretching {ns:.4f}, bending {nb:.4f})"
    for refine, shell in shells.items():
        path = out / f"relaxed_refine{refine}_{k}.npz"
        if path.exists() and np.array_equal(np.load(path)["pattern"], p):
            relaxed = np.load(path)["positions"]
        else:
            relaxed = np.asarray(shell.relax(p, material.kappa, STEPS)[0])
            np.savez(path, pattern=p, positions=relaxed)
        ts, tb = total_energy(shell, p, material.kappa, relaxed)
        row[f"triangles_refine{refine}"] = {"stretching": ts, "bending": tb, "total": ts + tb}
        line += f" | refine {refine}: total {ts + tb:.4f} (stretching {ts:.4f}, bending {tb:.4f}), xy-only {100 * ((ns + nb) / (ts + tb) - 1):+.1f}%"
    rows.append(row)
    print(line, flush=True)

(out / "comparison.json").write_text(json.dumps({"benchmark": bench.name, "refines": list(REFINES), "steps": STEPS, "patterns": rows}, indent=2))
print(f"saved {out / 'comparison.json'}")
