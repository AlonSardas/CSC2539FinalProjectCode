"""Time a network query against the energy minimization it replaces, on the patterns of a benchmark.

Per pattern: the network's surface at every vertex of the triangle mesh (one query, the median of REPEATS after a
warm-up), separately the pattern Jacobian J at those vertices (as the backward app builds it, median of REPEATS), and
the relaxation of the shell from a flat sheet on that mesh, as the apps' "Check with optimization" does
(refine 3, 10 curvature steps; timed once, it takes seconds). Both on the CPU, in float64, as in the apps. All the
relaxations are timed before any network call: right after torch's threads, numpy's linear algebra runs much slower.
Writes <benchmark>/triangles/timing.json (the benchmark itself is unchanged).

  python experiments/time_network_vs_relaxation.py ../Results/Benchmarks/<name> --run ../Results/Runs/<timestamp>
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network, predicted_positions
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.triangle_shell import TriangleShell

REFINE, STEPS = 3, 10  # as check_app
REPEATS = 100  # network queries per pattern; the median is reported

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("benchmark", help="a benchmark folder of random_patterns_benchmark.py")
parser.add_argument("--run", required=True, help="the run folder of the network")
args = parser.parse_args()

bench = Path(args.benchmark)
patterns = torch.load(bench / "patterns.pt").double().numpy()
material = KnitShellMaterial()
Ny, Nx = patterns.shape[1:]
mesh = grid_mesh((Nx, Ny), (material.dx, material.dy), REFINE)
shell = TriangleShell(mesh.vertices, mesh.faces, (material.dx, material.dy), material.h, material.nu, material.young)

relaxations = []
for k, pattern in enumerate(patterns):  # before torch is used: see above
    start = time.perf_counter()
    shell.relax(pattern, material.kappa, STEPS)
    relaxations.append(time.perf_counter() - start)
    print(f"pattern {k}: relaxation {relaxations[-1]:.1f} s", flush=True)

model = load_network(args.run)
predicted_positions(model, mesh.parameters, patterns[0])  # warm-up

xy = torch.as_tensor(mesh.parameters, dtype=torch.float64)


def median_time(f) -> float:
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


model.pattern_jacobian(xy, torch.as_tensor(patterns[0]).flatten())  # warm-up
rows = []
for k, pattern in enumerate(patterns):
    network = median_time(lambda: predicted_positions(model, mesh.parameters, pattern))
    jacobian = median_time(lambda: model.pattern_jacobian(xy, torch.as_tensor(pattern).flatten()))
    relaxation = relaxations[k]
    rows.append({"pattern": k, "network_seconds": network, "jacobian_seconds": jacobian, "relaxation_seconds": relaxation, "speedup": relaxation / network})
    print(f"pattern {k}: network query {1000 * network:.2f} ms, J {1000 * jacobian:.2f} ms, relaxation {relaxation:.1f} s, {relaxation / network:,.0f} times faster", flush=True)

summary = {key: float(np.median([r[key] for r in rows])) for key in ("network_seconds", "jacobian_seconds", "relaxation_seconds", "speedup")}
(bench / "triangles").mkdir(exist_ok=True)
(bench / "triangles" / "timing.json").write_text(json.dumps({
    "run": str(Path(args.run).resolve()), "refine": REFINE, "steps": STEPS, "vertices": len(mesh.vertices), "faces": len(mesh.faces),
    "repeats": REPEATS, "torch_threads": torch.get_num_threads(), "cpus": os.cpu_count(), "median": summary, "patterns": rows}, indent=2))
print(f"median: network query {1000 * summary['network_seconds']:.2f} ms, J {1000 * summary['jacobian_seconds']:.2f} ms, relaxation {summary['relaxation_seconds']:.1f} s, "
      f"{summary['speedup']:,.0f} times faster ({len(mesh.vertices)} vertices, {torch.get_num_threads()} torch threads); saved {bench / 'triangles' / 'timing.json'}")
