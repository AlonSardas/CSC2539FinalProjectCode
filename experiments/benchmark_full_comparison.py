"""Per pattern of a benchmark: the per-pattern (xy-only) network, the shared network of a run, and the reference solver,
in both energies, with the rms distances between their surfaces. No training: everything is read or evaluated.

  continuous energy  the networks' own: stretching and bending at the benchmark's evaluation points (its dtype), as
                     random_patterns_benchmark.py / random_patterns_evaluate.py measure them
  mesh energy        on the refine-3 triangle mesh, as check_app.compare: the surface at the mesh vertices, energy of the
                     triangle shell (float64)
  reference          the shell relaxed on that mesh (check_app: 10 curvature steps), from <benchmark>/triangles/
                     relaxed_refine3_K.npz (made by benchmark_triangle_check.py)
  rms                after the best rigid alignment, on the refine-3 vertices, as check_app.compare

Writes <benchmark>/triangles/full_comparison.json and prints the tables.

  python experiments/benchmark_full_comparison.py ../Results/Benchmarks/<name> --run ../Results/Runs/<timestamp>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from neuralstitches.app.check_app import total_energy
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network, predicted_positions
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.train import sample_points
from neuralstitches.triangle_shell import TriangleShell
from neuralstitches.utils.geometryutils import rigid_transform

REFINE = 3  # as check_app

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("benchmark", help="a benchmark folder of random_patterns_benchmark.py, with triangles/relaxed_refine3_K.npz")
parser.add_argument("--run", required=True, help="the run folder of the shared network")
args = parser.parse_args()

bench, run = Path(args.benchmark), Path(args.run)
config = json.loads((bench / "config.json").read_text())["args"]
dtype = getattr(torch, config["dtype"])
material = KnitShellMaterial(kappa=config["kappa"])
Lx, Ly = material.domain_size(Nx=config["size"], Ny=config["size"])
patterns = torch.load(bench / "patterns.pt").to(dtype)
eval_xy = sample_points(config["eval_points"], hi=(Lx, Ly), seed=config["eval_points_seed"]).to(dtype)
mesh = grid_mesh((config["size"], config["size"]), (material.dx, material.dy), REFINE)
shell = TriangleShell(mesh.vertices, mesh.faces, (material.dx, material.dy), material.h, material.nu, material.young)
shared64 = load_network(run)  # float64, for the mesh positions
shared = load_network(run).to(dtype)  # the benchmark's dtype, for the continuous energy
evaluation = json.loads((run / f"evaluation_{bench.name}.json").read_text())["snapshots"][-1]["energies"]


def terms(stretching: float, bending: float) -> dict:
    return {"stretching": stretching, "bending": bending, "total": stretching + bending}


def rms(a: np.ndarray, b: np.ndarray) -> float:
    rotation, translation = rigid_transform(a, b)
    return float(np.sqrt((((a @ rotation.T + translation) - b) ** 2).sum(1).mean()))


rows = []
for k, pattern in enumerate(patterns):
    xy_only = DisplacementMLP(pattern_dim=0, domain_size=(Lx, Ly), zero_last_layer=False).to(dtype)
    xy_only.load_state_dict(torch.load(bench / "models" / f"xy_only_{k}.pt"))
    p64 = pattern.double().numpy()
    surfaces = {"per_pattern": predicted_positions(xy_only.double(), mesh.parameters, p64), "shared": predicted_positions(shared64, mesh.parameters, p64),
                "reference": np.load(bench / "triangles" / f"relaxed_refine{REFINE}_{k}.npz")["positions"]}
    xy_only.to(dtype)
    row = {"pattern": k,
           "continuous": {"per_pattern": terms(*material.measure_energy_terms(xy_only, eval_xy, pattern)),
                          "shared": terms(*material.measure_energy_terms(shared, eval_xy, pattern))},
           "mesh": {name: terms(*total_energy(shell, p64, material.kappa, positions)) for name, positions in surfaces.items()},
           "rms": {"per_pattern_reference": rms(surfaces["per_pattern"], surfaces["reference"]), "shared_reference": rms(surfaces["shared"], surfaces["reference"]),
                   "per_pattern_shared": rms(surfaces["per_pattern"], surfaces["shared"])}}
    c, m = row["continuous"], row["mesh"]
    row["gaps"] = {"continuous_shared_vs_per_pattern": c["shared"]["total"] / c["per_pattern"]["total"] - 1,
                   "mesh_shared_vs_per_pattern": m["shared"]["total"] / m["per_pattern"]["total"] - 1,
                   "mesh_per_pattern_vs_reference": m["per_pattern"]["total"] / m["reference"]["total"] - 1,
                   "continuous_per_pattern_vs_reference_mesh": c["per_pattern"]["total"] / m["reference"]["total"] - 1,
                   "mesh_shared_vs_reference": m["shared"]["total"] / m["reference"]["total"] - 1}
    row["check_shared_continuous_vs_evaluation"] = c["shared"]["total"] - evaluation[k]
    rows.append(row)


def mean(path):
    values = []
    for row in rows:
        v = row
        for key in path:
            v = v[key]
        values.append(v)
    return float(np.mean(values))


means = {}
for section in ("continuous", "mesh"):
    means[section] = {name: {t: mean((section, name, t)) for t in ("stretching", "bending", "total")} for name in rows[0][section]}
means["rms"] = {key: mean(("rms", key)) for key in rows[0]["rms"]}
means["gaps"] = {key: mean(("gaps", key)) for key in rows[0]["gaps"]}

out = bench / "triangles" / "full_comparison.json"
out.write_text(json.dumps({"benchmark": bench.name, "run": str(run.resolve()), "refine": REFINE, "eval_points": config["eval_points"],
                           "eval_points_seed": config["eval_points_seed"], "continuous_dtype": config["dtype"], "patterns": rows, "mean": means}, indent=2))

print("energies (total; stretching / bending)")
print(f"{'':4s} {'per-pattern cont.':>22s} {'per-pattern mesh':>22s} {'shared cont.':>22s} {'shared mesh':>22s} {'reference mesh':>22s}")
for row in rows + [{"pattern": "mean", **{s: means[s] for s in ("continuous", "mesh")}}]:
    cells = [row["continuous"]["per_pattern"], row["mesh"]["per_pattern"], row["continuous"]["shared"], row["mesh"]["shared"], row["mesh"]["reference"]]
    print(f"{str(row['pattern']):4s} " + " ".join(f"{e['total']:.4f} ({e['stretching']:.4f}/{e['bending']:.4f})" for e in cells))
print("\nrms (per-pattern-ref, shared-ref, per-pattern-shared) and gaps")
for row in rows + [{"pattern": "mean", "rms": means["rms"], "gaps": means["gaps"]}]:
    r, g = row["rms"], row["gaps"]
    print(f"{str(row['pattern']):4s} rms {r['per_pattern_reference']:.3f} {r['shared_reference']:.3f} {r['per_pattern_shared']:.3f} | "
          f"shared vs per-pattern: cont {100 * g['continuous_shared_vs_per_pattern']:+.1f}% mesh {100 * g['mesh_shared_vs_per_pattern']:+.1f}% | "
          f"per-pattern vs reference: mesh {100 * g['mesh_per_pattern_vs_reference']:+.1f}% cont {100 * g['continuous_per_pattern_vs_reference_mesh']:+.1f}%")
print(f"\ncheck: shared continuous minus the evaluation's last snapshot, largest |difference| {max(abs(r['check_shared_continuous_vs_evaluation']) for r in rows):.2e}")
print(f"saved {out}")
