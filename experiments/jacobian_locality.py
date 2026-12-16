"""How local the backward app's pattern change is: for a z-only edit at the vertex at the centre of one stitch, the share
of ||dp||^2 that lies outside the 3 x 3 stitches around it.

The edit u is a unit z displacement of that one vertex (zero elsewhere). dp = (J^T J + lambda I)^-1 J^T u for each lambda,
as the backward app solves it, and dp = J^T u (the plain gradient direction, no inverse). J is evaluated at the zero
pattern, at the vertices of the backward app's grid (--refine).

  python experiments/jacobian_locality.py --run ../Results/Runs/<timestamp> [--x 4 --y 4] [--lambdas 0.001 0.01 0.1 1] [--refine 2]
  python experiments/jacobian_locality.py --run ../Results/Runs/<timestamp> --all [--lambdas ...]

Writes <run folder>/jacobian_locality.json and prints the shares. With --all it does every stitch of the grid instead
(for a stitch on the border the 3 x 3 block is cut to the stitches that exist) and writes jacobian_locality_all.json:
per stitch, and the mean, min and max over the stitches.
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
parser.add_argument("--run", required=True, help="the run folder of the network")
parser.add_argument("--x", type=int, default=4, help="column of the stitch, from 0 (default %(default)s)")
parser.add_argument("--y", type=int, default=4, help="row of the stitch, from 0, row 0 at the bottom (default %(default)s)")
parser.add_argument("--lambdas", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0], help="regularizations (default %(default)s)")
parser.add_argument("--all", action="store_true", help="every stitch of the grid instead of --x, --y")
parser.add_argument("--refine", type=int, default=2, help="every stitch becomes refine x refine quads (default %(default)s, the backward app's)")
args = parser.parse_args()
assert args.refine % 2 == 0, "the centre of a stitch is a vertex only for an even --refine"

model = load_network(args.run)
material = KnitShellMaterial()
Ny, Nx = 10, 10
mesh = grid_mesh((Nx, Ny), (material.dx, material.dy), args.refine)
xy = torch.as_tensor(mesh.parameters, dtype=torch.float64)
J = model.pattern_jacobian(xy, torch.zeros(Ny * Nx, dtype=torch.float64)).reshape(-1, Ny * Nx)  # rows: (point, xyz)

solvers = {lam: torch.linalg.solve(J.T @ J + lam * torch.eye(J.shape[1], dtype=J.dtype), J.T) for lam in args.lambdas}  # (stitches, rows)


def locality(x: int, y: int) -> tuple[int, list[dict]]:
    """The vertex at the centre of the stitch (x, y), and per lambda (and for J^T u) the share of ||dp||^2 outside its 3 x 3 block."""
    centre = np.array([(x + 0.5) * material.dx, (y + 0.5) * material.dy])
    vertex = int(np.argmin(np.linalg.norm(mesh.parameters - centre, axis=1)))
    assert np.allclose(mesh.parameters[vertex], centre), "no vertex at the centre of the stitch"
    near = np.zeros((Ny, Nx), dtype=bool)
    near[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = True
    column = 3 * vertex + 2  # u is a unit z displacement of that vertex, so P u is this column of P

    def share(dp: torch.Tensor) -> float:
        energy = dp.reshape(Ny, Nx).numpy() ** 2
        return float(energy[~near].sum() / energy.sum())

    rows = [{"lambda": lam, "outside_share": share(P[:, column]), "dp_norm": float(P[:, column].norm())} for lam, P in solvers.items()]
    rows.append({"lambda": None, "direction": "J^T u", "outside_share": share(J[column]), "dp_norm": float(J[column].norm())})
    return vertex, rows


def name(row: dict) -> str:
    return "J^T u (no inverse)" if row["lambda"] is None else f"lambda = {row['lambda']:g}"


if args.all:
    stitches = [{"x": x, "y": y, "results": locality(x, y)[1]} for y in range(Ny) for x in range(Nx)]
    summary = []
    for i, row in enumerate(stitches[0]["results"]):
        shares = np.array([s["results"][i]["outside_share"] for s in stitches])
        summary.append({"lambda": row["lambda"], **({"direction": "J^T u"} if row["lambda"] is None else {}),
                        "mean": float(shares.mean()), "min": float(shares.min()), "max": float(shares.max()),
                        "argmin": stitches[int(shares.argmin())] | {"results": None}, "argmax": stitches[int(shares.argmax())] | {"results": None}})
        print(f"{name(row):22s} outside the 3 x 3, over the {len(stitches)} stitches: mean {100 * shares.mean():5.1f} %, "
              f"min {100 * shares.min():5.1f} % (x={stitches[int(shares.argmin())]['x']}, y={stitches[int(shares.argmin())]['y']}), "
              f"max {100 * shares.max():5.1f} % (x={stitches[int(shares.argmax())]['x']}, y={stitches[int(shares.argmax())]['y']})")
    for entry in summary:
        entry["argmin"] = {k: entry["argmin"][k] for k in ("x", "y")}
        entry["argmax"] = {k: entry["argmax"][k] for k in ("x", "y")}
    out = Path(args.run) / "jacobian_locality_all.json"
    out.write_text(json.dumps({"pattern": "zero", "refine": args.refine, "edit": "unit z displacement of the vertex at the centre of each stitch",
                               "summary": summary, "stitches": stitches}, indent=2))
    print(f"refine {args.refine}, zero pattern; saved {out}")
    raise SystemExit

vertex, rows = locality(args.x, args.y)
for row in rows:
    print(f"{name(row):22s} outside the 3 x 3: {100 * row['outside_share']:5.1f} % of ||dp||^2   (||dp|| {row['dp_norm']:.4f})")

out = Path(args.run) / "jacobian_locality.json"
out.write_text(json.dumps({"stitch": {"x": args.x, "y": args.y}, "vertex": vertex, "vertex_position": mesh.parameters[vertex].tolist(),
                           "pattern": "zero", "refine": args.refine, "edit": "unit z displacement of the vertex", "results": rows}, indent=2))
print(f"vertex {vertex} at {mesh.parameters[vertex]}, refine {args.refine}, zero pattern; saved {out}")
