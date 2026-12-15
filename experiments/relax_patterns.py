"""Ground truth for a set of patterns: the shell relaxed from a flat sheet, its energy, and the network's next to it.

Every pattern is relaxed as the apps' "Check with optimization" does (check_app: triangle mesh, refine 3, 10 curvature
steps), and compared with the network of a run of random_patterns_train.py. Next to the patterns file it writes
  relaxed_I.npz    the relaxed vertex positions of pattern I (and the pattern); kept: an existing one is not relaxed again
  energies.json    per pattern: stretching and bending energy of the relaxed surface and of the network's surface, and the
                   rms distance between the two after the best rigid motion

  python experiments/relax_patterns.py PATTERNS.npy --run ../Results/Runs/<timestamp> [--recompute]

PATTERNS.npy is (n, Ny, Nx), or one (Ny, Nx) pattern, of stitch values, row 0 at the bottom.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from neuralstitches.app.check_app import compare
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network, predicted_positions
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.triangle_shell import TriangleShell

REFINE, STEPS = 3, 10  # as check_app

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("patterns", help=".npy file of (n, Ny, Nx) or (Ny, Nx) stitch values; the results are written next to it")
parser.add_argument("--run", required=True, help="the run folder of the network to compare with")
parser.add_argument("--recompute", action="store_true", help="relax again, even where a saved relaxation is there")
args = parser.parse_args()

source = Path(args.patterns)
out = source.parent
patterns = np.load(source).astype(np.float64)
patterns = patterns[None] if patterns.ndim == 2 else patterns
material = KnitShellMaterial()
stitch_size = (material.dx, material.dy)
_, Ny, Nx = patterns.shape
mesh = grid_mesh((Nx, Ny), stitch_size, REFINE)
shell = TriangleShell(mesh.vertices, mesh.faces, stitch_size, material.h, material.nu, material.young)
model = load_network(args.run)

rows = []
for i, pattern in enumerate(patterns):
    path = out / f"relaxed_{i}.npz"
    if path.exists() and not args.recompute and np.array_equal(np.load(path)["pattern"], pattern):
        relaxed = np.load(path)["positions"]
        print(f"pattern {i}: loaded {path.name}", flush=True)
    else:
        print(f"pattern {i}: relaxing ({STEPS} curvature steps) ...", flush=True)
        relaxed = np.asarray(shell.relax(pattern, material.kappa, STEPS)[0])
        np.savez(path, pattern=pattern, positions=relaxed)
    result = compare(shell, pattern, material.kappa, relaxed, predicted_positions(model, mesh.parameters, pattern))
    (rs, rb), (ns, nb) = result["energies"]["relaxed"], result["energies"]["network"]
    rows.append({"pattern": i, "relaxed": {"stretching": rs, "bending": rb, "total": rs + rb},
                 "network": {"stretching": ns, "bending": nb, "total": ns + nb}, "rms_distance": result["rms"]})
    print(f"pattern {i}: energy optimization {rs + rb:.3f} (stretching {rs:.3f}, bending {rb:.3f}), network {ns + nb:.3f} "
          f"({100 * ((ns + nb) / (rs + rb) - 1):+.1f}%), rms distance {result['rms']:.3f}", flush=True)

(out / "energies.json").write_text(json.dumps({"patterns_file": source.name, "run": str(Path(args.run).resolve()), "refine": REFINE, "steps": STEPS, "patterns": rows}, indent=2))
print(f"saved {out / 'energies.json'}")
