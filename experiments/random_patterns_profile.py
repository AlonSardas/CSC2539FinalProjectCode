"""Time one training step of the random-patterns training in several setups, to see what makes it slow.

Every setup runs a few warm-up steps and then times the parts of a step (the GPU is synchronised around each part):
  patterns   making the random patterns on the CPU and moving them to the device
  points     drawing the Sobol points
  forward    the batched energy of all the patterns at the shared points (the double derivatives are in here)
  backward   the gradient of the mean energy
  optimizer  the Adam update
The setups vary the number of patterns B, the points n per pattern (B * n rows in all) and the network: the
(x, y)-only network, or the one that also takes the 100-value pattern. Writes <results-dir>/<timestamp>.json.

  python experiments/random_patterns_profile.py --device cuda [--threads 1]
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.pattern_fields import sample_field_pattern

SETUPS = [  # (network, patterns B, points n per pattern)
    ("xy_only", 1, 16384),  # like a benchmark reference network
    ("xy_only", 8, 4096),
    ("pattern", 1, 4096),
    ("pattern", 1, 32768),
    ("pattern", 8, 4096),  # the real training step
    ("pattern", 8, 512),
]


def timed(device, function):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def profile(material, kind, B, n, args):
    size = args.size
    domain = material.domain_size(Nx=size, Ny=size)
    torch.manual_seed(0)
    model = DisplacementMLP(pattern_dim=0 if kind == "xy_only" else size * size, domain_size=domain, zero_last_layer=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=0)
    generator = torch.Generator().manual_seed(0)
    domain_size = torch.tensor(domain)
    totals = dict.fromkeys(("patterns", "points", "forward", "backward", "optimizer"), 0.0)
    for step in range(args.warmup + args.steps):
        patterns, t_patterns = timed(args.device, lambda: torch.stack(
            [sample_field_pattern(size, size, generator=generator) for _ in range(B)]).to(args.device))
        xy, t_points = timed(args.device, lambda: engine.draw(n).to(args.device) * domain_size)
        optimizer.zero_grad()
        loss, t_forward = timed(args.device, lambda: material.compute_total_energies(model, xy, patterns).mean())
        _, t_backward = timed(args.device, loss.backward)
        _, t_optimizer = timed(args.device, optimizer.step)
        if step >= args.warmup:
            for key, value in zip(totals, (t_patterns, t_points, t_forward, t_backward, t_optimizer)):
                totals[key] += value / args.steps
    totals["total"] = sum(totals.values())
    return totals


def main(args):
    if args.threads:
        torch.set_num_threads(args.threads)  # CPU threads of torch: many tiny CPU operations can be slower with many threads
    torch.set_default_device(args.device)
    material = KnitShellMaterial()
    results = []
    print(f"{'network':8} {'B':>3} {'n':>6} {'rows':>7} | " + " ".join(f"{k:>9}" for k in ("patterns", "points", "forward", "backward", "optimizer", "total")) + "   (ms per step)", flush=True)
    for kind, B, n in SETUPS:
        n = min(n, args.max_points)
        times = profile(material, kind, B, n, args)
        results.append({"network": kind, "patterns": B, "points": n, "rows": B * n, "ms": times})
        print(f"{kind:8} {B:>3} {n:>6} {B * n:>7} | " + " ".join(f"{times[k]:>9.1f}" for k in ("patterns", "points", "forward", "backward", "optimizer", "total")), flush=True)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.json"
    path.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print("saved", path)
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="../Results/Profiles")
    parser.add_argument("--size", type=int, default=10, help="stitches per side")
    parser.add_argument("--steps", type=int, default=10, help="timed steps per setup")
    parser.add_argument("--warmup", type=int, default=3, help="steps before the timing starts")
    parser.add_argument("--max-points", type=int, default=2**15, help="cap on the points per pattern (for a quick local test)")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's own choice)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
