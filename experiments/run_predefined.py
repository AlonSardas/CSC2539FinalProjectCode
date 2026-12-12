"""Train one network on all the pattern files of a folder at once and save the results.

Saves one result per pattern, in the format of run_knit.py (so view_result.py and view_snapshots.py
open it), plus a JSON with the per-pattern energies.

  python experiments/run_predefined.py --steps 3000 --snapshot-every 300
"""
import argparse
import json
import os
from pathlib import Path

import torch

from neuralstitches.energy import KnitEnergy
from neuralstitches.patterns import load_knit_pattern
from neuralstitches.predefined_patterns import train_on_predefined_patterns
from neuralstitches.train import sample_points
from run_knit import cpu_state, energy_terms, summarize


def main(args):
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    files = sorted(Path(args.pattern_dir).glob("*.txt"))
    patterns = [load_knit_pattern(f) for f in files]
    knit_energy = KnitEnergy(kappa=args.kappa)
    Lx, Ly = knit_energy.domain_size(patterns[0])
    print(f"device {args.device}, dtype {args.dtype}, {len(patterns)} patterns {[f.stem for f in files]}, domain {Lx:.1f} x {Ly:.1f}", flush=True)

    snapshots = [] if args.snapshot_every else None
    model, history = train_on_predefined_patterns(
        patterns, knit_energy, n_steps=args.steps, batch_size=args.batch, lr=args.lr, seed=args.seed,
        xy_init_scale=args.xy_init_scale, snapshots=snapshots, snapshot_every=args.snapshot_every,
    )

    print("training done; evaluating on fresh points", flush=True)
    eval_xy = sample_points(2**15, hi=(Lx, Ly), seed=1)
    probe = None
    for snap in snapshots or []:  # energy of every pattern at every snapshot, on the same fresh points
        probe = probe or type(model)(pattern_dim=model.pattern_dim, domain_size=(Lx, Ly), zero_last_layer=False)
        probe.load_state_dict(snap["state_dict"])
        snap["energies"] = [sum(energy_terms(knit_energy, probe, p, eval_xy)) for p in patterns]
        snap["energy"] = sum(snap["energies"]) / len(patterns)
        print(f"snapshot step {snap['epoch']}: mean {snap['energy']:.4f}  per pattern {[round(e, 3) for e in snap['energies']]}", flush=True)
    final = [energy_terms(knit_energy, model, p, eval_xy) for p in patterns]
    final_energies = [sum(t) for t in final]
    print("final energies (fresh points):", {f.stem: round(e, 4) for f, e in zip(files, final_energies)}, flush=True)

    run = f"steps{args.steps}_batch{args.batch}_lr{args.lr:g}_xyscale{args.xy_init_scale:g}" + ("_float32" if args.dtype == "float32" else "")
    name = f"predefined_{Path(args.pattern_dir).name}_kappa{args.kappa:g}_adam_{run}" + (f"_snap{args.snapshot_every}" if args.snapshot_every else "") + (f"_seed{args.seed}" if args.seed else "")
    results_dir = Path(os.environ.get("KNIT_RESULTS", "../Results/Tests"))
    results_dir.mkdir(parents=True, exist_ok=True)
    material = {k: getattr(knit_energy, k) for k in ("h", "nu", "young", "dx", "dy", "kappa", "interpolate")}
    for k, (f, pattern) in enumerate(zip(files, patterns)):
        own_history = [h[k] for h in history]
        own_snapshots = None if snapshots is None else [
            {"epoch": s["epoch"], "kappa": s["kappa"], "state_dict": cpu_state(s["state_dict"]), "energy": s["energies"][k]} for s in snapshots
        ]
        config = {"pattern": pattern.cpu(), "pattern_dim": model.pattern_dim, "material": material, "x_label": "step", "final_energy": final_energies[k], "args": vars(args)}
        path = results_dir / f"{name}_{f.stem}.pt"
        torch.save({"state_dict": cpu_state(model.state_dict()), "history": own_history, "config": config, "kappas": None, "steps": None, "snapshots": own_snapshots}, path)
        summary = {"args": vars(args), "pattern_file": f.name, **summarize(model, knit_energy, pattern, own_history, final_energies[k]),
                   "energy_stretching_fresh": final[k][0], "energy_bending_fresh": final[k][1], "energy_history": own_history,
                   "snapshots": None if own_snapshots is None else [{kk: v for kk, v in s.items() if kk != "state_dict"} for s in own_snapshots]}
        path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
        print("saved", path)
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern-dir", default="patterns/predefined10X10", help="folder of K/P pattern files, all of the same shape")
    parser.add_argument("--kappa", type=float, default=1.0, help="scale of the preferred curvature")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=512, help="fresh points per pattern per step")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--xy-init-scale", type=float, default=10.0, help="extra factor on the initial first-layer weights of the x, y inputs")
    parser.add_argument("--snapshot-every", type=int, default=0, help="save the network (and every pattern's energy) every this many steps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
