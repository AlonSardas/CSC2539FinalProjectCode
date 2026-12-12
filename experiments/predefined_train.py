"""Train one network on all the pattern files of a folder at once.

Every run creates its own folder  <results-dir>/<yr_mon_day_HH_MM_SS>/  with
  config.json, patterns.pt   what was run
  log.txt                    the printed log
  snapshots/step_NNNNN.pt    the network every --snapshot-every steps, written as the run goes
  history.json               the energy of every pattern at every step so far
  final.json, final_model.pt after the last step
  view.sh                    opens the slider viewer on the snapshots so far

  python experiments/predefined_train.py --steps 3000 --snapshot-every 300
  ../Results/Runs/<timestamp>/view.sh [pattern names, default all]     (any folder, with the venv active)
Its viewer is predefined_view.py.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.patterns import load_knit_pattern
from neuralstitches.predefined_patterns import train_on_predefined_patterns
from neuralstitches.train import sample_points
from run_knit import cpu_state, summarize


class Tee:
    """Write to the terminal and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main(args):
    run_dir = Path(args.results_dir) / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    (run_dir / "snapshots").mkdir(parents=True)
    log_file = open(run_dir / "log.txt", "w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    print(f"run folder {run_dir}", flush=True)

    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    files = sorted(Path(args.pattern_dir).glob("*.txt"))
    patterns = [load_knit_pattern(f) for f in files]
    knit_energy = KnitShellMaterial(kappa=args.kappa)
    Lx, Ly = knit_energy.domain_size(Nx=patterns[0].shape[1], Ny=patterns[0].shape[0])
    names = [f.stem for f in files]
    print(f"device {args.device}, dtype {args.dtype}, {len(patterns)} patterns {names}, domain {Lx:.1f} x {Ly:.1f}", flush=True)

    material = {k: getattr(knit_energy, k) for k in ("h", "nu", "young", "dx", "dy", "kappa", "interpolate")}
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "patterns": names, "material": material}, indent=2))
    torch.save({n: p.cpu() for n, p in zip(names, patterns)}, run_dir / "patterns.pt")
    view = run_dir / "view.sh"
    view.write_text(
        "#!/bin/bash\n# usage, with the venv active, from any folder: <this file> [pattern names, default all]\n"
        "experiments=$(python -c 'import neuralstitches, pathlib; print(pathlib.Path(neuralstitches.__file__).resolve().parent.parent / \"experiments\")')\n"
        'exec python "$experiments/predefined_view.py" "$(dirname "$0")" "$@"\n'
    )
    view.chmod(0o755)

    eval_xy = sample_points(args.eval_points, hi=(Lx, Ly), seed=1)

    def on_snapshot(step, model, history):
        energies = [sum(knit_energy.measure_energy_terms(model, eval_xy, p)) for p in patterns]
        torch.save({"epoch": step, "kappa": knit_energy.kappa, "state_dict": cpu_state(model.state_dict()), "energies": energies}, run_dir / "snapshots" / f"step_{step:05d}.pt")
        (run_dir / "history.json").write_text(json.dumps(history))
        print(f"snapshot step {step}: mean {sum(energies) / len(energies):.4f}  per pattern {[round(e, 3) for e in energies]}", flush=True)

    model, history = train_on_predefined_patterns(
        patterns, knit_energy, n_steps=args.steps, batch_size=args.batch, lr=args.lr, seed=args.seed,
        xy_init_scale=args.xy_init_scale, snapshot_every=args.snapshot_every, on_snapshot=on_snapshot,
    )

    print("training done; evaluating on fresh points", flush=True)
    final = [knit_energy.measure_energy_terms(model, eval_xy, p) for p in patterns]
    final_energies = [sum(t) for t in final]
    print("final energies (fresh points):", {n: round(e, 4) for n, e in zip(names, final_energies)}, flush=True)
    (run_dir / "history.json").write_text(json.dumps(history))
    torch.save(cpu_state(model.state_dict()), run_dir / "final_model.pt")
    per_pattern = {
        n: {**summarize(model, knit_energy, p, [h[k] for h in history], final_energies[k]), "energy_stretching_fresh": final[k][0], "energy_bending_fresh": final[k][1]}
        for k, (n, p) in enumerate(zip(names, patterns))
    }
    (run_dir / "final.json").write_text(json.dumps({"args": vars(args), "patterns": per_pattern}, indent=2))
    print("saved", run_dir)
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern-dir", default="patterns/predefined10X10", help="folder of K/P pattern files, all of the same shape")
    parser.add_argument("--results-dir", default="../Results/Runs", help="the run folder is created inside this one")
    parser.add_argument("--kappa", type=float, default=1.0, help="scale of the preferred curvature")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=512, help="fresh points per pattern per step")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--xy-init-scale", type=float, default=10.0, help="extra factor on the initial first-layer weights of the x, y inputs")
    parser.add_argument("--snapshot-every", type=int, default=0, help="save the network (and every pattern's energy) every this many steps")
    parser.add_argument("--eval-points", type=int, default=2**14, help="fresh points for the energies at the snapshots and at the end")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
