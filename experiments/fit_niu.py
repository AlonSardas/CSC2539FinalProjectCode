"""Fit the (x, y)-only network to a Niu et al. final mesh, evaluate our energy on it, and relax it.

python experiments/fit_niu.py      (run from the repository folder, after copying their run to ../Results/NiuReference)
Results are saved as niufit_squiggles_{fit,relaxed}.pt and a .json in ../Results/Tests, so view_result.py and
`python -m neuralstitches.view` can show them.
"""
import base64, copy, json, re, time, zlib
import numpy as np
import torch
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.patterns import load_knit_pattern
from neuralstitches.train import _lbfgs_epochs, sample_points

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
RESULTS = "../Results/Tests/"
VTP = "../Results/NiuReference/squiggles_patch/knit_3e_squiggles_patch_f1.000000.vtp"


def read_vtp(path):
    text = open(path, "rb").read()
    head, _, body = text.partition(b'<AppendedData encoding="base64">')
    data = body.split(b"_", 1)[1].split(b"</AppendedData>")[0].strip()
    out = {}
    for m in re.finditer(rb'<DataArray type="(\w+)" Name="(\w+)"(?: NumberOfComponents="(\d+)")?[^>]*offset="(\d+)"', head):
        dt, name, nc, off = m.group(1).decode(), m.group(2).decode(), int(m.group(3) or 1), int(m.group(4))
        npt = {"Float64": "<f8", "Float32": "<f4", "Int64": "<i8", "Int32": "<i4"}[dt]
        nb = int(np.frombuffer(base64.b64decode(data[off:off + 16]), "<u4")[0])
        hc = ((3 + nb) * 4 + 2) // 3 * 4
        sizes = np.frombuffer(base64.b64decode(data[off:off + hc]), "<u4")[3:3 + nb]
        payload = base64.b64decode(data[off + hc: off + hc + (int(sizes.sum()) + 2) // 3 * 4])
        raw, pos = b"", 0
        for s in sizes:
            raw += zlib.decompress(payload[pos:pos + int(s)]); pos += int(s)
        a = np.frombuffer(raw, npt)
        out.setdefault(name, a.reshape(-1, nc) if nc > 1 else a)
    return out


pattern = load_knit_pattern("patterns/knit_3e_squiggles.txt")
ke = KnitShellMaterial(kappa=1.0)
Lx, Ly = ke.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
arr = read_vtp(VTP)
flat, deformed = arr["rvertices"].astype(float), arr["Points"].astype(float)
xy = torch.tensor(flat[:, :2]) + torch.tensor([Lx / 2, Ly / 2])
disp = torch.tensor(deformed - flat)
print(f"Niu mesh: {len(flat)} vertices; displacement rms {disp.pow(2).sum(1).mean().sqrt():.2f}, "
      f"max |ux| {disp[:, 0].abs().max():.2f}, max |uz| {disp[:, 2].abs().max():.2f}", flush=True)
eval_pts = sample_points(2**14, hi=(Lx, Ly), seed=1)
train_pts = sample_points(4096, hi=(Lx, Ly), seed=0)


def energy_terms(model):
    terms = [torch.cat(t) for t in zip(*[[x.detach() for x in ke.compute_energy_terms(model, c, pattern)] for c in eval_pts.split(1024)])]
    return [(Lx * Ly * t.mean()).item() for t in terms]


def save(model, history, name, final, snapshots=None):
    material = {k: getattr(ke, k) for k in ("h", "nu", "young", "dx", "dy", "kappa", "interpolate")}
    config = {"pattern": pattern, "pattern_dim": 0, "material": material, "x_label": "epoch", "final_energy": final, "args": {}}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "history": history, "config": config,
                "kappas": None, "steps": None, "snapshots": snapshots}, RESULTS + name + ".pt")


target = disp
torch.manual_seed(0)
model = DisplacementMLP(pattern_dim=0, domain_size=(Lx, Ly), zero_last_layer=False)
opt = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=20, tolerance_grad=1e-20, tolerance_change=1e-20, line_search_fn="strong_wolfe")

def closure():
    opt.zero_grad()
    loss = ((model(xy, torch.zeros(0)) - target) ** 2).sum(1).mean()
    loss.backward()
    return loss

for _ in range(300):
    opt.step(closure)
with torch.no_grad():
    err = (model(xy, torch.zeros(0)) - target).pow(2).sum(1).mean().sqrt().item()
s, b = energy_terms(model)
print(f"fit rms error {err:.3f} (displacement rms {target.pow(2).sum(1).mean().sqrt():.2f}); "
      f"our energy on the fitted shape {s + b:.4f} (stretching {s:.4f}, bending {b:.4f})", flush=True)
save(model, [], "niufit_squiggles_fit", s + b)
snapshots = []  # epoch 0 is the fitted shape, then every 5 epochs of the relaxation
history = _lbfgs_epochs(model, ke, train_pts, pattern, 30, 1.0, f"relax", log_every=10,
                        snapshot_every=5, snapshots=snapshots)
probe = copy.deepcopy(model)
for snap in snapshots:
    probe.load_state_dict(snap["state_dict"])
    snap["stretching"], snap["bending"] = energy_terms(probe)
    snap["energy"] = snap["stretching"] + snap["bending"]
    print(f"snapshot epoch {snap['epoch']}: energy {snap['energy']:.4f}", flush=True)
s2, b2 = energy_terms(model)
print(f"after 30 epochs of our L-BFGS: {s2 + b2:.4f} (stretching {s2:.4f}, bending {b2:.4f})", flush=True)
save(model, history, "niufit_squiggles_relaxed", s2 + b2, snapshots)
report = {"fit_rms_error": err, "energy_at_fit": s + b, "energy_relaxed": s2 + b2, "stretching_relaxed": s2, "bending_relaxed": b2, "history": history,
                 "snapshots": [{k: v for k, v in sn.items() if k != "state_dict"} for sn in snapshots]}
json.dump(report, open(RESULTS + "niufit_squiggles.json", "w"), indent=2)
print("done")
