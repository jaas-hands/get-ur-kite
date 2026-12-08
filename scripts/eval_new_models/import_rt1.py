"""docs/rt1_eval_plan.md: Aryan's rt1 slim snapshots -> the J1 eval format of eval/bw1_s* (model = raw weights, as BW-1's import).
    python scripts/eval_new_models/import_rt1.py <handover dir with rt1_s0/ rt1_s2/> <GETKITE_RUNS>"""
import hashlib, sys
from pathlib import Path
import torch

SLIM = {"rt1_s0": ("d6b9eade3b2fd3f8e113362e68721e30f752ed9aa7fca0b80e36996cedf527af", "ee89d44f359a6295ac7d5a6989b3cde411c0e3701a9c2790c507b797b35390d4", "bw1_s0"),
        "rt1_s2": ("40a531e948110f39f9fd2a3b2e399067fb321418d34ee1bcf6759bfd41bac7dd", "8aa3d99391afb56adedc768c32ef7e64a0e0254d98328c444e5580dbd25504c8", "bw1_s2")}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ho, runs = Path(sys.argv[1]), Path(sys.argv[2])
for r, (slim, orig, parent) in SLIM.items():
    p = ho / r / "snap_100000_raw_slim.pt"; assert sha(p) == slim, f"{p}: sha256 mismatch"
    B = torch.load(p, map_location="cpu", weights_only=False); A = torch.load(runs / f"eval/{parent}/best.pt", map_location="cpu", weights_only=False)
    assert B["kind"] == "joint_contact_get" and B["weights"] == "raw" and B["step"] == 100000
    assert B["model_config"] == A["model_config"] and B["set_config"] == A["set_config"], f"{r}: architecture differs from {parent}"
    out = {k: B[k] for k in ("model", "config", "model_config", "set_config", "kind", "step")}
    out["imported_from"] = f"Aryan's side rt1 {r} snap_100000_raw_slim.pt [model] (weights raw), slim sha256 {slim}, original snapshot sha256 {orig}"
    d = runs / "eval" / r; d.mkdir(parents=True, exist_ok=True)
    if (d / "best.pt").exists():
        print(r, "exists", sha(d / "best.pt")); continue
    torch.save(out, d / "best.pt"); print(r, "wrote", sha(d / "best.pt"))
