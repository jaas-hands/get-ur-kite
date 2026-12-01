"""BW-1 part 2 CL-FT configs (docs/bw1_part2_proposal.md). From bw1_hf.json (BW-1's call-1 recipe: data, wide starts,
model) with exactly: init_ckpt = the base weights, lr 3e-5 (1/10 of BW-1; contacts_lr 1e-4, also 1/10, as in bnew_tail),
warmup 500, 20k steps, no snapshots, EMA 0.999 restarted from the base (train_joint copies the model after init), the CL
options, out_dir / seed. Asserts nothing else differs and no teachers.

    python scripts/decoder/dlevels/make_bw1_cl.py <name> <init_ckpt> <seed> [<name> <init_ckpt> <seed>]
    e.g. bw1cl_s0 '${GETKITE_RUNS}/bw1_hf/snap_80000_raw.pt' 0     (base rule: docs/bw1_part2_proposal.md)
"""
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
CL = {"cl_unroll_k": 3, "cl_unroll_frac": 0.5, "cl_ctrl_pos": [0.50, 0.75], "cl_ctrl_rot": [0.15, 0.35], "cl_rot_cap_deg": 5.0,
      "cl_ctrl_fingers": [0.20, 0.45], "cl_goal_xyz_mm": 9.0, "cl_goal_rot_deg": 3.0, "cl_phase_probs": [0.3, 0.2, 0.5],
      "cl_weight": 1.0}
ALLOWED = set(CL) | {"init_ckpt", "lr", "contacts_lr", "total_steps", "snapshot_steps", "out_dir", "seed", "_note"}


def make(src, name, init, seed):
    c = copy.deepcopy(src)
    assert src["lr"] == 3e-4 and src["contacts_lr"] == 1e-3 and src["warmup_steps"] == 500 and src["ema_decay"] == 0.999
    c.update(CL)
    c["init_ckpt"] = init
    c["lr"], c["contacts_lr"], c["total_steps"] = 3e-5, 1e-4, 20000
    c.pop("snapshot_steps", None)
    c["out_dir"] = f"${{GETKITE_RUNS}}/{name}"
    c.pop("seed", None)
    if seed:
        c["seed"] = seed
    c["_note"] = (f"BW-1 part 2 CL-FT {name} (2026-12-01): base {init}, seed {seed}; docs/bw1_part2_proposal.md. "
                  "Made by scripts/decoder/dlevels/make_bw1_cl.py.")
    diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)}
    assert diff <= ALLOWED, diff - ALLOWED
    assert not any(k.startswith("distill") for k in c)
    return c


def main():
    a = sys.argv[1:]
    assert a and len(a) % 3 == 0, __doc__
    src = json.loads((SC / "bw1_hf.json").read_text())
    for i in range(0, len(a), 3):
        name, init, seed = a[i], a[i + 1], int(a[i + 2])
        (SC / f"{name}.json").write_text(json.dumps(make(src, name, init, seed), indent=1))
        print(f"{name} written (base {init}, seed {seed})")


if __name__ == "__main__":
    main()
